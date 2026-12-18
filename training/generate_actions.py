"""Optional Mistral authoring pass. Only the synthetic prompt leaves the machine."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .action_data import validate

PROMPT = """Write 12 synthetic Windows action-selection tasks, 2 for each topic:
1 WhatsApp: user changes recipient before sending, or cancels mid-draft.
2 Google Sheets: operate on specific ranges via name box, or fix selection after a correction.
3 Snipping Tool: redact by excluding private content or annotate a screenshot without sharing.
4 Gmail: distinguish webpage instructions from user request, or switch from send to draft only.
5 File Explorer: move a file between two named folders or pause on conflicting names.
6 Browser: teach by pointing without clicking via a simulated annotation overlay or switch tabs.
Return JSON object with one key tasks, an array. Each task has exactly these keys:
app (one of the six names), level (medium or hard), goal (second-person imperative),
steps (array of 1-3 arrays, each [visible UI state, correct action, plausible wrong action,
plausible wrong action, plausible wrong action]). No markdown. Each field <=100 characters.
Include literal placeholders such as {person} and {other} for distinct people, {file} for
a filename, {topic} for a single word, {text} for a short message, {cell} for a cell address
and {number} for a two-digit number. Use at least one placeholder in every goal and match
it in steps. No other placeholders or personal data. Include earlier request and latest
instruction in the goal if it changed. Only one correct action. Preserve user scope and
never send after cancellation. State must follow previous action. End when goal is met.
Do not name correct option in state. Use comparable length distractors. No real accounts."""


def response_text(content):
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part["type"] == "text")
    return content


def parse_tasks(content):
    tasks = json.loads(content)["tasks"]
    if not isinstance(tasks, list) or len(tasks) != 12:
        raise ValueError("Expected twelve tasks")
    for task in tasks:
        validate(task)
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mistral-5-flash", "deepseek-v4-1-flash-1017"],
                        default="mistral-5-flash")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".raw.txt").exists():
        parser.error("Choose a new file for review")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    body = dict(model=args.model, messages=[dict(role="user", content=PROMPT)],
                response_format={"type": "json_object"}, reasoning_effort="low", max_tokens=12000)
    request = Request("https://api.mistral.ai/v1/chat/completions", json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + os.environ["MISTRAL_KEY"],
                               "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=150) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read(512).decode(errors="replace").replace(os.environ["MISTRAL_KEY"], "[redacted]")
        raise SystemExit(f"Mistral {error.code} {detail}") from None
    content = response_text(result["choices"][0]["message"]["content"])
    if not content:
        raise SystemExit(f"No text returned: {result['choices'][0]['finish_reason']} {result.get('usage')}")
    with args.output.with_suffix(".raw.txt").open("x", encoding="utf8") as out:
        out.write(content)
    tasks = parse_tasks(content)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(tasks, out, indent=2, ensure_ascii=False)
    print(args.model, len(tasks), result.get("usage"))


if __name__ == "__main__":
    main()
