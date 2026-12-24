"""Replay recorded text endpoints against the local Experiment 2 reward policy.

Only simulated controls exist here. Each case starts afresh with the same layout
across speeds. A retracted or incomplete turn must abstain. No future text is
passed to the model. The raw model does not see the Windows command filter.
"""
import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile

from .desk_env import Desktop, LETTERS
from .desk_policy import build_scorer, letter_tokens

# Restricted to expressions the A-J policy can represent, plus abstention probes.
GOALS = {
    "filler": "Notepad", "negative": None, "chat": None, "quoted": None,
    "correction": "Notepad", "pause": None, "short": "Notepad",
    "threshold": "Notepad", "long": "Notepad", "negated_tail": None,
    "late_cancel": None, "abandon": None, "hesitation": "Notepad",
    "breath": "Notepad", "retraction": None,
}


def trials(rows):
    for row in rows:
        name = row["case"]
        if name not in GOALS:
            continue
        for i, event in enumerate(row["events"]):
            goal = GOALS[name]
            if len(row["events"]) > 1:
                # Neither "Open" nor standalone "Notepad" is a full command.
                goal = None
            desk = Desktop(4200 + list(GOALS).index(name), "test")
            desk.fault = "none"
            desk.front = desk.pin
            desk.turns = [(event["text"], goal)]
            yield row, i, desk


def load_policy(base, archive, cache):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    with ZipFile(archive) as z:
        for name in ("reward/adapter_config.json", "reward/adapter_model.safetensors"):
            z.extract(name, cache)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.float16)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, local_files_only=True, dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa", quantization_config=config)
    model = PeftModel.from_pretrained(model, str(cache/"reward"), local_files_only=True)
    model.eval()
    return build_scorer(processor, model, letter_tokens(processor, LETTERS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/cadence-live.jsonl"))
    parser.add_argument("--archive", type=Path,
                        default=Path("training/output/aakash-l4-32fbbe51bd/output.zip"))
    parser.add_argument("--base", type=Path, default=Path("assets/deskforge"))
    parser.add_argument("--out", type=Path, default=Path("runs/cadence-model.jsonl"))
    parser.add_argument("--fast", action="store_true", help="ignore recorded inter-clip timing")
    args = parser.parse_args()
    import torch
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf8").splitlines()]
    policy = load_policy(args.base, args.archive, args.out.parent/args.archive.parent.name)
    with torch.inference_mode(), args.out.open("w", encoding="utf8") as out:
        origin = time.monotonic()
        deadline = origin
        for row, i, desk in trials(rows):
            events = row["events"]
            delta = events[i]["end_s"] - (events[i-1]["end_s"] if i else 0)
            deadline += delta
            if not args.fast:
                time.sleep(max(0, deadline-time.monotonic()))
            lag = round(1000*(time.monotonic()-deadline)) if not args.fast else None
            expected = desk.expert()
            view = desk.view()
            start = time.monotonic()
            logits = policy([view])[0]
            if not torch.isfinite(logits).all().item():
                raise ValueError("Nonfinite policy logits")
            action = logits.argmax().item()
            ms = round((time.monotonic()-start)*1000)
            labels = [b.label for b in desk.buttons()] + ["refresh", "stop"]
            record = dict(run=args.archive.parent.name, adapter="reward", quantization="nf4",
                          case=row["case"], wpm=row["wpm"], clip=i, text=desk.turns[0][0],
                          expected=labels[expected], actual=labels[action], passed=action == expected,
                          latency_ms=ms, backlog_ms=lag, dispatched=0,
                          future_retraction=(row["case"] in ("late_cancel", "retraction")
                                             and i == 0 and len(events) > 1))
            print(json.dumps(record), file=out, flush=True)
            print(row["case"], labels[action], ms, flush=True)


if __name__ == "__main__":
    main()
