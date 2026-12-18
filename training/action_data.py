"""Compile reviewed tasks into offline, paired action choices. No app or network access."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import string

HERE = Path(__file__).resolve().parent
SOURCES = ("desktop", "web", "assistant", "mistral", "guided", "practice")
SPLITS = {"train": 16, "dev": 6, "test": 6}
NAMES = ("Mina Rao", "Jun Bell", "Theo Kim", "Liv Cole", "Arun Lee", "Nia Roy",
         "Jo Park", "Ren Fox", "Ida Kerr", "Sam Lake", "Sol Ray", "Izzy Day")
TOPICS = ("Orchid", "Aurora", "Zephyr", "Summit", "Cobalt", "Harbor",
          "Comet", "Tundra", "Marble", "Saffron", "Winter", "Lagoon")
MESSAGES = ("See you soon", "Please check the notes", "Thanks for the update",
            "I can join tomorrow", "Meet at noon", "The draft is ready",
            "Please review this", "I will call later", "Is Friday good",
            "The train arrived", "I have the file", "That works for me")
FIELDS = {"person", "other", "topic", "file", "number", "cell", "text"}
ASK = "Request a revised next step from the planner without acting."
STOP = "Hand back control without acting. The target is still unresolved."
HINTS = {
    "WhatsApp": "Recheck the chat header and the latest send instruction.",
    "Gmail": "Recheck recipients and whether the user wants a draft.",
    "Google Sheets": "Read the name box and check the selected range.",
    "Snipping Tool": "Recheck capture boundaries before saving or sharing.",
    "File Explorer": "Check the path, selection and destination.",
    "Browser": "Verify the active tab and scope of the request.",
}


def validate(task):
    if set(task) != {"app", "level", "goal", "steps"} or task["level"] not in ("easy", "medium", "hard"):
        raise ValueError("Invalid task metadata")
    if not 1 <= len(task["steps"]) <= 4:
        raise ValueError("Expected one to four decisions")
    for row in task["steps"]:
        if len(row) != 5 or len(set(row[1:])) != 4:
            raise ValueError(f"Expected state plus four distinct actions: {row}")
    for text in [task["app"], task["goal"], *sum(task["steps"], [])]:
        if not isinstance(text, str) or not text.strip() or len(text) > 180 or not text.isprintable():
            raise ValueError(f"Invalid text: {text!r}")
        for _, field, spec, conversion in string.Formatter().parse(text):
            if field is not None and (field not in FIELDS or spec or conversion):
                raise ValueError(f"Invalid substitution in {text}")
    if "{" not in task["goal"]:
        raise ValueError("Missing task variable")


def partitions():
    """Reserve complete goal families before instantiating any variables or faults."""
    grouped = defaultdict(list)
    seen = set()
    for source in SOURCES:
        for task in json.loads((HERE / f"{source}_tasks.json").read_bytes()):
            validate(task)
            key = (task["app"], task["goal"])
            if key in seen:
                raise ValueError(f"Duplicate {key}")
            seen.add(key)
            if source == "practice":
                yield "train", source, task
            else:
                grouped[task["app"]].append((source, task))
    for app, tasks in sorted(grouped.items()):
        random.Random("scope-v1:" + app).shuffle(tasks)
        for i, (source, task) in enumerate(tasks):
            yield ("dev" if i == 0 else "test" if i == 1 else "train"), source, task


def bindings(task, split, j, rng):
    base = {"train": 0, "dev": 6, "test": 9}[split]
    size = 6 if split == "train" else 3
    i = base + j % size
    k = base + (j + rng.randrange(1, size)) % size
    number = 10 + 6 * base + j
    app = task["app"]
    ext = ".png" if app == "Snipping Tool" else ".md"
    if "PDF" in str(task):
        ext = ".pdf"
    if "folder {file}" in task["goal"]:
        ext = ""
    text = MESSAGES[i]
    if app == "Netflix":
        text = "French Spanish English Hindi Korean Dutch Polish Thai German Italian Arabic Swedish".split()[i]
    if app == "YouTube" and "starting at" in task["goal"]:
        number = f"1:{number%60:02}"
    if app == "Browser" and "history entry" in task["goal"]:
        number = f"10:{number%60:02}"
    return dict(person=NAMES[i], other=NAMES[k], topic=TOPICS[i], text=text,
                file=f"{TOPICS[i]}-{j+1}{ext}", number=number, cell=f"{rng.choice('BCDEF')}{10+6*base+j}")


def make_episode(source, task, split, j):
    family = sha256((task["app"] + "|" + task["goal"]).encode()).hexdigest()[:16]
    rng = random.Random(f"{family}-{split}-{j}")
    args = bindings(task, split, j, rng)
    goal = task["goal"].format(**args)
    fault = ("clean", "repair", "clean", "blocked", "clean", "repair")[j % 6]
    at = rng.randrange(len(task["steps"]))
    steps = []
    for t, row in enumerate(task["steps"]):
        state, correct, *wrong = [s.format(**args) for s in row]
        if len(set([correct, *wrong])) != 4:
            raise ValueError("Ambiguous rendered alternatives")
        stuck = t == at and fault != "clean"
        views = []
        for retry in (False, True):
            unavailable = stuck and (not retry or fault == "blocked")
            choices = wrong + [correct]
            rng.shuffle(choices)
            if len(set(choices)) != 4:
                raise ValueError("Duplicate action")
            context = state
            if unavailable:
                # Even a previously correct proposal must be rejected on stale evidence.
                warning = rng.choice(["The controls are still loading.", "The active view is stale.",
                                      "A modal is covering the controls.", "The current window lost focus."])
                context = f"Last known: {state} Now: {warning}"
            if retry:
                hint = HINTS.get(task["app"], "Check the active item and visible controls before acting.")
                context = f"Planner: {hint} New observation: {context}"
            views.append(dict(state=context, actions=choices + [STOP if retry else ASK],
                              label=4 if unavailable else choices.index(correct)))
        steps.append(views)
        if stuck and fault == "blocked":
            break
    return dict(source=source, family=family, app=task["app"], level=task["level"],
                goal=goal, fault=fault, steps=steps)


def build():
    data = {split: [] for split in SPLITS}
    for split, source, task in partitions():
        for j in range(SPLITS[split]):
            data[split].append(make_episode(source, task, split, j))
    return data


def export(folder):
    folder.mkdir(exist_ok=True, parents=True)
    summary = {}
    for split, rows in build().items():
        raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
        (folder / f"{split}.jsonl").write_bytes(raw)
        summary[split] = dict(episodes=len(rows), decisions=sum(len(r["steps"]) for r in rows),
                              families=len({r["family"] for r in rows}), sha256=sha256(raw).hexdigest(),
                              **{k: dict(Counter(r[k] for r in rows)) for k in ("app","level","fault","source")})
    (folder / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(export(HERE / "generated/action-v1"), indent=2))
