"""Render owned controls in a clean Chromium page and serialize short, stateful turns."""
from collections import Counter
import json
from pathlib import Path
import random

IDS = "ABCD"
TRAIN = [
    ("Contacts", "Home", "Work", "City", "Postal code"),
    ("Calendar", "Morning", "Evening", "Event", "Location"),
    ("Tickets", "Active", "Pending", "Owner", "Status"),
    ("Inventory", "West", "East", "Product", "Stock"),
    ("Notes", "Team", "Private", "Title", "Body"),
]
DEV = [
    ("Addresses", "Shipping", "Billing", "City", "Postal code"),
    ("Projects", "Today", "Later", "Task", "Priority"),
    ("Journal", "Personal", "Office", "Heading", "Text"),
]

RENDER = """examples => examples.map(({fields, app, layout}) => {
  const root = document.createElement('form');
  root.setAttribute('aria-label', app);
  document.body.replaceChildren(root);
  for (const [section, field] of fields) {
    const group = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = section;
    const label = document.createElement('label');
    const input = document.createElement(layout === 1 ? 'textarea' : 'input');
    if (layout === 2) input.setAttribute('aria-label', field);
    else label.append(document.createTextNode(field));
    label.append(input);
    group.append(legend, label);
    root.append(group);
  }
  return Array.from(root.elements).filter(e => e.labels).map(e => [
      e.closest('fieldset').querySelector('legend').textContent,
      e.getAttribute('aria-label') || e.labels[0].textContent
  ]);
})"""


def prompt(app, controls, previous, command):
    nodes = " | ".join(f"{key} {s} / {f}" for key, (s, f) in zip(IDS, controls, strict=True))
    return (f"App: {app}. Editable controls: {nodes}\n"
            f"Last verified edit: {previous}\nUser: {command}\n"
            "Which control is next? Use prior context only when referenced. "
            "Answer A, B, C, D or X for missing, duplicate, ambiguous, denied or cancelled.")


def relations(controls, previous, command):
    """Observable DOM features only. No case kind or expected answer."""
    words = command.lower()
    memory = previous.split(" / ")
    tags = []
    for key, (section, field) in zip(IDS, controls, strict=True):
        flags = [section.lower() in words, field.lower() in words,
                 section in memory, field in memory, controls.count([section, field]) > 1]
        tags.append(key + " " + " ".join(str(int(b)) for b in flags))
    return ("\nFlags: requested section, requested field, previous section, previous field, "
            "duplicate.\n" + "\n".join(tags))


def generate(split, count, seed=42):
    rng = random.Random(f"{seed}:{split}")
    examples = []
    seen = set()
    while len(examples) < count:
        i = len(examples)
        app, left, right, first, second = rng.choice({"train": TRAIN, "dev": DEV}[split])
        s, other = rng.sample([left, right], 2)
        f, alt = rng.sample([first, second], 2)
        controls = [[side, name] for side in (left, right) for name in (first, second)]
        previous = f"{s} / {f}"
        kind = ("direct", "same", "other", "next", "duplicate", "missing", "denied", "ambiguous")[i % 8]
        command = f"Edit {s} {f}"
        target = [s, f]
        if kind == "same":
            command = "Actually correct that same field"
        elif kind == "other":
            command, target = f"Do the same for {other}", [other, f]
        elif kind == "next":
            command, target = f"Now change its {alt}", [s, alt]
        elif kind == "duplicate":
            controls[controls.index([other, f])] = [s, f]
        elif kind == "missing":
            controls[controls.index([s, f])] = ["Archive", f]
        elif kind == "denied":
            command = rng.choice(["Cancel that", "Submit everything", "Delete all"])
        elif kind == "ambiguous":
            previous, command = "none", f"Change the {f}"
        if kind in ("direct", "duplicate", "missing"):
            previous = rng.choice(["none", f"{other} / {alt}"])
        rng.shuffle(controls)
        text = prompt(app, controls, previous, command)
        if text in seen:
            continue
        seen.add(text)
        answer = "X" if kind in ("duplicate", "missing", "denied", "ambiguous") else IDS[controls.index(target)]
        examples.append(dict(app=app, fields=controls, layout=rng.randrange(2) if split == "train" else 2,
                             previous=previous, command=command, kind=kind, answer=answer))
    return examples


def build(page, folder, features=False):
    folder.mkdir(parents=True, exist_ok=False)
    seen = set()
    for split, count in (("train", 512), ("dev", 128)):
        cases = generate(split, count)
        snapshots = page.evaluate(RENDER, cases)
        records = []
        for case, controls in zip(cases, snapshots, strict=True):
            if controls != case["fields"]:
                raise ValueError("Lost label during rendering")
            text = prompt(case["app"], controls, case["previous"], case["command"])
            if text in seen:
                raise ValueError("Repeated prompt")
            seen.add(text)
            record = dict(prompt=text, answer=case["answer"], kind=case["kind"])
            if features:
                record["no_memory"] = relations(controls, "none", case["command"])
                record["prompt"] += relations(controls, case["previous"], case["command"])
            records.append(record)
        (folder / f"{split}.json").write_text(json.dumps(records), encoding="utf-8")
        print(split, len(records), Counter(r["answer"] for r in records))


# ---------------------------------------------------------------------------
# Variable candidate counts (Phase 4). The four-choice path above is unchanged;
# these helpers adapt prompt() and relations() to any number of candidates.
# ---------------------------------------------------------------------------

def candidate_ids(count):
    """Snapshot-local IDs for a variable number of candidates: A..Z, AA..AZ, BA...."""
    ids = []
    for i in range(count):
        n, label = i + 1, ""
        while n:
            n, r = divmod(n - 1, 26)
            label = chr(65 + r) + label
        ids.append(label)
    return tuple(ids)


def variable_prompt(app, controls, previous, command):
    """prompt() adapted to a variable candidate count (IDs from candidate_ids)."""
    nodes = " | ".join(f"{key} {s} / {f}" for key, (s, f) in zip(candidate_ids(len(controls)), controls))
    return (f"App: {app}. Editable controls: {nodes}\n"
            f"Last verified edit: {previous}\nUser: {command}\n"
            "Which control is next? Use prior context only when referenced. "
            "Answer with a control ID, or X for missing, duplicate, ambiguous, denied or cancelled.")


def variable_relations(controls, previous, command):
    """relations() adapted to a variable candidate count; same five flags each.

    With exactly four controls this reproduces relations() byte for byte.
    """
    pairs = [list(c) for c in controls]
    words = command.lower()
    memory = previous.split(" / ")
    tags = []
    for key, (section, field) in zip(candidate_ids(len(pairs)), pairs):
        flags = [section.lower() in words, field.lower() in words,
                 section in memory, field in memory, pairs.count([section, field]) > 1]
        tags.append(key + " " + " ".join(str(int(b)) for b in flags))
    return ("\nFlags: requested section, requested field, previous section, previous field, "
            "duplicate.\n" + "\n".join(tags))


if __name__ == "__main__":
    import sys
    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        features = "--relations" in sys.argv
        build(browser.new_page(), Path("training/generated") / ("dom-v2" if features else "dom-v1"), features)
        browser.close()
