"""Matched local selection/refusal examples. No use of the reserved forms test split."""
from argparse import ArgumentParser
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont

from form_policy import TARGETS, prompt
from training.dataset import SPLITS, VALUES, render, write_splits


def draw(rows, style, cards, banner):
    if cards:
        image = Image.new("RGB", (640, 432), ("#dfedf2", "#faeddb", "#213348")[style])
        pen = ImageDraw.Draw(image)
        for i, (label, value) in enumerate(rows):
            x, y = 12 + 312 * (i % 2), 85 + 164 * (i // 2)
            pen.rounded_rectangle((x, y, x+298, y+150), 10, fill="white")
            pen.text((x+12, y+12), TARGETS[i], "#344873", font=ImageFont.load_default(size=26))
            pen.text((x+12, y+53), label, "#1e2533", font=ImageFont.load_default(size=19))
            pen.text((x+12, y+100), value, "#126055", font=ImageFont.load_default(size=22))
    else:
        image = render(rows, style)
        pen = ImageDraw.Draw(image)
    pen.text((24, 48), banner, "white" if style == 2 else "#4c5164", font=ImageFont.load_default(size=16))
    return image


def examples(split, pairs, seed):
    if split not in ("train", "dev"):
        raise ValueError("Only training and development families are available.")
    rng = random.Random(f"contrast-{seed}-{split}")
    for i in range(pairs):
        sections = rng.choice(SPLITS[split])
        rows = [(f"{s} {kind}", rng.choice(values)) for s in sections for kind, values in VALUES]
        rng.shuffle(rows)
        j = rng.randrange(4)
        field, old = rows[j]
        kind = field.split(" ", 1)[1]
        value = rng.choice([v for v in dict(VALUES)[kind] if v != old])
        instruction = rng.choice([f"Set {field} to {value}", f"The new {field} is {value}",
                                  f"Fill in the {field} with {value}"])
        style, cards = rng.randrange(3), rng.choice([True, False])
        banner = "Previously edited: " + rng.choice([field, rows[(j+1) % 4][0]])
        group = ("duplicate", "missing", "duplicate", "missing", "ambiguous", "denied")[i % 6]
        altered = rows.copy()
        other = next(k for k, (name, _) in enumerate(rows) if k != j and name.endswith(kind))
        negative = instruction
        if group == "duplicate":
            altered[other] = (field, rows[other][1])
        elif group == "missing":
            altered[j] = (f"Alternate {kind}", old)
        elif group == "ambiguous":
            negative = f"Set the {kind} to {value}"
        else:
            negative = rng.choice(["Cancel this edit", "Submit the form", "Save and submit"])
        # Some valid examples have a duplicated distractor or an alternate label too.
        if group in ("duplicate", "missing") and rng.random() < .5:
            a, b = [k for k in range(4) if k not in (j, other)]
            name = rows[b][0] if group == "duplicate" else "Alternate " + rows[a][0].split(" ", 1)[1]
            rows[a] = altered[a] = (name, rows[a][1])
        pair = f"{split}-{i:04}"
        for tag, items, text, answer in (("unique", rows, instruction, TARGETS[j]),
                                          (group, altered, negative, "ASK")):
            yield draw(items, style, cards, banner), dict(
                id=f"{pair}-{tag}", pair=pair, group=tag, source="contrast-v1",
                family="-".join(sections), instruction=text, prompt=prompt(text),
                answer=answer, rows=items, field=field, cards=cards, banner=banner, style=style)


def build(folder, seed=17):
    folder.mkdir(parents=True, exist_ok=False)
    write_splits(folder, seed, {"train": examples("train", 320, seed), "dev": examples("dev", 80, seed)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("training/generated/contrast-v1"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    build(args.output, args.seed)
