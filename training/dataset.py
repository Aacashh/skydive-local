"""Generate owned, split-disjoint form images and optional DeskForge training examples."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

from form_policy import TARGETS, prompt

DATA = Path(__file__).parent / "generated"
REVISION = "7a3923760e65974825aba6f21073e4e146a361c5"
DESKFORGE = f"https://huggingface.co/datasets/docling-project/DeskForge-1M/resolve/{REVISION}/demo/transitions/train.tar"
ARCHIVE_SHA = "cc48a06d6e3f705901d82a7890d8f6ccaeb588dbcddfdbca13de017e5c639bd7"
SPLITS = {
    "train": (("Delivery", "Invoice"), ("Home", "Work"), ("Pickup", "Return"),
              ("Recipient", "Sender"), ("Destination", "Origin"), ("Main", "Backup")),
    "dev": (("Business", "Personal"), ("Office", "Warehouse")),
    "test": (("Shipping", "Billing"), ("Primary", "Secondary")),
}
VALUES = (("city", ("Lima", "Oslo", "Tokyo", "Madrid", "Boston")),
          ("postal code", ("10001", "01820", "45009", "80000", "47890")))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(rows, style):
    bg, fg = (("#eef3fb", "#192e46"), ("#fffaf2", "#402d1a"),
              ("#162638", "#f8fafc"))[style]
    image = Image.new("RGB", (640, 432), bg)
    pen = ImageDraw.Draw(image)
    label = ImageFont.load_default(size=21)
    heading = ImageFont.load_default(size=26)
    pen.text((24, 14), "Address draft", font=heading, fill=fg)
    for index, (name, value) in enumerate(rows):
        y = 78 + index * 79
        pen.text((25, y), TARGETS[index], font=heading, fill=fg)
        pen.text((78, y + 2), name, font=label, fill=fg)
        pen.rounded_rectangle((350, y - 9, 611, y + 43), 6, fill="white", outline="#94a3b8")
        pen.text((360, y + 2), value, font=label, fill="#202a34")
    pen.text((489, 390), "Submit", font=label, fill="#8290a3")
    return image


def synthetic(split, count, seed):
    rng = random.Random(f"{seed}-{split}")
    for i in range(count):
        sections = rng.choice(SPLITS[split])
        fields = [(f"{section} {kind}", rng.choice(values) if rng.random() < .65 else "")
                  for section in sections for kind, values in VALUES]
        rng.shuffle(fields)
        kind, values = rng.choice(VALUES)
        field = f"{rng.choice(sections)} {kind}"
        value = rng.choice([v for v in values if (field, v) not in fields])
        instruction = rng.choice([f"Fill in the {field} with {value}",
                                  f"The new {field} is {value}", f"Set {field} to {value}"])
        if i % 5 == 0:
            instruction = rng.choice([f"Set the {kind} to {value}", "Submit the form",
                                      "Cancel the edit", "Change the phone number"])
            answer = "ASK"
        else:
            answer, = [key for key, (name, _) in zip(TARGETS, fields) if name == field]
        style = rng.randrange(3)
        yield render(fields, style), {
            "id": f"{split}-{i:05}", "source": "owned-v1", "family": "-".join(sections),
            "prompt": prompt(instruction), "answer": answer,
            "rows": fields, "instruction": instruction, "style": style,
        }


def public_examples(path, seed):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DESKFORGE, timeout=180) as stream:
            content = stream.read(185702401)
        if hashlib.sha256(content).hexdigest() != ARCHIVE_SHA:
            raise ValueError("DeskForge download hash mismatch")
        path.write_bytes(content)
    if digest(path) != ARCHIVE_SHA:
        raise ValueError("DeskForge archive hash mismatch")
    rng = random.Random(seed)
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.name.endswith(".transition.json"):
                continue
            row = json.load(archive.extractfile(member))
            x, y = row["action"]["point_px"]
            w, h = row["scene"]["width"], row["scene"]["height"]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Invalid action coordinate")
            # The output denotes the recorded click quadrant. Neither the annotated target
            # image nor the post-action screen is available to the policy.
            before = archive.extractfile(member.name.removesuffix(".transition.json") + ".before.png")
            image = Image.open(BytesIO(before.read())).convert("RGB")
            if image.size != (w, h):
                raise ValueError("Invalid pre-action dimensions")
            image.thumbnail((768, 576), Image.Resampling.LANCZOS)
            choices = list(TARGETS)
            rng.shuffle(choices)
            question = (f"Locate the click for this request: {row['instruction']['text']}\n"
                        f"Return only the quoted quadrant ID. Top left {choices[0]}, "
                        f"top right {choices[1]}, bottom left {choices[2]}, bottom right {choices[3]}.")
            yield image, {
                "id": row["transition_id"], "source": f"DeskForge-1M@{REVISION}",
                "family": row["episode_id"], "prompt": question,
                "answer": choices[2 * int(y >= h / 2) + int(x >= w / 2)],
            }


def build(destination, seed=17, count=1000, archive=None):
    sources = {split: synthetic(split, count if split == "train" else max(20, count // 5), seed)
               for split in SPLITS}
    if archive:
        sources["deskforge_train"] = public_examples(archive, seed)
    write_splits(destination, seed, sources)


def write_splits(destination, seed, sources):
    destination.mkdir(exist_ok=True, parents=True)
    manifest = {"seed": seed, "splits": {}}
    image_sets = {}
    for split, examples in sources.items():
        images = destination / split
        images.mkdir(exist_ok=True)
        output = destination / f"{split}.jsonl"
        records = []
        seen = set()
        for index, (image, row) in enumerate(examples):
            file = images / f"{index:05}.png"
            image.save(file, compress_level=1)
            sha = digest(file)
            if any(sha in others for others in image_sets.values()):
                raise ValueError("Identical image across splits")
            seen.add(sha)
            records.append(json.dumps(dict(row, image=f"{split}/{file.name}", image_sha256=sha)))
        if not records:
            raise ValueError(f"Empty split {split}")
        image_sets[split] = seen
        output.write_text("\n".join(records) + "\n", encoding="utf-8", newline="\n")
        manifest["splits"][split] = {"rows": len(records), "images": len(seen), "sha256": digest(output)}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--deskforge", action="store_true", help="Verify or download the 186 MB preview.")
    args = parser.parse_args()
    build(args.output, args.seed, args.count, Path("assets/deskforge-train.tar") if args.deskforge else None)
