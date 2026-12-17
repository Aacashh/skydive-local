"""Freeze a synthetic-only training set for offline use. No public archive, logs or models."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import tarfile

from training.dataset import DATA, SPLITS, digest


def package(data=DATA):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    splits = {key: manifest["splits"][key] for key in SPLITS}
    frozen = {"seed": manifest["seed"], "splits": splits}
    output = Path(__file__).with_name("forms-v1.tar.gz")
    with output.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                  mtime=0, compresslevel=6) as stream:
        with tarfile.open(fileobj=stream, mode="w|") as tar:
            def put(name, contents):
                member = tarfile.TarInfo(name)
                member.size = len(contents)
                tar.addfile(member, BytesIO(contents))

            put("manifest.json", json.dumps(frozen, indent=2).encode("utf-8"))
            for split, stats in splits.items():
                index = data / f"{split}.jsonl"
                if digest(index) != stats["sha256"]:
                    raise ValueError("Index hash mismatch")
                records = index.read_text(encoding="utf-8").splitlines()
                if len(records) != stats["rows"]:
                    raise ValueError("Incorrect size")
                put(index.name, index.read_bytes())
                for i, line in enumerate(records):
                    row = json.loads(line)
                    name = f"{split}/{i:05}.png"
                    if (row["source"] != "owned-v1" or row["image"] != name
                            or digest(data / name) != row["image_sha256"]):
                        raise ValueError("Unverified synthetic sample")
                    put(name, (data / name).read_bytes())
    print(output.name, digest(output))


if __name__ == "__main__":
    package()
