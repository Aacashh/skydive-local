"""Explicit one-time download of pinned ASR assets."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
LOCK = json.loads((ROOT / "assets.lock.json").read_text(encoding="utf-8"))


def verify_asset(filename, content, digests):
    if filename == "tokens.txt":
        header = f"blob {len(content)}\0".encode("ascii")
        return hashlib.sha1(header + content).hexdigest() == digests["tokens_git_blob"]
    return hashlib.sha256(content).hexdigest() == digests[filename.split(".")[0]]


def main():
    model = LOCK["model"]
    ASSETS.mkdir(exist_ok=True)
    filenames = {
        f"{part}.onnx": f"{part}-epoch-99-avg-1-chunk-16-left-128.int8.onnx"
        for part in ("encoder", "decoder", "joiner")
    }
    filenames["tokens.txt"] = "tokens.txt"
    for local, remote in filenames.items():
        path = ASSETS / local
        if path.is_file() and verify_asset(local, path.read_bytes(), model["files"]):
            print(f"Verified {local}", flush=True)
            continue
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{remote}"
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read(80 * 2**20 + 1)
        if not verify_asset(local, content, model["files"]):
            raise ValueError(f"Checksum mismatch for {local}")
        scratch = path.with_suffix(".download")
        scratch.write_bytes(content)
        scratch.replace(path)
        print(f"Prepared {local} ({len(content):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
