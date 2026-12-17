"""Launch one bounded T4 pilot from WSL and retrieve only synthetic results and LoRA."""
from pathlib import Path
import subprocess
import sys
import zipfile
import time


def run(name, dataset="dom-v1"):
    cli = [str(Path.home()/".local/bin/colab"), "--auth=oauth2"]
    folder = Path("training/output") / name
    folder.mkdir(exist_ok=False, parents=True)
    with zipfile.ZipFile(folder/"dom.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("training/__init__.py", "training/train.py", "training/dataset.py", "form_policy.py",
                  "training/dom_train.py"):
            z.write(f)
        for split in ("train.json", "dev.json"):
            z.write(Path("training/generated") / dataset / split, split)

    def call(action, *args, timeout=240):
        subprocess.run([*cli, action, "-s", name, *args], timeout=timeout, check=True)

    # Remove an incompatible optional extension before importing transformers.
    setup = Path("training/cloud_setup.py").read_text().replace(
        "from huggingface_hub import snapshot_download",
        "subprocess.run([sys.executable,'-m','pip','uninstall','-y','torchao'],check=True)\n"
        "from huggingface_hub import snapshot_download")
    (folder/"setup.py").write_text(setup)
    try:
        call("new", "--gpu", "T4", timeout=660)
        call("exec", "-f", folder/"setup.py")
        call("upload", folder/"dom.zip", "/content/dom.zip")
        call("exec", "--timeout", "0", "-f", "training/dom_remote.py", timeout=2800)
        call("download", "/content/result/run.json", folder/"run.json")
        for attempt in range(3):
            try:
                call("download", "/content/dom-result.zip", folder/"result.zip", timeout=300)
                with zipfile.ZipFile(folder/"result.zip") as z:
                    if z.testzip() or z.read("run.json") != (folder/"run.json").read_bytes():
                        raise ValueError("Damaged export")
                    for f in ("adapter_model.safetensors", "adapter_config.json"):
                        (folder/f).write_bytes(z.read(f))
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)
    finally:
        for attempt in range(3):
            try:
                call("stop", timeout=90)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)


if __name__ == "__main__":
    run(*sys.argv[1:])
