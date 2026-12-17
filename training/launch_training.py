"""Remote entry point for a newly allocated Colab kernel. See colab_pilot.py."""
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def launch(content=Path("/content")):
    package = content / "training.zip"
    root = content / "skydive"
    required = {"form_policy.py", "training/__init__.py", "training/dataset.py",
                "training/train.py", "training/requirements.txt"}
    with zipfile.ZipFile(package) as source:
        if set(source.namelist()) != required or len(source.namelist()) != len(required):
            raise ValueError("Unexpected source bundle")
        root.mkdir()
        for name in required:
            file = root / name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(source.read(name))

    def run(*args, timeout=600, allow_partial=False):
        process = subprocess.run([sys.executable, "-u", *args], cwd=root, timeout=timeout)
        if not (allow_partial and process.returncode == 2):
            process.check_returncode()

    run("-c", "import torch\nassert torch.cuda.is_available() and torch.cuda.is_bf16_supported()\n"
        "print(torch.__version__, torch.cuda.get_device_name(0))")
    run("-m", "pip", "install", "-q", "-r", "training/requirements.txt")
    run("-m", "training.dataset")
    run("-m", "training.train", "--steps", "20", "--accumulate", "4", "--eval-count", "8",
        "--output", "training/output/sft", timeout=1800, allow_partial=True)
    out = root / "training/output"
    shutil.copyfile(root / "training/generated/manifest.json", out / "manifest.json")
    shutil.make_archive(str(content / "results"), "zip", out)


if __name__ == "__main__":
    launch()
