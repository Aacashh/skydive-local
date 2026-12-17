"""Run from WSL. The default check is read-only on Colab and never allocates a VM."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("form_policy.py", "training/__init__.py", "training/dataset.py",
         "training/train.py", "training/requirements.txt")


def pack(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
        for name in FILES:
            content = (ROOT / name).read_bytes()
            if name.endswith(".py"):
                compile(content, name, "exec")
            out.writestr(name, content)
    with zipfile.ZipFile(path) as bundle:
        if bundle.testzip() or tuple(bundle.namelist()) != FILES:
            raise RuntimeError("Pilot bundle validation failed")
    print(f"Packed {len(FILES)} source files. SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def execute(cli, folder, gpu=None):
    bundle = folder / "training.zip"
    pack(bundle)

    def call(*args, timeout=120):
        subprocess.run([cli, "--auth=oauth2", *args], check=True, timeout=timeout)

    call("sessions")
    if not gpu:
        print("Read-only check complete. No runtime requested.")
        return
    name = "skydive-" + secrets.token_hex(5)
    print("Starting paid pilot", name, flush=True)
    try:
        call("new", "-s", name, "--gpu", gpu, timeout=300)
        call("upload", "-s", name, str(bundle), "/content/training.zip")
        call("exec", "-s", name, "--timeout", "0", "-f",
             str(ROOT / "training" / "launch_training.py"), timeout=2700)
        result = folder / f"{name}.zip"
        call("download", "-s", name, "/content/results.zip", str(result), timeout=300)
        with zipfile.ZipFile(result) as archive:
            if archive.testzip() or not {"sft/run.json", "sft/adapter_model.safetensors",
                                         "sft/adapter_config.json"} <= set(archive.namelist()):
                raise RuntimeError("Expected adapter or training report missing")
            report = json.loads(archive.read("sft/run.json"))
            if (report["stage"] != "sft" or report["smoke"] or report["status"] != "complete"
                    or report["requested_steps"] != 20 or report["completed_steps"] != 20
                    or report["optimizer_updates"] != 20):
                raise RuntimeError(f"Incomplete pilot. Inspect {result}")
        print("Downloaded", result)
    finally:
        # A failed or interrupted 'new' can still allocate remotely. Only target
        # this randomly named session and allow delayed creation to settle.
        for delay in (0, 5, 15):
            if delay:
                time.sleep(delay)
            try:
                call("stop", "-s", name)
                break
            except subprocess.SubprocessError as error:
                if delay == 15:
                    raise RuntimeError(f"Could not confirm teardown of {name}. Check colab sessions.") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid-gpu", choices=["A100", "L4"], help="Allocate one paid 20-step pilot")
    parser.add_argument("--pack-only", action="store_true", help="No Colab connection")
    args = parser.parse_args()
    folder = ROOT / "training" / "output"
    if args.pack_only:
        pack(folder / "training.zip")
    else:
        cli = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
        execute(cli, folder, args.paid_gpu)
