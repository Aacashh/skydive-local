"""One bounded GPU job per CLI. Dry run unless explicitly started."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import zipfile

from training import owl_colab as cli
from training.workflow_env import episode
from training.workflow_train import REV

HERE = Path(__file__).resolve().parent
FILES = ("workflow_env.py", "workflow_train.py", "__init__.py", "requirements.txt")


def token():
    value = os.getenv("HF_TOKEN", "")
    config = HERE.parents[1]/".env"
    if not value and config.is_file():
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            key, _, val = line.partition("=")
            if key.strip() == "HF_TOKEN":
                value = val.strip().strip("'\"")
                break
    if not re.fullmatch("hf_[A-Za-z0-9]{20,}", value):
        raise RuntimeError("Configure HF_TOKEN before allocating a runtime")
    return value


def upload_auth(name):
    # Never pass credentials through command arguments, environment of the CLI,
    # saved exec history, source archives or result files.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"workflow.auth"
        path.write_text(token(), encoding="ascii")
        cli.call(name, "upload", path, "/content/workflow.auth", capture=True).check_returncode()


def fetch(name, folder, gpu, seed, final, expected=None):
    partial = folder/"partial.zip"
    result = cli.call(name, "download", "/content/result/output.zip", partial,
                      capture=True, timeout=180)
    if result.returncode:
        return False
    with zipfile.ZipFile(partial) as z:
        metrics = json.loads(z.read("metrics.json"))
        sources = expected or {f:sha256((HERE/f).read_bytes()).hexdigest() for f in FILES[:2]}
        if (z.testzip() or gpu not in metrics["gpu"] or metrics["seed"] != seed or
                metrics["revision"] != REV or metrics["smoke"] or
                metrics["source_sha256"] != sources):
            raise ValueError("Mismatched checkpoint")
        if final and not metrics["complete"]:
            return False
        for stage in (("supervised", "reward") if final else ("supervised",)):
            if not z.getinfo(stage+"/adapter_model.safetensors").file_size:
                raise ValueError("Missing adapter")
    partial.replace(folder/("output.zip" if final else "checkpoint.zip"))
    (folder/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Verified local backup", metrics["updates"][-1], flush=True)
    return True


def backup(name, folder, gpu, seed, done, expected=None):
    while not done.wait(30):
        try:
            fetch(name, folder, gpu, seed, False, expected)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
            print("Retrying backup", type(exc).__name__, flush=True)


def main(start=False, wayfind=False):
    windows = os.name == "nt"
    gpus = ("A100", "L4") if windows else ("A100", "L4", "T4")
    seed = 217 if windows else 631
    expected = None
    if wayfind:
        if not windows:
            raise RuntimeError("Use the Windows Colab CLI for this experiment.")
        from .wayfinding import preflight
        from .wayfind_train import digests
        preflight()
        expected = digests()
        if not cli.CLI.is_file():
            raise RuntimeError("Windows Colab CLI not installed")
    else:
        for split in ("train", "dev", "test"):
            for i in range(160):
                episode(split, i)
    print("Preflight passed", gpus, "seed", seed, flush=True)
    if not start:
        return
    if wayfind:
        print("Windows CLI · one GPU · 120 seconds between capacity attempts",flush=True)
        name, gpu = cli.acquire(0,120,gpus=gpus,per_attempt=True)
    else:
        token()
        name, gpu = cli.acquire(1, 60, gpus=gpus)
    folder = HERE/"output"/name
    try:
        folder.mkdir(parents=True)
        print("Assigned", name, gpu, flush=True)
        with zipfile.ZipFile(folder/"workflow.zip", "w") as archive:
            if wayfind:
                for f,digest in expected.items():
                    raw = (HERE.parent/f).read_bytes()
                    if sha256(raw).hexdigest()!=digest:
                        raise RuntimeError("Source changed while waiting for GPU")
                    archive.writestr(f,raw)
            else:
                for f in FILES:
                    archive.write(HERE/f, "training/"+f)
            archive.writestr("gpu", gpu)
            archive.writestr("seed", str(seed))
        cli.call(name, "upload", folder/"workflow.zip", "/content/workflow.zip")
        if not wayfind:
            upload_auth(name)
        done = threading.Event()
        sync = threading.Thread(target=backup, args=(name, folder, gpu, seed, done, expected), daemon=True)
        sync.start()
        try:
            cli.call(name, "exec", "--timeout", "0", "-f", HERE/"workflow_worker.py", timeout=10200)
        except subprocess.CalledProcessError:
            # Some CLI disconnects leave the kernel running. Keep downloading
            # while that job can still finish, without allocating a second GPU.
            print("Exec failed. Checking for remote completion.", flush=True)
            for _ in range(30):
                time.sleep(20)
                log = folder/"workflow.log"
                result = cli.call(name, "download", "/content/workflow.log", log, capture=True, timeout=40)
                if result.returncode:
                    continue
                body = log.read_text(encoding="utf8",errors="replace")
                if "Finished " in body:
                    break
                if "Traceback (most recent call last)" in body:
                    raise
        finally:
            done.set()
            sync.join()
            try:
                cli.call(name, "download", "/content/workflow.log", folder/"workflow.log", capture=True)
            except subprocess.TimeoutExpired:
                print("Log download timed out. Checking adapter archive.", flush=True)
        for _ in range(3):
            try:
                if fetch(name, folder, gpu, seed, True, expected):
                    return folder/"output.zip"
            except (OSError, subprocess.SubprocessError, zipfile.BadZipFile):
                pass
            time.sleep(5)
        raise RuntimeError("Final download incomplete")
    finally:
        cli.stop(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--wayfind", action="store_true")
    args = parser.parse_args()
    archive = main(**vars(args))
    if archive and args.wayfind:
        print("GPU released. Running local-only voice regression.",flush=True)
        python = HERE.parent/".venv-training/Scripts/python.exe"
        free = int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"],text=True,timeout=10))
        if free>=4600:
            subprocess.run([str(python),"-X","utf8","-m","training.wayfind_local",str(archive)],
                           cwd=HERE.parent,check=True,timeout=1200)
        else:
            print("Local evaluation deferred due to GPU memory. Saved",archive,flush=True)
