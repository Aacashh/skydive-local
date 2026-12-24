"""Run only in a newly assigned Colab kernel. No credentials in notebook source."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile
from google.colab import runtime


def launch():
    os.chdir("/content")
    timer = threading.Timer(10800, runtime.unassign)
    timer.daemon = True
    timer.start()
    auth = Path("/content/workflow.auth")
    try:
        with zipfile.ZipFile("workflow.zip") as archive:
            gpu = archive.read("gpu").decode()
            actual = subprocess.check_output(["nvidia-smi", "--query-gpu=name",
                                              "--format=csv,noheader"], text=True)
            if gpu not in ("A100", "L4", "T4") or gpu not in actual.upper():
                raise RuntimeError("Unexpected GPU")
            print(actual, flush=True)
            seed = int(archive.read("seed"))
            wayfind = "training/wayfind_train.py" in archive.namelist()
            files = ("training/workflow_env.py", "training/workflow_train.py",
                     "training/__init__.py", "training/requirements.txt")
            if wayfind:
                files += ("decision.py","training/nav_env.py","training/nav_policy.py",
                          "training/nav_score.py","training/train_navigation.py",
                          "training/wayfinding.py","training/wayfind_train.py")
            for name in files:
                archive.extract(name)
        pip = [sys.executable, "-m", "pip"]
        subprocess.run([*pip, "uninstall", "-y", "torchao"], check=True)
        subprocess.run([*pip, "install", "-q", "-r", "training/requirements.txt",
                        "bitsandbytes==0.49.2"], check=True)
        env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
        if not wayfind:
            env["HF_TOKEN"] = auth.read_text().strip()
    finally:
        auth.unlink(missing_ok=True)
    with open("workflow.log", "w", encoding="utf8") as log:
        module = "training.wayfind_train" if wayfind else "training.workflow_train"
        with subprocess.Popen([sys.executable, "-u", "-m", module,
                               "result", "--seed", str(seed)], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as job:
            for line in job.stdout:
                if env.get("HF_TOKEN"):
                    line = line.replace(env["HF_TOKEN"], "[redacted]")
                print(line, end="", flush=True)
                print(line, file=log, end="", flush=True)
            if job.wait():
                raise RuntimeError("Training failed. See workflow.log")


launch()
