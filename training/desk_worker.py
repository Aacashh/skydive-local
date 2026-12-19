"""Run in a new Colab kernel, with a remote release watchdog."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile
from google.colab import runtime

# Files extracted from desk.zip into /content.  This is desk_worker's own
# explicit copy of the bundle list (desk_colab.BUNDLE + ROOT_BUNDLE); the
# factor tests parse this tuple from the source and assert the two stay
# identical and cover desk_train's import closure.
BUNDLE_FILES = ("desk_train.py","desk_env.py","desk_tasks.py","desk_state.py",
                "desk_render.py","desk_score.py","desk_eval.py","desk_collect.py","desk_policy.py",
                "desk_objective.py","desk_replay.py","desk_shadow.py",
                "decision.py","promotion_gates.py",
                "turns.json","requirements.txt")

os.chdir("/content")
watchdog = threading.Timer(11700,runtime.unassign)
watchdog.daemon = True
watchdog.start()
actual = subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True)
print(actual,flush=True)
with zipfile.ZipFile("desk.zip") as archive:
    requested = archive.read("gpu.txt").decode()
    if requested not in ("A100","L4") or requested not in actual.upper():
        raise RuntimeError("Wrong accelerator")
    if "smoke.flag" in archive.namelist():
        Path("smoke").mkdir()
        os.chdir("/content/smoke")
    for name in BUNDLE_FILES:
        Path(name).write_bytes(archive.read(name))
    if "smoke.flag" in archive.namelist():
        Path("smoke.flag").write_bytes(b"1")
    for optional in ("experiment.json", "baseline_dev.json"):
        if optional in archive.namelist():
            Path(optional).write_bytes(archive.read(optional))
    if "parent.json" in archive.namelist():
        for name in ("parent.json","parent.safetensors"):
            Path(name).write_bytes(archive.read(name))
pip = [sys.executable,"-m","pip"]
subprocess.run([*pip,"uninstall","-y","torchao"],check=True)
subprocess.run([*pip,"install","-q","-r","requirements.txt"],check=True)
printed = 0


def stream_new_logs():
    global printed
    if not Path("train.log").is_file():
        return
    raw = Path("train.log").read_bytes()
    if len(raw) > printed:
        chunk = raw[printed:].decode("utf8", errors="replace")
        printed = len(raw)
        sys.stdout.write(chunk)
        sys.stdout.flush()


with open("gpu.csv", "w") as samples, open("train.log","w",encoding="utf8") as log:
    monitor = subprocess.Popen([
        "nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv", "-l", "5"], stdout=samples)
    try:
        job = subprocess.Popen([sys.executable,"-u","desk_train.py"],stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS="1"))
        while job.poll() is None:
            try:
                job.wait(10)
            except subprocess.TimeoutExpired:
                stream_new_logs()
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
stream_new_logs()
os.chdir("/content")
if job.returncode:
    raise RuntimeError(f"Desk training failed with exit code {job.returncode}")
