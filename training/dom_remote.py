"""Colab worker. Only the synthetic data and five source files enter this runtime."""
import os, subprocess, sys, shutil, zipfile, time
from pathlib import Path
os.chdir("/content")
for i in range(180):
    if Path("ready").exists():
        break
    if "Traceback (most recent call last)" in Path("setup.log").read_text():
        raise RuntimeError(Path("setup.log").read_text()[-1200:])
    if i % 12 == 0:
        print("Preparing weights", i*5, flush=True)
    time.sleep(5)
else:
    raise TimeoutError(Path("setup.log").read_text()[-1200:])
with zipfile.ZipFile("dom.zip") as z:
    for name in ("training/__init__.py", "training/train.py", "training/dataset.py", "form_policy.py",
                 "training/dom_train.py", "train.json", "dev.json"):
        path = Path(name)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(z.read(name))
with open("dom.log", "w") as log:
    job = subprocess.Popen([sys.executable, "-u", "-m", "training.dom_train"], stdout=log,
                           stderr=subprocess.STDOUT, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    for _ in range(360):
        if job.poll() is not None:
            break
        time.sleep(5)
        if _ % 6 == 0:
            print(Path("dom.log").read_text()[-240:], flush=True)
    else:
        job.kill()
        raise TimeoutError("30 minute training cap")
    if job.returncode:
        raise RuntimeError(Path("dom.log").read_text()[-2200:])
shutil.make_archive("dom-result", "zip", "result")
print(Path("dom.log").read_text()[-550:])
