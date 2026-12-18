"""Colab worker for a single allocated GPU. Only launched by the explicit --start path."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile


def main():
    from google.colab import runtime
    # Backup if the WSL transport disappears while the worker is alive.
    start = time.monotonic()
    os.chdir("/content")
    with zipfile.ZipFile("owl.zip") as z:
        hours = int(z.read("time_limit_hours.txt")) if "time_limit_hours.txt" in z.namelist() else 3
        if hours not in (3,7):
            raise ValueError("Unexpected training time limit")
        time_limit = hours*3600
        timer = threading.Timer(time_limit+900,runtime.unassign)
        timer.daemon = True
        timer.start()
        workflows = "operator-v3.json" in z.namelist()
        if workflows:
            for filename in ("operator-v3.png","operator-v3.json","operator_env.py","operator_data.py",
                             "operator_v3.py","operator_objective.py"):
                Path(filename).write_bytes(z.read(filename))
            if "parent.safetensors" in z.namelist():
                Path("parent.safetensors").write_bytes(z.read("parent.safetensors"))
            for filename in ("resume_state.pt","supervised/adapter_model.safetensors",
                             "supervised/adapter_config.json"):
                if filename in z.namelist():
                    path = Path(filename)
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(z.read(filename))
        requested = z.read("gpu.txt").decode()
        actual = subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True)
        if requested not in ("L4","H100","A100","T4") or requested not in actual.upper():
            raise RuntimeError("Unexpected GPU. Aborting before model download.")
        print(actual,flush=True)
        for filename in ("keys.png","palette.png","tools.png","panels.json","owl_windows.py",
                         "windows_vision.py","owl_recipe.py","manifest.json","tiles.png","controls.json",
                         "train.json","dev.json","test.json","fluent-license.txt","sources.json"):
            Path(filename).write_bytes(z.read(filename))
        if "/content" not in sys.path:
            sys.path.insert(0,"/content")
        from owl_recipe import validate,FILES
        validate({k:Path(k).read_bytes() for k in FILES|{"manifest.json"}},z.read("digest.txt").decode())
    pip = [sys.executable,"-m","pip"]
    subprocess.run([*pip,"uninstall","-y","torchao"],check=True)
    subprocess.run([*pip,"install","-q","transformers==5.22.2","peft==0.20.0",
                    "accelerate==1.16.0","Pillow==11.3.0"],check=True)
    with open("train.log","w") as log:
        telemetry = Path("gpu.csv")
        telemetry.write_text("elapsed_s,util_pct,memory_used_mib,memory_total_mib,power_w\n")
        job = subprocess.Popen([sys.executable,"-u","owl_windows.py","--operator-v3" if workflows else "--compare"],
                               stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS="1"))
        while job.poll() is None:
            if time.monotonic()-start>time_limit-240:
                job.terminate()
                job.wait(timeout=60)
                print("Time budget reached. Collecting completed stages.",flush=True)
                break
            try:
                job.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    stats = subprocess.check_output(
                        ["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                         "--format=csv,noheader,nounits"],text=True,timeout=5).strip().splitlines()
                    with telemetry.open("a") as out:
                        for line in stats:
                            out.write(f"{time.monotonic()-start:.1f},{line}\n")
                except (OSError,subprocess.SubprocessError):
                    print("No GPU telemetry for this interval",flush=True)
                print(Path("train.log").read_text()[-400:],flush=True)
    print(Path("train.log").read_text()[-1600:])
    with zipfile.ZipFile("output.zip","w") as z:
        for file in [Path("metrics.json"),Path("manifest.json"),Path("train.log"),telemetry,*Path("warm").glob("*"),
                     *Path("reward").glob("*"),*Path("supervised").glob("*")]:
            if file.is_file():
                z.write(file)
    if job.returncode:
        raise RuntimeError("Comparison failed")


if __name__=="__main__":
    main()
