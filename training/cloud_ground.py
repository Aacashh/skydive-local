"""Run on Colab via exec. Model preparation runs separately."""
from pathlib import Path
import subprocess,sys,time,zipfile,shutil,os
root=Path("/content")
os.chdir(root)
subprocess.run([sys.executable,"-m","pip","uninstall","-y","torchao"],check=True)
for i in range(120):
    if (root/"ready").exists(): break
    if i%6==0: print((root/"setup.log").read_text()[-700:],flush=True)
    if "Traceback (most recent call last)" in (root/"setup.log").read_text(): raise RuntimeError("Setup failed")
    time.sleep(5)
else: raise TimeoutError("Model setup")
with zipfile.ZipFile("ground.zip") as z:
    for name in ("form_policy.py","training/__init__.py","training/dataset.py","training/train.py","training/ground.py"):
        path=root/name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(z.read(name))
with open("gpu.csv","w") as f:
    proc_gpu=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,memory.used,memory.total","--format=csv,nounits","-l","2"],stdout=f)
    try:
        with open("train.log","w") as log:
            job=subprocess.Popen([sys.executable,"-u","-m","training.ground"],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1"))
            for _ in range(360):
                time.sleep(5)
                print(Path("train.log").read_text()[-500:],flush=True)
                if job.poll() is not None: break
            else:
                job.kill()
                raise TimeoutError("Training exceeded 30 minutes")
            if job.returncode: raise RuntimeError(Path("train.log").read_text()[-2000:])
    finally:
        proc_gpu.terminate()
        proc_gpu.wait()
shutil.copyfile("gpu.csv","ground-result/gpu.csv")
shutil.make_archive("ground-finished","zip","ground-result")
import hashlib,json
blob=Path("ground-finished.zip").read_bytes()
parts=[blob[i:i+8*1024**2] for i in range(0,len(blob),8*1024**2)]
for i,data in enumerate(parts):
    Path(f"export-{i}.part").write_bytes(data)
Path("export.json").write_text(json.dumps(dict(count=len(parts),sha256=hashlib.sha256(blob).hexdigest())))
print("EXPORT_READY")
