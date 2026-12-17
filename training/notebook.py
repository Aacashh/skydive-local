"""Create a self-contained, readable Colab notebook with only training source."""
import json
from pathlib import Path

cells=[]
def code(text):
    cells.append(dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))

cells.append(dict(cell_type="markdown",metadata={},source=["# Skydive · Qwen3.5 4B visual grounding\nRun all on a BF16-capable GPU. Synthetic data only. The final cell downloads the adapter and stops the runtime."]))
code('''import torch,subprocess,sys,os,threading,time
from google.colab import runtime,files
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name())
timer=threading.Timer(3600,runtime.unassign)
timer.daemon=True
timer.start()
Path("training").mkdir(exist_ok=True)
''')
for f in ["form_policy.py","training/__init__.py","training/train.py","training/dataset.py","training/ground.py"]:
    code("%%writefile "+f+"\n"+Path(f).read_text(encoding="utf8"))
setup=Path("training/cloud_setup.py").read_text().split('"""')[1]
code('''setup_code='''+repr(setup)+'''
subprocess.run([sys.executable,"-u","-c",setup_code],check=True,env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS="1"))
''')
body=Path("training/cloud_ground.py").read_text().split('with open("gpu.csv"')[1].split("import hashlib")[0]
code('''import shutil
subprocess.run([sys.executable,"-m","pip","uninstall","-y","torchao"],check=True)
with open("gpu.csv"'''+body+'''
shutil.copyfile("ground-finished.zip","sky-ground17-result.zip")
files.download("sky-ground17-result.zip")
print("DOWNLOAD STARTED. Releasing runtime in 180 seconds.")
time.sleep(180)
runtime.unassign()
''')
nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator="GPU",colab=dict(gpuType="A100"),
    kernelspec=dict(name="python3",display_name="Python 3")),cells=cells)
for c in cells:
    s="".join(c["source"])
    if c["cell_type"]=="code" and not s.startswith("%%"): compile(s,"notebook","exec")
Path("training/output/Skydive-Grounding.ipynb").write_text(json.dumps(nb),encoding="utf8")
