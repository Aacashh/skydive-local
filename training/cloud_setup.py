import subprocess,sys,os
import threading
from google.colab import runtime
sky_timer=threading.Timer(3600,runtime.unassign)
sky_timer.daemon=True
sky_timer.start()
from pathlib import Path
root=Path("/content")
setup=root/"sky_setup.py"
setup.write_text("""
import subprocess,sys,os
from pathlib import Path
subprocess.run(['nvidia-smi'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==5.22.2','peft==0.20.0','accelerate==1.16.0','safetensors==0.8.0','tokenizers==0.23.3','Pillow==11.3.0'],check=True)
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B',revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',allow_patterns=['*.json','*.safetensors','*.jinja','merges.txt'],max_workers=4)
from transformers import Qwen3_5ForConditionalGeneration
from peft import LoraConfig
Path('/content/ready').touch()
print('READY')
""")
with open(root/"setup.log","w") as log:
    proc=subprocess.Popen([sys.executable,"-u",str(setup)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS="1"))
print(proc.pid)
