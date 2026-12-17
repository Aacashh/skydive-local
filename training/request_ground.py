"""One bounded allocation attempt. Never rent two sessions for this pilot."""
import os
import subprocess
import sys
from pathlib import Path
import time

from training.finish_ground import run


def main():
    name="sky-ground17"
    target=Path("training/output/ground17")
    if target.exists():
        raise FileExistsError(target)
    cli=["wsl","-d","Ubuntu","--","env","COLAB_CLI_REQUEST_TIMEOUT=600",
         "COLAB_CLI_ASSIGN_RETRIES=0",os.environ.get("SKYDIVE_COLAB_CLI",f"/home/{os.environ['USERNAME'].lower()}/.local/bin/colab"),"--auth=oauth2"]
    def check():
        info=subprocess.run(cli+["sessions"],capture_output=True,text=True,check=True,timeout=60)
        return info.stdout+info.stderr
    if "No active sessions" not in check():
        raise RuntimeError("An assignment already exists, skipping allocation")
    print(time.ctime(),"Requesting A100, one attempt, 600s read timeout.",flush=True)
    try:
        subprocess.run(cli+["new","-s",name,"--gpu","A100"],check=True,timeout=680)
        print(time.ctime(),"Allocated. Preparing model.",flush=True)
        subprocess.run(cli+["exec","-s",name,"-f","training/cloud_setup.py"],check=True,timeout=180)
    except BaseException:
        status=check()
        if name in status:
            subprocess.run(cli+["stop","-s",name],check=True,timeout=90)
        elif "No active sessions" in status:
            print(time.ctime(),"No active sessions. Allocation failed.",flush=True)
        else:
            print("Allocation uncertain. Check Colab sessions.",flush=True)
        raise
    run(name,target)


if __name__=="__main__":
    main()
