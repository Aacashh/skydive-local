"""Watch a named, already provisioned pilot, retrieve the result and benchmark it."""
import os,subprocess,sys,time,zipfile,json,hashlib
from pathlib import Path
from training.compare import compare

def run(name,folder):
    folder.mkdir(parents=True,exist_ok=False)
    def call(action,*args,timeout=180):
        subprocess.run(["wsl","-d","Ubuntu","--",os.environ.get("SKYDIVE_COLAB_CLI",f"/home/{os.environ['USERNAME'].lower()}/.local/bin/colab"),"--auth=oauth2",
                        action,"-s",name,*[str(a).replace(chr(92),"/") for a in args]],check=True,timeout=timeout)
    source=folder/"ground.zip"
    with zipfile.ZipFile(source,"w") as z:
        for f in ["form_policy.py","training/__init__.py","training/train.py","training/dataset.py","training/ground.py"]:
            z.write(f)
    result=folder/"result.zip"
    try:
        call("upload",source,"/content/ground.zip")
        call("exec","--timeout","0","-f","training/cloud_ground.py",timeout=2600)
        for i in range(3):
            try:
                if not i:
                    call("download","/content/ground-finished.zip",result,timeout=240)
                else:
                    call("download","/content/export.json",folder/"export.json")
                    meta=json.loads((folder/"export.json").read_text())
                    with result.open("wb") as out:
                        for n in range(meta["count"]):
                            call("download",f"/content/export-{n}.part",folder/f"{n}.part")
                            out.write((folder/f"{n}.part").read_bytes())
                    if hashlib.sha256(result.read_bytes()).hexdigest()!=meta["sha256"]:
                        raise ValueError("Incomplete download")
                with zipfile.ZipFile(result) as z:
                    for file in ("adapter_config.json","adapter_model.safetensors","run.json","gpu.csv"):
                        (folder/file).write_bytes(z.read(file))
                break
            except Exception:
                if i==2: raise
                time.sleep(5)
    except Exception:
        print("Cloud failure. Holding session briefly for diagnosis.",flush=True)
        time.sleep(240)
        raise
    finally:
        for attempt in range(3):
            try:
                call("stop")
                break
            except Exception:
                if attempt==2: print("CHECK TEARDOWN",name)
                time.sleep(5)
    print("Retrieved",folder,flush=True)
    compare(folder)

if __name__=="__main__":
    run(sys.argv[1],Path("training/output")/sys.argv[2])
