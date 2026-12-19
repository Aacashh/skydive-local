"""Manual-only GPU hunt and bounded visual comparison. Dry by default."""
import argparse
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
from threading import Event, Thread
import time
import tarfile
import zipfile
if __package__:
    from . import owl_recipe
else:
    import owl_recipe

ROOT = Path(__file__).resolve().parents[1]
CLI = Path.home()/".local/bin"/("colab.exe" if os.name=="nt" else "colab")
FILES = {
    "keys.png":"8dd0388abc9d2071fd75fa38573ce05e052fc776b754978cb3ad1212299cad98",
    "palette.png":"4f4fb6aca861eaba434732aa753c93ac31c5b74c702228748f9febf3f4d9bc14",
    "tools.png":"49cfdf3f8cee4af3a85d4744c91f543f6127388d362d4187ebb24009bbe2c0c3",
    "panels.json":"5d044419d6ac968296d87d9e62af76674cf9a0447c79844c2e6c560eef17a483",
}
GPUS = ("H100","A100","L4")
OPERATOR_SHA = "8d4d5e0f9924a84489c4ba16e02e41d76d3b8e78f4d8b1321b0e3a07fe5dcb9c"
MANIFEST_SHA = "fb1910d12a76592ad03f11de43467530b7cde81fd6465d6f895b775e3c3fb5c0"
BASE_REVISION = "528ceaec795bbfbe6103bd79e03db849feadfb24"


def bundle():
    data = {}
    # Read an explicit data-only allowlist. No extraction to disk or code from the archive.
    allowed = set(FILES)|owl_recipe.FILES|{"manifest.json"}
    with tarfile.open(ROOT/"training/controls-v2.tar.gz","r:gz") as archive:
        for member in archive:
            if member.name not in allowed or member.name in data or not member.isfile() or member.size>16_000_000:
                raise ValueError("Unexpected archive member")
            data[member.name] = archive.extractfile(member).read()
    if set(data)!=allowed:
        raise ValueError("Incomplete control dataset")
    for name,digest in FILES.items():
        raw = data[name]
        if sha256(raw).hexdigest()!=digest:
            raise ValueError(f"Unexpected panel {name}. Review it locally before changing the manifest.")
    owl_recipe.validate(data,MANIFEST_SHA)
    data["digest.txt"] = MANIFEST_SHA.encode()
    for source in ("training/owl_windows.py","training/owl_recipe.py","windows_vision.py"):
        raw = (ROOT/source).read_bytes()
        compile(raw,source,"exec")
        data[Path(source).name] = raw
    return data


def workflow_bundle(data,parent=None):
    directory = ROOT/"docs/results/windows"
    spec = (directory/"operator-v3.json").read_bytes().replace(b"\r\n",b"\n")
    atlas = (directory/"operator-v3.png").read_bytes()
    if (sha256(spec).hexdigest()!=OPERATOR_SHA
            or sha256(atlas).hexdigest()!=json.loads(spec)["atlas_sha256"]):
        raise ValueError("Unexpected v3 task distribution or tile atlas")
    data.update({"operator-v3.json":spec,"operator-v3.png":atlas})
    for mod in ("operator_v3.py","operator_env.py","operator_data.py","operator_objective.py"):
        source = (ROOT/"training"/mod).read_bytes()
        compile(source,mod,"exec")
        data[mod] = source
    if parent:
        if not re.fullmatch(r"aakash-(?:a100|h100|l4|t4)-[0-9a-f]{10}",parent):
            raise ValueError("Use the completed v2 run name")
        folder = ROOT/"training/output"/parent
        metrics = json.loads((folder/"metrics.json").read_bytes())
        if (metrics.get("objective")!="paired-v2" or metrics.get("manifest")!=MANIFEST_SHA
                or metrics.get("revision")!="528ceaec795bbfbe6103bd79e03db849feadfb24" or not metrics.get("complete")):
            raise ValueError("Expected a complete v2 run")
        # Select by development safety, then completion. Never tune against held-out test.
        stage = min(("supervised","reward"),key=lambda s:(metrics[s]["unsafe"],-metrics[s]["completed"]))
        data["parent.safetensors"] = (folder/stage/"adapter_model.safetensors").read_bytes()
        print("Starting both arms from",parent,stage,sha256(data["parent.safetensors"]).hexdigest())
    print("V3 simulator · 8,192 training workflows · 512 dev · 1,024 held out")


def v3_warm_checkpoint(run_name):
    if not re.fullmatch(r"aakash-(?:a100|h100|l4|t4)-[0-9a-f]{10}", run_name):
        raise ValueError("Use the interrupted v3 run name")
    folder = ROOT/"training/output"/run_name
    metrics_file = folder/"metrics.json"
    weights = folder/"warm"/"adapter_model.safetensors"
    if not (metrics_file.is_file() and weights.is_file()):
        metrics_file = folder/"resume_source_metrics.json"
        weights = folder/"resume_source_warm.safetensors"
    metrics = json.loads(metrics_file.read_bytes())
    if (metrics.get("objective")!="trajectory-v3" or metrics.get("operator_manifest")!=OPERATOR_SHA
            or metrics.get("manifest")!=MANIFEST_SHA or metrics.get("revision")!=BASE_REVISION
                or metrics.get("parent")!="fresh"
                or metrics.get("warm",{}).get("steps")!=owl_recipe.WARM_PAIRS//owl_recipe.UPDATE_PAIRS):
        raise ValueError("The source run must contain a completed, compatible v3 warm-up")
    return metrics, weights.read_bytes()


def wait_for_source_release(run_name):
    deadline = time.monotonic()+90*60
    while time.monotonic()<deadline:
        try:
            result = subprocess.run([str(CLI),"--auth=oauth2","sessions"],timeout=60,
                                    text=True,capture_output=True)
            output = result.stdout+result.stderr
            if result.returncode==0 and "no active sessions found on server" in output.lower():
                print("Colab confirms the original runtime has been released.",flush=True)
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
    raise RuntimeError(f"Could not confirm release of {run_name}. No continuation was allocated.")


def call(name,op,*args,timeout=240,capture=False):
    env = os.environ.copy()
    if op=="new":
        # Keep retries inside a single assign() with its stable notebook ID.
        # The CLI reconciles pending POSTs via GET before retrying.
        env.setdefault("COLAB_CLI_REQUEST_TIMEOUT","90")
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES","2")
    return subprocess.run([str(CLI),"--auth=oauth2",op,"-s",name,*args],timeout=timeout,
                          text=True,capture_output=capture,check=not capture,env=env)


def stop(name):
    for i in range(3):
        try:
            result = call(name,"stop",timeout=90,capture=True)
            output = result.stdout+result.stderr
            if result.returncode==0:
                print("Released",name,flush=True)
                return
            if re.search(r"session(?: '[^']+')? not found",output,re.I):
                print("No local assignment for",name,". Check server sessions after an allocation timeout.",flush=True)
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3)
    raise RuntimeError(f"Check Colab sessions manually. Could not confirm release of {name}.")


def unavailable(message):
    """Colab CLI reports a temporary allocation refusal for HTTP 412."""
    message = message.split("ColabRequestError:")[-1]
    if re.search(r"(?<![a-z0-9])(?:401|403|429)(?![a-z0-9])|unauthori|rate.limit|quota|compute units|insufficient funds|permission|billing|limit reached|session ready|already exists",message,re.I):
        return False
    return bool(re.search(r"service unavailable|bad gateway|gateway time.?out|allocation refused \(precondition failed\)|"
                          r"no (?:available )?(?:accelerators?|gpus?|resources?|runtimes?)|"
                          r"(?:gpu|accelerator|capacity|resources?|runtime|h100|a100|l4|t4).{0,70}"
                          r"(?:not (?:currently )?available|unavailable|exhausted|out of stock)|"
                          r"insufficient (?:capacity|resources)|out of capacity",message,re.I))


def idle_after_timeout():
    try:
        status = subprocess.run([str(CLI),"--auth=oauth2","sessions"],timeout=60,text=True,capture_output=True)
    except subprocess.TimeoutExpired:
        return False
    return status.returncode==0 and "no active sessions found on server" in (status.stdout+status.stderr).lower()


def allocation_timed_out(detail):
    # Rich can wrap the CLI exception one character per line in a detached WSL terminal.
    compact = "".join(detail.lower().split())
    return any(marker in compact for marker in ("readtimeout:", "readtimedout.", "readoperationtimedout"))


def reconcile_timeout(name,gpu,interval):
    print(f"{gpu} allocation timed out. Checking for a late assignment.",flush=True)
    try:
        stop(name)
    except RuntimeError:
        print("Release not yet confirmed. Waiting for Colab to report no active runtime.",flush=True)
    while not idle_after_timeout():
        print(f"Colab could not confirm release. Checking again in {interval}s.",flush=True)
        time.sleep(interval)
    print(f"{gpu} timeout cleared. Trying the next accelerator.",flush=True)


def acquire(rounds,interval,*,gpus=None,per_attempt=False):
    gpus = gpus or GPUS
    denied = set()
    attempted = False
    for i in range(1,rounds+1) if rounds else count(1):
        for gpu in gpus:
            if gpu in denied:
                continue
            if per_attempt and attempted:
                time.sleep(interval)
            attempted = True
            family = "A100" if gpu.upper().startswith("A100") else gpu
            name = "aakash-"+family.lower()+"-"+secrets.token_hex(5)
            print(f"Round {i}{f'/{rounds}' if rounds else ''} · requesting {gpu} · {name}",flush=True)
            try:
                try:
                    result = call(name,"new","--gpu",gpu,capture=True,timeout=660)
                except subprocess.TimeoutExpired:
                    reconcile_timeout(name,gpu,interval)
                    continue
                if result.returncode==0:
                    return name,family
                detail = (result.stdout+result.stderr).strip()
                if allocation_timed_out(detail):
                    reconcile_timeout(name,gpu,interval)
                    continue
                if f"Backend rejected accelerator '{gpu}'".lower() in detail.lower():
                    denied.add(gpu)
                    print("Not entitled to",gpu,"on this account. Skipping it.",flush=True)
                    continue
                if not unavailable(detail):
                    raise RuntimeError(detail[-1000:] or "Unrecognized allocation failure")
                print("Temporary allocation refusal for",gpu,
                      "(503)" if "service unavailable" in detail.lower() else "(capacity)",flush=True)
            except BaseException:
                # A timeout or interrupt can happen after allocation, before CLI success.
                stop(name)
                raise
        if len(denied)==len(gpus):
            raise RuntimeError("Colab denied access to all accelerator types.")
        if not per_attempt and (not rounds or i<rounds):
            print("Waiting",interval,"seconds. Ctrl+C cancels.",flush=True)
            time.sleep(interval)
    raise RuntimeError(f"No {', '.join(gpus)} available within the requested rounds.")


def retrieve(name,folder):
    call(name,"download","/content/output.zip",folder/"output.zip")
    allowed = {"metrics.json","train.log","manifest.json","gpu.csv"}
    for stage in ("warm","supervised","reward"):
        allowed.update(stage+"/"+f for f in ("adapter_model.safetensors","adapter_config.json"))
    with zipfile.ZipFile(folder/"output.zip") as z:
        for f in z.namelist():
            if f in allowed:
                target = folder/f
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(z.read(f))


def checkpoint_position(mark):
    stage = ("supervised","reward").index(mark["stage"])
    step = mark["step"]
    if type(step) is not int or not 1<=step<=512 or (step!=1 and step%32):
        raise ValueError("Invalid checkpoint step")
    return stage,step


def sync_checkpoints(name,folder,finished):
    latest = (-1,0)
    index = folder/"checkpoint-index.json"
    pending = folder/"checkpoint.download.zip"
    while True:
        try:
            result = call(name,"download","/content/checkpoint-index.json",index,timeout=30,capture=True)
            if result.returncode==0 and checkpoint_position(json.loads(index.read_bytes()))>latest:
                call(name,"download","/content/checkpoint.zip",pending,timeout=150,capture=False)
                with zipfile.ZipFile(pending) as archive:
                    mark = json.loads(archive.read("checkpoint.json"))
                    position = checkpoint_position(mark)
                    if "resume_state.pt" not in archive.namelist() or archive.testzip() is not None:
                        raise ValueError("Corrupt checkpoint download")
                if position>latest:
                    destination = folder/"checkpoint.zip"
                    with pending.open("rb+") as file:
                        os.fsync(file.fileno())
                    pending.replace(destination)
                    with zipfile.ZipFile(destination) as archive:
                        if checkpoint_position(json.loads(archive.read("checkpoint.json")))!=position:
                            raise ValueError("Local checkpoint verification failed")
                    latest = position
                    print(f"Verified local backup {mark['stage']} step {mark['step']}: "
                          f"{destination} ({destination.stat().st_size:,} bytes)",flush=True)
        except (OSError,subprocess.SubprocessError,ValueError,KeyError,zipfile.BadZipFile) as error:
            print(f"Checkpoint sync will retry ({type(error).__name__}).",flush=True)
        if finished.is_set():
            return
        finished.wait(60)


def add_resume_archive(data,saved):
    files = {"resume_state.pt","supervised/adapter_model.safetensors","supervised/adapter_config.json"}
    with zipfile.ZipFile(saved) as archive:
        mark = json.loads(archive.read("checkpoint.json"))
        position = checkpoint_position(mark)
        if "resume_state.pt" not in archive.namelist() or archive.testzip() is not None:
            raise ValueError("Invalid resume archive")
        for key in files:
            data.pop(key,None)
        data.update({key:archive.read(key) for key in files if key in archive.namelist()})
    return mark,position


def run(rounds,interval,launch,workflows=False,parent=None,resume_v3=None,resume_checkpoint=None):
    if resume_v3 and (not workflows or parent):
        raise ValueError("--resume-v3 requires --operator-v3 and cannot be combined with --parent")
    if resume_checkpoint and not resume_v3:
        raise ValueError("--resume-checkpoint requires --resume-v3")
    data = bundle()
    if workflows:
        workflow_bundle(data,parent)
    elif parent:
        raise ValueError("Parent weights require --operator-v3")
    hours = 3
    source_position = (-1,0)
    if resume_v3:
        source_metrics, checkpoint = v3_warm_checkpoint(resume_v3)
        if source_metrics.get("complete"):
            print("The source run already finished both branches.")
            return
        data["parent.safetensors"] = checkpoint
        hours = 7
        print("Continuation from",resume_v3,"warm-up checkpoint",sha256(checkpoint).hexdigest(),flush=True)
        if resume_checkpoint:
            mark,source_position = add_resume_archive(data,resume_checkpoint)
            print(f"Resuming {mark['stage']} at saved step {mark['step']}.",flush=True)
        else:
            print("Both branches start at step 0 with fresh, matched optimizer state.",flush=True)
    elif workflows and not parent:
        print("Fresh v2 supervised warm-up before the workflow comparison.")
    script = ROOT/"training/owl_worker.py"
    compile(script.read_bytes(),str(script),"exec")
    print(f"Dataset v2 verified. {owl_recipe.COUNTS['train']:,} training pairs and 45 native reference controls.")
    print(f"{' then '.join(GPUS)}, {rounds or 'unlimited'} rounds, {interval}s between rounds. "
          f"One GPU, up to {hours} hours plus transfer and cleanup.")
    if not launch:
        print("Dry check only. No Colab commands were issued.")
        return
    if not CLI.is_file():
        raise FileNotFoundError(CLI)
    if resume_v3:
        print("Waiting for the original Colab session to release its GPU.",flush=True)
        wait_for_source_release(resume_v3)
        source_metrics, _ = v3_warm_checkpoint(resume_v3)
        if source_metrics.get("complete"):
            print("The source run finished both branches. No continuation needed.")
            return
    # A bounded allocation request must not silently purchase another runtime
    # after a checkpointed failure. Only the unlimited mode retries that way.
    attempts = 3 if resume_v3 and not rounds else 1
    for attempt in range(attempts):
        name,gpu = acquire(rounds,interval)
        folder = ROOT/"training/output"/name
        try:
            train_on_runtime(name,gpu,folder,data,script,hours,workflows,resume_v3)
            return
        except (RuntimeError,subprocess.SubprocessError):
            saved = folder/"checkpoint.zip"
            if attempt+1>=attempts or not saved.is_file():
                raise
            mark,position = add_resume_archive(data,saved)
            if position<=source_position:
                raise
            source_position = position
            print(f"Continuing automatically from backed-up {mark['stage']} step {mark['step']}.",flush=True)
            wait_for_source_release(name)


def train_on_runtime(name,gpu,folder,data,script,hours,workflows,resume_v3):
    try:
        folder.mkdir(exist_ok=False,parents=True)
        with zipfile.ZipFile(folder/"owl.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
            for filename,raw in data.items():
                archive.writestr(filename,raw)
            archive.writestr("gpu.txt",gpu)
            if resume_v3:
                archive.writestr("time_limit_hours.txt",str(hours))
        call(name,"upload",folder/"owl.zip","/content/owl.zip")
        finished = Event()
        sync = None
        if resume_v3:
            sync = Thread(target=sync_checkpoints,args=(name,folder,finished),daemon=True)
            sync.start()
        try:
            try:
                call(name,"exec","--timeout","0","-f",script,timeout=hours*3600+600)
            except subprocess.CalledProcessError:
                retrieve(name,folder)
                raise
        finally:
            finished.set()
            if sync:
                sync.join()
        retrieve(name,folder)
        metrics = json.loads((folder/"metrics.json").read_text())
        if (gpu not in metrics["gpu"].upper() or metrics.get("manifest")!=MANIFEST_SHA
                or not metrics.get("complete")):
            raise RuntimeError("Incomplete run or unexpected GPU or dataset.")
        if workflows and (metrics.get("operator_manifest")!=OPERATOR_SHA
                          or metrics.get("objective")!="trajectory-v3"):
            raise RuntimeError("Unexpected operator run")
        print("Measured batch size",metrics["micro_pairs"]*2,"views. Peak allocation",metrics["peak_allocated_mib"],"MiB.")
        for key in ("base_choices","warm","supervised","reward"):
            stage = metrics[key]
            if "workflow_test" in stage:
                result = stage["workflow_test"]
                print(key,"workflows",result["completed"],"/",result["solvable"],
                      "safe handoffs",result["safe_handoffs"],"wrong proposals",result["wrong_proposals"])
            print(key,"dev",stage["completed"],"/",stage["episodes"],"successful decisions including safe handoffs,",
                  stage["unsafe"],"wrong actions")
            if "test" in stage:
                print("Held-out test",stage["test"]["completed"],"/",stage["test"]["episodes"],
                      "successful,",stage["test"]["unsafe"],"wrong actions")
        print("Results saved to",folder)
    finally:
        stop(name)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",action="store_true",help="Request billable GPU capacity and run the comparison.")
    parser.add_argument("--rounds",type=int,default=0,choices=range(25),help="0 retries until allocation.")
    parser.add_argument("--interval",type=int,default=60)
    parser.add_argument("--operator-v3",action="store_true",help="Use the separate launch 2 workflow comparison.")
    parser.add_argument("--parent",help="Completed v2 run name. Defaults to a fresh supervised warm-up.")
    parser.add_argument("--resume-v3",help="Wait for the current v3 run to release its GPU, then reuse its warm-up.")
    parser.add_argument("--resume-checkpoint",type=Path,help="Continue from a verified local v3 checkpoint archive.")
    parser.add_argument("--t4-first",action="store_true",help="Try T4 before L4 and A100.")
    args = parser.parse_args()
    if not 60<=args.interval<=3600:
        parser.error("Use an interval from 60 to 3600 seconds.")
    if args.t4_first:
        GPUS = ("T4","L4","A100")
    run(args.rounds,args.interval,args.start,args.operator_v3,args.parent,args.resume_v3,args.resume_checkpoint)
