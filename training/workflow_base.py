"""Fetch and verify the original workflow base without transmitting credentials."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import requests
import time
from training.workflow_train import BASE, REV

ROOT = Path("training/output/workflow-base")


def fetch(item):
    name = item["rfilename"]
    path = ROOT/name
    url = f"https://huggingface.co/{BASE}/resolve/{REV}/{name}"
    if not path.exists():
        partial = path.with_suffix(".part"+path.suffix)
        size = item["size"]
        offset = partial.stat().st_size if partial.exists() else 0
        failures = 0
        while offset < size:
            try:
                with requests.get(url,headers={"Range":f"bytes={offset}-"},stream=True,timeout=45) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if not response.headers["Content-Range"].startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected range")
                    elif offset:
                        raise ValueError("Server ignored resume range")
                    with partial.open("ab") as f:
                        for block in response.iter_content(1024*1024):
                            f.write(block)
                            offset += len(block)
                            failures = 0
                            if offset//(128<<20) != (offset-len(block))//(128<<20):
                                print(name,offset,size,flush=True)
            except requests.RequestException as exc:
                failures += 1
                print(name,offset,type(exc).__name__,flush=True)
                if failures >= 6:
                    raise RuntimeError("Download stalled") from None
                time.sleep(2)
        if offset != size:
            raise ValueError("Unexpected file size")
        if "lfs" in item:
            with partial.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=item["lfs"]["sha256"]:
                    raise ValueError("Corrupt partial download")
        partial.replace(path)
    with path.open("rb") as f:
        if "lfs" in item:
            ok = hashlib.file_digest(f,"sha256").hexdigest()==item["lfs"]["sha256"]
        else:
            ok = hashlib.sha1(f"blob {item['size']}\0".encode()+f.read()).hexdigest()==item["blobId"]
    if not ok:
        raise ValueError(name)
    print("Verified",name,flush=True)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    meta=requests.get(f"https://huggingface.co/api/models/{BASE}/revision/{REV}?blobs=true",timeout=60).json()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch,[i for i in meta["siblings"] if i["rfilename"].endswith((".json",".jinja",".safetensors",".txt"))]))
