"""Fetch only public data files. No model, runtime allocation or training."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, sha512
import base64
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent/"generated"
REV = "5d6845b0116029d46ec762e734701c5b8ce207c3"
ROOT = "https://huggingface.co/"
FLUENT = "https://registry.npmjs.org/@fluentui/svg-icons/-/svg-icons-1.1.348.tgz"
INTEGRITY = "NbIPFqGAf8FhYumpsuuUw5/vEaFmZZ9mY9WcWw5/c/uOlzpHYObDhoHVibHBZ2ciF2fGOpnU5Sgp2soRLL5kTQ=="
APPS = {"train":["GIMP","Audacity","LibreOffice Calc","LibreOffice Writer","Inkscape",
                 "7-Zip","Blender","Geany","Gnumeric","KDevelop"],
        "dev":["Krita","Arduino IDE"],"test":["FreeCAD","Gedit","Darktable"]}


def fetch(url,limit=4_000_000):
    for attempt in range(3):
        try:
            with urlopen(url,timeout=24) as r:
                raw = r.read(limit+1)
            if len(raw)>limit:
                raise ValueError("Asset too large")
            return raw
        except OSError as exc:
            if getattr(exc,"code",None) in (401,403,404,429) or attempt==2:
                raise
            time.sleep(2**attempt)


def check_fluent():
    file = DATA/"fluent-1.1.348.tgz"
    raw = file.read_bytes()
    if base64.b64encode(sha512(raw).digest()).decode()!=INTEGRITY:
        raise ValueError("Fluent integrity mismatch")
    return file


def download(item):
    app,entry = item
    name = Path(entry["path"]).stem
    if not re.fullmatch("[0-9a-f]{64}",name):
        raise ValueError("Unexpected filename")
    path = DATA/"groundcua"/app
    path.mkdir(parents=True,exist_ok=True)
    for part,ext in (("data",".json"),("images",".png")):
        dest = path/(name+ext)
        url = f"{ROOT}datasets/ServiceNow/GroundCUA/resolve/{REV}/{part}/{quote(app)}/{name}{ext}"
        raw = dest.read_bytes() if dest.exists() else fetch(url)
        if part=="images":
            if len(raw)!=entry["size"] or ("lfs" in entry and sha256(raw).hexdigest()!=entry["lfs"]["oid"]):
                raise ValueError("Screenshot integrity mismatch")
        elif not isinstance(json.loads(raw),list):
            raise ValueError("Expected a list")
        if not dest.exists():
            dest.write_bytes(raw)
    return app


def main():
    DATA.mkdir(exist_ok=True)
    if not (DATA/"fluent-1.1.348.tgz").exists():
        (DATA/"fluent-1.1.348.tgz").write_bytes(fetch(FLUENT,12_000_000))
    check_fluent()
    if not (DATA/"fluent-license.txt").exists():
        (DATA/"fluent-license.txt").write_bytes(fetch("https://raw.githubusercontent.com/microsoft/fluentui-system-icons/main/LICENSE"))
    def entries(app):
        url = f"{ROOT}api/datasets/ServiceNow/GroundCUA/tree/{REV}/images/{quote(app)}?limit=150"
        rows = [r for r in json.loads(fetch(url)) if r["path"].endswith(".png") and r["size"]<=2_000_000]
        return [(app,r) for r in sorted(rows,key=lambda r:sha256(r["path"].encode()).digest())[:16]]
    with ThreadPoolExecutor(6) as pool:
        batches = list(pool.map(entries,sum(APPS.values(),[])))
        jobs = [pool.submit(download,row) for batch in batches for row in batch]
        for i,job in enumerate(jobs):
            if i%16==0:
                print(i,len(jobs),flush=True)
            job.result()
    print("Verified",len(jobs),"screenshot and annotation pairs.")


if __name__=="__main__":
    main()
