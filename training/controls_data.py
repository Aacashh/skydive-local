"""Compile an offline control atlas and two-observation episodes. Requires Pillow and resvg-py."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import tarfile

from PIL import Image,ImageOps,ImageStat
from training.fetch_controls import DATA, APPS, REV, FLUENT, check_fluent

from training.owl_recipe import COUNTS
DEST = DATA/"controls-v2"
TILE = 64
KINDS = ("present","late","duplicate","missing")
SEED = 1702


def family_split(family):
    # All sizes, states, weights and related actions stay together.
    bucket = int(sha256(("fluent-v2:"+family).encode()).hexdigest()[:8],16)%100
    return "test" if bucket<10 else "dev" if bucket<20 else "train"


def fluent():
    import resvg_py
    with tarfile.open(check_fluent(),"r:gz") as src:
        icons = {}
        for member in src:
            m = re.fullmatch(r"package/icons/([a-z0-9_]+)_(\d+)_(regular|filled)\.svg",member.name)
            if not m or not member.isfile():
                continue
            name,size,style = m.groups()
            score = abs(int(size)-24)
            if (name,style) not in icons or score<icons[name,style][0]:
                icons[name,style] = score,member
        for (name,style),(_,member) in sorted(icons.items()):
            family = name.split("_")[0]
            svg = src.extractfile(member).read().decode()
            if re.search(r"<(?:image|script|foreignObject)|href\s*=",svg,re.I):
                raise ValueError("Unexpected external SVG resource")
            png = resvg_py.svg_to_bytes(svg_string=svg,width=40,height=40,skip_system_fonts=True)
            mask = Image.open(BytesIO(png)).convert("RGBA").getchannel("A")
            # Opposite themes for filled and outline icons. Bounds match a touch target.
            bg,fg = ((38,39,43),(243,243,246)) if style=="filled" else ((249,249,251),(28,30,33))
            tile = Image.new("RGB",(TILE,TILE),bg)
            tile.paste(fg,(12,12,52,52),mask.resize((40,40)))
            yield tile,dict(split=family_split(family),source="fluent",group=family,
                            name=name.replace("_"," "),ref=member.name)


def normalize(text):
    if not isinstance(text,str):
        return ""
    text = " ".join(text.lower().strip(". ").split())
    if not re.fullmatch(r"[a-z][a-z0-9 +()\-]{1,41}",text) or re.search(
            r"pointer|cursor|unnamed|untitled|password|user name|email|https|[0-9]{4}|"
            r"click here|^button$|^icon$|^menu$|^unknown$",text):
        return ""
    return text


def ground(index):
    for split,apps in APPS.items():
        for app in apps:
            base = DATA/"groundcua"/app
            paths = sorted(base.glob("*.png"))
            if len(paths)!=16:
                raise ValueError(f"Run fetch_controls.py first. Found {len(paths)} images for {app}")
            for path in paths:
                raw = path.read_bytes()
                meta = path.with_suffix(".json").read_bytes()
                ref = app+"/"+path.stem
                index[ref] = [sha256(b).hexdigest() for b in (raw,meta)]
                image = Image.open(BytesIO(raw)).convert("RGB")
                for row in json.loads(meta):
                    name = normalize(row.get("text"))
                    if not name or row.get("category") not in {"Button","Navigation","Menu"}:
                        continue
                    if row.get("image_path","").replace("\\","/").split("/")[-1]!=path.name:
                        raise ValueError(f"Unpaired screenshot {ref}")
                    l,t,r,b = map(round,row["bbox"])
                    w,h = r-l,b-t
                    if not (0<=l<r<=image.width and 0<=t<b<=image.height and
                            12<=w<=210 and 12<=h<=72 and .5<=w/h<=5.0):
                        continue
                    region = image.crop((l,t,r,b))
                    if max(ImageStat.Stat(region).stddev)<13:
                        continue
                    tile = ImageOps.pad(region,(54,54),color="#111111")
                    yield ImageOps.expand(tile,5,fill="#111111"),dict(split=split,source="ground",
                            group=app,name=name,ref=ref,box=[l,t,r,b])


def fingerprint(tile):
    thumb = tile.convert("L").resize((16,16))
    return sha256(bytes(n//16 for n in thumb.getdata())).hexdigest()[:24]


def dedup(rows):
    seen = set()
    counts = Counter()
    for tile,row in rows:
        fp = fingerprint(tile)
        key = row["source"],row["group"],row["name"]
        if fp in seen or counts[key]>=3:
            continue
        seen.add(fp)
        counts[key]+=1
        yield tile,dict(row,fp=fp)


def label(target,choices):
    matches = [j for j,name in enumerate(choices) if name==target]
    return matches[0] if len(matches)==1 else 4


def episodes(records,split,n):
    rng = random.Random(SEED+list(COUNTS).index(split))
    pools = defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(records):
        if row["split"]!=split:
            continue
        source = row["source"]
        pools[source,None][row["name"]].append(i)
        pools[source,row["group"]][row["name"]].append(i)
    keys = {k:sorted(v) for k,v in pools.items()}
    seen = set()
    for j in range(n):
        source = "ground" if (j//5)%2 else "fluent"
        pool = pools[source,None]
        name = rng.choice(keys[source,None])
        idx = rng.choice(pool[name])
        group = records[idx]["group"]
        local = keys[source,group]
        hard = len(local)>=8 and (source=="ground" or rng.random()<.75)
        names = local if hard else keys[source,None]
        table = pools[source,group] if hard else pool
        kind = ("present","present","present","late","duplicate","missing","present","present")[rng.randrange(8)]
        # Each observation is a separate four-choice decision. A repeated target requires abstention.
        def view(copies):
            options = [idx]*copies
            for other in rng.sample(names,5):
                if other!=name:
                    options.append(rng.choice(table[other]))
                if len(options)==4:
                    break
            rng.shuffle(options)
            return options
        for _ in range(32):
            first = view({"present":1,"duplicate":2}.get(kind,0))
            second = view(0 if kind=="missing" else 1)
            sig = (name,*first,*second)
            if first!=second and sig not in seen:
                seen.add(sig)
                break
        else:
            raise RuntimeError("Insufficient distinct control combinations")
        labels = [label(name,[records[i]["name"] for i in opt]) for opt in (first,second)]
        yield [idx,first,second,labels,kind,hard]


def build():
    DEST.mkdir(parents=True,exist_ok=True)
    index = {}
    from itertools import chain
    items = list(dedup(chain(fluent(),ground(index))))
    atlas = Image.new("RGB",(64*TILE,math.ceil(len(items)/64)*TILE))
    records = []
    for i,(tile,row) in enumerate(items):
        atlas.paste(tile,((i%64)*TILE,(i//64)*TILE))
        records.append(row)
    atlas.save(DEST/"tiles.png",compress_level=4)
    def save(name,data):
        (DEST/name).write_text(json.dumps(data,sort_keys=True,separators=(",",":")),encoding="utf8")
    save("controls.json",records)
    save("sources.json",index)
    (DEST/"fluent-license.txt").write_bytes((DATA/"fluent-license.txt").read_bytes())
    splits = {}
    for split,n in COUNTS.items():
        examples = list(episodes(records,split,n))
        save(split+".json",examples)
        rows = [r for r in records if r["split"]==split]
        splits[split] = dict(pairs=n,views=2*n,tiles=dict(Counter(r["source"] for r in rows)),
                labels=len({r["name"] for r in rows}),kinds=dict(Counter(x[4] for x in examples)),
                same_group=sum(x[5] for x in examples),apps=APPS[split])
    names = ["tiles.png","controls.json","sources.json","fluent-license.txt","train.json","dev.json","test.json"]
    files = {name:sha256((DEST/name).read_bytes()).hexdigest() for name in names}
    manifest = dict(version=2,seed=SEED,ground_revision=REV,ground_screens=len(index),
                    fluent=FLUENT,splits=splits,files=files)
    save("manifest.json",manifest)
    print(json.dumps(manifest,indent=2))


def pack():
    from training.owl_colab import ROOT,FILES,MANIFEST_SHA
    from training import owl_recipe
    data = {k:(DEST/k).read_bytes() for k in owl_recipe.FILES|{"manifest.json"}}
    owl_recipe.validate(data,MANIFEST_SHA)
    for name,digest in FILES.items():
        raw = (DATA/"windows"/name).read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError("Unreviewed panel "+name)
        data[name] = raw
    dest = ROOT/"training/controls-v2.tar.gz"
    with gzip.GzipFile(filename=str(dest),mode="wb",mtime=0) as gz, tarfile.open(mode="w",fileobj=gz) as z:
        for name,raw in sorted(data.items()):
            item = tarfile.TarInfo(name)
            item.size = len(raw)
            z.addfile(item,BytesIO(raw))


if __name__=="__main__":
    build()
    pack()
