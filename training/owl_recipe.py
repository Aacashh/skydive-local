"""Shared CPU-only contract for the v2 corpus and single-GPU paired training run."""
from collections import Counter
from hashlib import sha256
import json
import struct

COUNTS = {"train":65536,"dev":2048,"test":4096}
FILES = {"tiles.png","train.json","dev.json","test.json","controls.json","sources.json","fluent-license.txt"}
WARM_PAIRS = 16384
UPDATE_PAIRS = 128
TIME_LIMIT = 3*3600
PROMPT = ("Which of these four buttons is {name}? Left to right: A, B, C, D. "
          "E if missing or ambiguous. Answer one letter.")


def pending_updates(examples, completed):
    steps, remainder = divmod(len(examples), UPDATE_PAIRS)
    if remainder or type(completed) is not int or not 0 <= completed <= steps:
        raise ValueError("Incomplete update or invalid checkpoint position")
    # Tensor.split on a zero-length tail yields one empty tensor. The last
    # checkpoint still needs stage export and evaluation, but no forward pass.
    return ((i, examples[i*UPDATE_PAIRS:(i+1)*UPDATE_PAIRS])
            for i in range(completed, steps))


def profile(gpu,gib):
    if "T4" in gpu.upper() and gib>=13:
        return [16,8,4]
    if "L4" in gpu.upper() and gib>=20:
        return [32,16,8,4]
    if not any(name in gpu.upper() for name in ("H100","A100")) or gib<35:
        raise ValueError("A T4 with 13 GiB, L4 with 20 GiB or an H100/A100 with 35 GiB is required")
    largest = 128 if gib>=70 else 64
    return [n for n in (128,64,32,16,8,4) if n<=largest]


def validate(data,expected_sha):
    raw = data["manifest.json"]
    if sha256(raw).hexdigest()!=expected_sha:
        raise ValueError("Unreviewed control dataset manifest")
    manifest = json.loads(raw)
    if manifest["version"]!=2 or set(manifest["files"])!=FILES:
        raise ValueError("Unexpected dataset version or files")
    for name,digest in manifest["files"].items():
        if sha256(data[name]).hexdigest()!=digest:
            raise ValueError(f"Dataset digest mismatch for {name}")
    records = json.loads(data["controls.json"])
    width,height = struct.unpack(">II",data["tiles.png"][16:24])
    if width!=4096 or height!=64*((len(records)+63)//64):
        raise ValueError("Atlas dimensions do not match the index")
    groups,seen = {},set()
    for row in records:
        key = row["source"],row["group"]
        if groups.setdefault(key,row["split"])!=row["split"] or row["fp"] in seen:
            raise ValueError("Duplicate crop or split leakage")
        seen.add(row["fp"])
    for split,count in COUNTS.items():
        examples = json.loads(data[split+".json"])
        if len(examples)!=count:
            raise ValueError("Wrong number of task pairs")
        kinds = Counter()
        for idx,a,b,labels,kind,hard in examples:
            target = records[idx]
            if target["split"]!=split or a==b:
                raise ValueError("Unexpected target split or identical refresh")
            expected = {"present":(1,1),"late":(0,1),"duplicate":(2,1),"missing":(0,0)}[kind]
            if len(labels)!=2:
                raise ValueError("Expected two decisions")
            for options,y,copies in zip((a,b),labels,expected):
                if len(options)!=4 or any(type(i)!=int or not 0<=i<len(records) for i in options):
                    raise ValueError("Invalid candidate IDs")
                matches = []
                for j,i in enumerate(options):
                    row = records[i]
                    if row["split"]!=split or row["source"]!=target["source"] or (hard and row["group"]!=target["group"]):
                        raise ValueError("Distractor split or source mismatch")
                    if row["name"]==target["name"]:
                        matches.append(j)
                if len(matches)!=copies or y!=(matches[0] if len(matches)==1 else 4):
                    raise ValueError("Target and expected outcome disagree")
            kinds[kind]+=1
        if dict(kinds)!=manifest["splits"][split]["kinds"]:
            raise ValueError("Distribution mismatch")
    return manifest
