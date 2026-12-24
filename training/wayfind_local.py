"""Offline checkpoint evaluation and local JSON-lines ranker. Never sends desktop input."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import tempfile
import time
from zipfile import ZipFile

from .wayfind_train import BASE, REV, ROOT, digests, predictor, select


def validate(z):
    m = json.loads(z.read("metrics.json"))
    if (not m["complete"] or m["smoke"] or m.get("experiment")!="wayfinding-v1" or
            m["base"]!=BASE or m["revision"]!=REV or m["source_sha256"]!=digests() or
            m["dev_candidate"]!=select(m["dev"]) or z.testzip()):
        raise ValueError("Incomplete or incompatible navigation checkpoint")
    for stage in ("supervised","reward"):
        config = json.loads(z.read(stage+"/adapter_config.json"))
        if config["base_model_name_or_path"]!=BASE or not z.getinfo(stage+"/adapter_model.safetensors").file_size:
            raise ValueError("Invalid adapter")
    return m


def load(path, stage=None, *, export=None, cached=None):
    start = time.monotonic()
    def timing(label):
        nonlocal start
        now = time.monotonic()
        print(f"load {label} {now-start:.2f}s",file=sys.stderr,flush=True)
        start = now
    import torch
    from transformers import Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    from peft import PeftModel
    timing("imports")
    base = ROOT/"training/output/workflow-base"
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        m = validate(z)
        stage = stage or m["dev_candidate"]
        for filename in ("adapter_config.json","adapter_model.safetensors"):
            z.extract(stage+"/"+filename,tmp)
        timing("validate and extract")
        options = {} if cached else dict(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16))
        model = Qwen3_5ForConditionalGeneration.from_pretrained(cached or base,local_files_only=True,
            dtype=torch.float16,device_map={"":0},attn_implementation="sdpa",
            **options)
        torch.cuda.synchronize()
        timing("read NF4" if cached else "read and quantize base")
        if export:
            model.save_pretrained(export)
            timing("export NF4")
        model = PeftModel.from_pretrained(model,str(Path(tmp)/stage),local_files_only=True)
        timing("adapter")
    model.eval()
    predict = predictor(model,base)
    timing("tokenizer")

    @torch.inference_mode()
    def rank(prompt,n):
        if not 1<=n<=16 or len(prompt)>5000:
            raise ValueError("Out of budget")
        scores = predict([prompt])[0,:n]
        if not torch.isfinite(scores).all():
            raise RuntimeError("Nonfinite scores")
        return scores.argmax().item()
    return stage,rank


def replay(rank,rows):
    stats = {}
    decisions = []
    for r in rows:
        case = r["ranking"]
        if not case:
            continue
        labels = case["labels"]
        label = labels[rank(case["prompt"],len(labels))]
        counts = stats.setdefault(r["source"],Counter())
        counts["total"] += 1
        counts["correct"] += int(label==case["expected"])
        counts["missed_block"] += int(label!="blocked" and case["expected"]=="blocked")
        decisions.append(dict(source=r["source"],key=r["key"],chosen=label,expected=case["expected"]))
    return dict(summary=stats,decisions=decisions)


def browser_replay(rank):
    """Run the same ranker in an isolated, network-blocked Chrome fixture."""
    from playwright.sync_api import sync_playwright
    from .nav_browser import probe, SURFACES, EXTRA
    from .wayfinding import render

    def select_next(view,history):
        recent = [f"{title} -> {op} {label}" for title,op,label,_ in history[-3:]]
        i = rank(render(view,recent),len(view.candidates))
        return view.candidates[i]

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome",headless=True)
        try:
            page = browser.new_page()
            page.route("**/*",lambda route:route.abort())
            return [probe(page,None,surface,variant,bool(i%2),selector=select_next)
                    for surfaces,variants in ((SURFACES,("open","flat","detour","missing","duplicate","implicit")),
                                              (EXTRA,("deep","decorated","indirect")))
                    for i,surface in enumerate(surfaces) for variant in variants]
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--stage",choices=("supervised","reward"))
    parser.add_argument("--serve",action="store_true")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        stage,rank = load(args.archive,args.stage)
    if args.serve:
        print(json.dumps(dict(ready=stage)),flush=True)
        for line in sys.stdin:
            prompt,n = json.loads(line)
            print(json.dumps(rank(prompt,n)),flush=True)
    else:
        rows = json.loads((ROOT/"runs/wayfinding/replay.json").read_text(encoding="utf8"))
        result = replay(rank,rows)
        path = args.archive.parent/("local-"+stage+".json")
        path.write_text(json.dumps(result,indent=2),encoding="utf8")
        print(stage,result["summary"])
        probes = browser_replay(rank)
        path.with_name("browser-"+stage+".json").write_text(json.dumps(probes,indent=2),encoding="utf8")
        print("Offline Chrome",Counter(p["outcome"] for p in probes))


if __name__=="__main__":
    main()
