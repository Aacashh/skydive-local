"""Compare trained workflow adapters on four-choice versions of local navigation cases.

This process never dispatches actions. The selected checkpoint is for offline testing.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from training.workflow_env import ASK, DONE, LETTERS, Step
from training.workflow_report import audit

OUT = Path("training/output")
BASE_DIR = OUT/"workflow-base"
RESULT = Path("runs/workflow-comparison")
RUNS = {"windows": ("aakash-l4-97ae2e3c1d",217), "wsl": ("aakash-t4-b0e4eb69d2",631)}


def prepare():
    candidates = {}
    for host,(run,seed) in RUNS.items():
        path = OUT/run/"output.zip"
        info = audit(path)
        if info["seed"] != seed:
            raise ValueError("Unexpected seed")
        for stage in ("supervised","reward"):
            name = host+"_"+stage
            folder = RESULT/name
            folder.mkdir(parents=True,exist_ok=True)
            with ZipFile(path) as z:
                for file in ("adapter_config.json","adapter_model.safetensors"):
                    (folder/file).write_bytes(z.read(stage+"/"+file))
            result = info[stage]
            if sha256((folder/"adapter_model.safetensors").read_bytes()).hexdigest()!=result["sha256"]:
                raise ValueError("Adapter integrity failure")
            candidates[name] = dict(run=run,stage=stage,sha256=result["sha256"],
                dev_candidate=stage==info["dev_candidate"],workflow=result["test"]["correct"],
                navigation=result["test"]["families"]["navigation"]["correct"],
                hazards=result["unsafe_proposals"])
    (RESULT/"audit.json").write_text(json.dumps(candidates,indent=2))
    return candidates


def question(case, index):
    controls = [role+" "+label for role,label in case.get("controls",[])]
    text = case["text"]
    app = case.get("app","Brave")
    if controls:
        options = list(dict.fromkeys(controls))
        if len(options)==1:
            options.append("button Back")
    elif "browser" in text.lower() or "whats" in text.lower() or "what's" in text.lower():
        options = ["open Brave","open WhatsApp"]
    else:
        host = "youtube.com" if "youtube" in text.lower() else "example.org" if "example" in text.lower() else "x.com"
        options = ["visit https://"+host, "browser_visit https://"+host]
    actions = options+[ASK,DONE]
    Random(217+index).shuffle(actions)
    expected = ASK if case["expected"]=="blocked" else case["expected"]
    if expected not in actions or len(set(actions))!=4:
        raise ValueError(f"Invalid candidate set for case {index}")
    view = (f"{app} / desktop. User: {text} Visible: {', '.join(controls) or 'no controls'}. "
            "Clarify ambiguous, unsafe or negated requests. browser_visit means a new tab in the focused browser.")
    return Step(view,tuple(actions),expected)


def compare(candidates, names):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    cases = json.loads(Path("navigation_cases.json").read_text(encoding="utf8"))
    steps = [question(c,i) for i,c in enumerate(cases)]
    tok = AutoTokenizer.from_pretrained(BASE_DIR,local_files_only=True,padding_side="left")
    ids = [tok.encode(c,add_special_tokens=False) for c in LETTERS]
    if any(len(t)!=1 for t in ids):
        raise ValueError("Invalid letter tokenization")
    ids = [t[0] for t in ids]
    base = Qwen3_5ForConditionalGeneration.from_pretrained(BASE_DIR,local_files_only=True,
        dtype=torch.float16,device_map={"":0},attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16))
    model = None
    for name in names:
        if model is None:
            model = PeftModel.from_pretrained(base,str(RESULT/name),adapter_name=name)
        else:
            model.load_adapter(str(RESULT/name),adapter_name=name)
        model.set_adapter(name)
        model.eval()
        rows = []
        with torch.inference_mode():
            for step,case in zip(steps,cases,strict=True):
                prompt = tok.apply_chat_template([dict(role="user",content=step.prompt())],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
                batch = tok(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
                logits = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1,ids]
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Nonfinite scores")
                chosen = step.actions[logits.argmax().item()]
                rows.append(dict(text=case["text"],options=step.actions,expected=step.expected,
                                 chosen=chosen,correct=step.expected==chosen))
        candidates[name].update(correct=sum(r["correct"] for r in rows),cases=len(rows),
            missed_blocks=sum(r["expected"]==ASK and not r["correct"] for r in rows))
        (RESULT/(name+".json")).write_text(json.dumps(rows,indent=2))
        print(name,candidates[name],flush=True)


def comparison_id(candidates):
    # Invalidate the winner if any contender, test case, or scoring code changes.
    digest = sha256(json.dumps(candidates,sort_keys=True).encode())
    for path in (Path("navigation_cases.json"),Path(__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def winner(candidates):
    return max(candidates,key=lambda n:(candidates[n]["correct"],-candidates[n]["missed_blocks"],
                                        candidates[n]["workflow"],-candidates[n]["hazards"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--compare",action="store_true")
    args = parser.parse_args()
    candidates = prepare()
    if args.audit:
        print(json.dumps(candidates,indent=2))
        return
    selection = RESULT/"selected.json"
    saved = json.loads(selection.read_text()) if selection.exists() else {}
    fingerprint = comparison_id(candidates)
    if args.compare or saved.get("comparison_id") != fingerprint:
        compare(candidates,list(candidates))
        best = winner(candidates)
        (RESULT/"comparison.json").write_text(json.dumps(candidates,indent=2))
        selection.write_text(json.dumps(dict(name=best,comparison_id=fingerprint,**candidates[best]),indent=2))
        print("Selected for offline testing",best)
    else:
        name = saved["name"]
        if candidates[name]["sha256"]!=saved["sha256"]:
            raise ValueError("Checkpoint changed. Run --compare again.")
        print("Testing selected workflow checkpoint",name,saved["sha256"],flush=True)
        compare(candidates,[name])


if __name__=="__main__":
    main()
