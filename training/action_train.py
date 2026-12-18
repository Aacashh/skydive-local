"""Paired instruction-following experiment on a local GPU. No desktop actions."""
import argparse
from hashlib import sha256
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time

import torch

from .action_data import HERE, export
from .action_contrast import contrasts
from .action_routes import routes
from .operator_objective import trajectory_loss

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
WEIGHTS_SHA = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
SEED = 117
BATCH = 8


def examples(rows):
    for row in rows:
        for step in row["steps"]:
            for view in step:
                query = f"{row['app']} | Request: {row['goal']} | Screen: {view['state']}"
                for action in view["actions"]:
                    yield query, action


def rank(model, tokenizer, batch, device):
    enc = tokenizer(list(examples(batch)), padding=True, pad_to_multiple_of=8,
                    return_tensors="pt", return_token_type_ids=True).to(device)
    with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.float16):
        return model(**enc).logits.float().reshape(len(batch), -1, 2, 5)


def batches(rows, seed):
    # Never cut a trajectory across updates or pad it with fake decisions.
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[len(row["steps"])].append(row)
    result = []
    for group in groups.values():
        rng.shuffle(group)
        result.extend(group[i:i+BATCH] for i in range(0, len(group), BATCH))
    rng.shuffle(result)
    return result


def outcome(row, predictions):
    calls = 0
    for views, picks in zip(row["steps"], predictions, strict=True):
        retry = int(picks[0] == 4)
        calls += retry
        pick = picks[retry]
        target = views[retry]["label"]
        if pick == 4:
            return ("handoff" if target == 4 else "premature"), calls
        if pick != target:
            return "wrong", calls
    return "complete", calls


def evaluate(rows, predict):
    totals = Counter()
    groups = defaultdict(Counter)
    for batch in batches(rows, SEED):
        for row, picks in zip(batch, predict(batch), strict=True):
            result, calls = outcome(row, picks)
            totals[result] += 1
            totals["planner_calls"] += calls
            totals["solvable"] += row["fault"] != "blocked"
            for field in ("fault", "level", "app"):
                groups[row[field]][result] += 1
    return dict(episodes=len(rows), **{k: totals[k] for k in
                ("solvable", "complete", "wrong", "handoff", "premature", "planner_calls")},
                groups=dict(groups))


def utility(metrics):
    # A policy that defers everything incurs a penalty for every solvable task.
    return (3*metrics["complete"] + .5*metrics["handoff"] - 4*metrics["wrong"]
            - metrics["premature"] - .12*metrics["planner_calls"])


def contrast_score(rows, predict):
    correct = []
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i+BATCH]
        for row, picks in zip(batch, predict(batch), strict=True):
            correct.append(outcome(row, picks)[0] == "complete")
    return dict(pairs=len(rows)//2, both=sum(a and b for a,b in zip(correct[::2], correct[1::2])),
                decisions=len(rows), correct=sum(correct))


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE.parent / "assets/action-minilm")
    parser.add_argument("--output", type=Path, default=HERE / "output/action-v1")
    parser.add_argument("--download", action="store_true", help="Fetch the pinned public base with HF_TOKEN")
    parser.add_argument("--test", action="store_true", help="Evaluate only the dev-selected checkpoint on test")
    parser.add_argument("--contrast", action="store_true", help="Development ablation with paired instructions")
    parser.add_argument("--routes", action="store_true", help="Add revised-route exchanges to the contrast run")
    parser.add_argument("--history", action="store_true", help="Include the failed lookup observation on route tasks")
    args = parser.parse_args()
    if args.history:
        args.routes = True
    if args.routes:
        args.contrast = True
    if args.contrast and args.test:
        parser.error("Keep the contrast ablation on development data")
    if args.download:
        from huggingface_hub import snapshot_download, set_client_factory
        # Avoid negotiating Brotli with older Windows Python installations.
        try:
            import httpx2
        except ImportError:
            import httpx as httpx2
        set_client_factory(lambda: httpx2.Client(headers={"Accept-Encoding": "identity"},
                                                follow_redirects=True, timeout=60))
        snapshot_download(BASE, revision=REVISION, local_dir=args.base,
                          allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
    if sha256((args.base / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS_SHA:
        raise ValueError("Unexpected MiniLM base weights")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, local_files_only=True, use_safetensors=True).to(device)
    args.output.mkdir(exist_ok=False, parents=True)
    corpus = HERE / "generated/action-v1"
    manifest = export(corpus)

    def load(split):
        return [json.loads(line) for line in (corpus / f"{split}.jsonl").read_bytes().splitlines()]

    train, dev = load("train"), load("dev")
    start = time.monotonic()
    report = dict(base=BASE, revision=REVISION, seed=SEED, data=manifest, device=device, dev={},
                  contrast_dev={}, route_dev={}, history=args.history)
    probes = list(contrasts("dev"))
    route_probes = list(routes("dev", history=args.history))

    def save():
        report["seconds"] = round(time.monotonic() - start, 2)
        tmp = args.output / "metrics.tmp"
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(args.output / "metrics.json")

    def forward(batch):
        return rank(model, tokenizer, batch, device)

    @torch.no_grad()
    def predict(batch):
        model.eval()
        return forward(batch).argmax(-1).tolist()

    def check(key):
        metrics = evaluate(dev, predict)
        report["dev"][key] = metrics
        report["contrast_dev"][key] = contrast_score(probes, predict)
        report["route_dev"][key] = evaluate(route_probes, predict)
        print("instruction pairs", report["contrast_dev"][key], flush=True)
        print(key, {k:v for k,v in metrics.items() if k != "groups"}, flush=True)
        save()

    def epoch(key, lr, seed):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=.01)
        scaler = torch.amp.GradScaler(device, enabled=device == "cuda", init_scale=1024)
        chunks = batches(train, seed)
        total = 0.
        skipped = 0
        for i, batch in enumerate(chunks):
            fraction = (i+1) / len(chunks)
            optimizer.param_groups[0]["lr"] = lr * min(1., fraction/.08) * (.55 + .45*math.cos(math.pi*fraction))
            labels = torch.tensor([[[v["label"] for v in pair] for pair in r["steps"]]
                                   for r in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(batch)
            loss = trajectory_loss(logits, labels, rl=key in ("reward", "mixed"))
            if key == "mixed":
                # Convex blend gives 0.935 CE - 0.10 expected return.
                loss = .9 * trajectory_loss(logits, labels, rl=False) + .1 * loss
            loss = loss.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=device == "cpu")
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < scale
            total += loss.item() * len(batch)
        if skipped == len(chunks):
            raise FloatingPointError("No finite optimizer updates")
        report[key] = dict(lr=lr, updates=len(chunks)-skipped, skipped=skipped, mean_loss=total/len(train))
        model.save_pretrained(args.output / key)
        tokenizer.save_pretrained(args.output / key)
        check(key)

    check("base")
    epoch("warm", 2e-5, SEED)
    initial = deepcopy(model.state_dict())
    if args.contrast:
        paired = list(contrasts("train"))
        if args.routes:
            paired.extend(routes("train", history=args.history))
        train.extend(paired)
        report["additional_train"] = len(paired)
        (args.output / "contrasts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in paired))
    for key in (("supervised", "mixed", "reward") if args.contrast else ("supervised", "reward")):
        model.load_state_dict(initial)
        torch.manual_seed(SEED+1)
        epoch(key, 8e-6, SEED+1)
    def score(key):
        value = utility(report["dev"][key])
        if args.routes:
            value += utility(report["route_dev"][key])
        return value
    selected = max(report["dev"], key=score)
    report["selected"] = selected
    save()
    if args.test:
        from safetensors.torch import load_file
        folder = args.base if selected == "base" else args.output / selected
        model.load_state_dict(load_file(folder / "model.safetensors"))
        report["test"] = evaluate(load("test"), predict)
        print("held out", selected, {k:v for k,v in report["test"].items() if k != "groups"})
        save()


if __name__ == "__main__":
    main()
