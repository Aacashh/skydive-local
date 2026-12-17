"""Constrained one-token policy for rendered DOM controls and prior verified edits."""
from argparse import Namespace
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

import torch
from training.train import setup, REV, BASE

ACTIONS = "ABCDX"


def main():
    torch.manual_seed(42)
    processor, model = setup(Namespace(smoke=False, adapter=None, allow_fp16=True))
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in ACTIONS]
    assert all(len(t) == 1 for t in tokens)
    ids = [t[0] for t in tokens]
    for name, p in model.named_parameters():
        if p.requires_grad and int(name.split(".layers.")[1].split(".")[0]) < 24:
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    train, dev = [json.loads(Path(f"{split}.json").read_text()) for split in ("train", "dev")]
    epochs = 4 if "no_memory" in train[0] else 1
    samples = len(train)
    rng = random.Random(42)
    train = [item for _ in range(epochs) for item in rng.sample(train, samples)] if epochs > 1 else train
    if epochs == 1:
        rng.shuffle(train)
    out = Path("result")
    out.mkdir()
    report = dict(seed=42, revision=REV, base=BASE, device=torch.cuda.get_device_name(),
                  train=samples, epochs=epochs, dev=len(dev), batch=4, lr=5e-5, stage="dom-sft", steps=[])

    def forward(rows, memory=True):
        prompts = []
        for row in rows:
            text = row["prompt"]
            if not memory:
                text = re.sub(r"Last verified edit: .*", "Last verified edit: none", text)
                if "no_memory" in row:
                    text = text.split("\nFlags:")[0] + row["no_memory"]
            prompts.append(tokenizer.apply_chat_template([dict(role="user", content=text)],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False))
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
        labels = torch.tensor([ACTIONS.index(r["answer"]) for r in rows], device="cuda")
        return torch.nn.functional.cross_entropy(logits, labels), logits.argmax(-1)

    @torch.no_grad()
    def evaluate(memory):
        model.eval()
        correct = Counter()
        predictions = []
        for j in range(0, len(dev), 4):
            rows = dev[j:j+4]
            _, choices = forward(rows, memory)
            for row, index in zip(rows, choices.tolist()):
                choice = ACTIONS[index]
                predictions.append(choice)
                correct[row["kind"]] += int(row["answer"] == choice)
        model.train()
        return dict(correct=sum(correct.values()), groups=dict(correct), predictions="".join(predictions),
                    wrong_on_ask=sum(r["answer"] == "X" and c != "X" for r, c in zip(dev, predictions)),
                    needless_ask=sum(r["answer"] != "X" and c == "X" for r, c in zip(dev, predictions)))

    report["before"] = evaluate(True)
    report["before_no_memory"] = evaluate(False)
    print("Base", report["before"], flush=True)
    optimizer = torch.optim.AdamW(params, lr=report["lr"], fused=True)
    start = time.monotonic()
    for j in range(0, len(train), 4):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = forward(train[j:j+4])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        if not norm:
            raise RuntimeError("No gradient")
        optimizer.step()
        report["steps"].append([j//4+1, round(loss.item(), 6), round(norm, 6)])
        if j % 64 == 0:
            print("Step", report["steps"][-1], flush=True)
        if time.monotonic()-start > 900:
            break
    report.update(seconds=round(time.monotonic()-start, 2), peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                  optimizer_updates=len(report["steps"]), status="complete" if len(report["steps"])*4 == len(train) else "partial")
    report["after"] = evaluate(True)
    report["after_no_memory"] = evaluate(False)
    model.save_pretrained(out, save_embedding_layers=False)
    (out / "run.json").write_text(json.dumps(report, indent=2))
    print("Result", report["after"], flush=True)


if __name__ == "__main__":
    main()
