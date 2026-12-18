"""Reload trained checkpoints offline. Compare alternate observations on the same weights."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .action_train import rank, evaluate, contrast_score
from .action_routes import routes
from .action_contrast import contrasts
from .action_data import HERE


@torch.no_grad()
def audit(folder):
    report = json.loads((folder / "metrics.json").read_bytes())
    chosen = report["selected"]
    base = HERE.parent / "assets/action-minilm"
    path = base if chosen == "base" else folder / chosen
    tokenizer = AutoTokenizer.from_pretrained(path if (path/"tokenizer.json").exists() else base,
                                              local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True).to(device).eval()

    def predict(batch):
        return rank(model, tokenizer, batch, device).argmax(-1).tolist()

    probes = list(contrasts("dev"))
    hidden = [dict(r, goal="") for r in probes]
    masked = contrast_score(hidden, predict)
    if masked["both"]:
        raise ValueError("Identical inputs yielded different choices")
    result = dict(checkpoint=chosen, contrast=contrast_score(probes, predict), no_goal=masked)
    for key, history in (("screen", False), ("history", True)):
        metrics = evaluate(list(routes("dev", history=history)), predict)
        result[key] = {k:v for k,v in metrics.items() if k != "groups"}
    # Keep the state, candidate slate and answer fixed. Change only the way an
    # unsuccessful lookup is reported, then remove the planner hint separately.
    for key, phrase in (
        ("paraphrase", "I tried looking once and got nowhere. The display has not changed."),
        ("short", "One failed lookup. View unchanged."),
        ("without_hint", None),
    ):
        records = list(routes("dev", history=phrase is None))
        for row in records:
            first, second = row["steps"][0]
            if phrase:
                first["state"] += " " + phrase
                if row["fault"] == "blocked":
                    second["state"] += " " + phrase
            else:
                second["state"] = second["state"].split("New observation: ", 1)[1]
        metrics = evaluate(records, predict)
        result[key] = {k:v for k,v in metrics.items() if k != "groups"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for folder in args.runs:
        result = audit(folder)
        print(folder, result, flush=True)
        (folder/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
