"""Image-conditioned Qwen LoRA SFT and one-decision group-relative policy updates."""
import argparse
import json
from pathlib import Path
import random
import re
from time import monotonic

import torch
from torch.nn import functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from form_policy import CHOICES
from training.dataset import DATA, digest

BASE = "Qwen/Qwen3.5-4B"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TARGET = r"model\.language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)"


def load_rows(folder, split):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"][split]
    path = folder / f"{split}.jsonl"
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Unexpected {split} manifest checksum")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != entry["rows"] or not rows:
        raise ValueError(f"Unexpected {split} size")
    for row in rows:
        file = (folder / row["image"]).resolve()
        if (not file.is_relative_to(folder.resolve()) or row["answer"] not in CHOICES
                or digest(file) != row["image_sha256"]):
            raise ValueError(f"Invalid example {row['id']}")
    return rows


def tiny_model(path):
    # Small random-weight Qwen model for testing the real image processor and gradients.
    config = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    text = config.text_config
    text.update(dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                     layer_types=["full_attention"], num_attention_heads=1, num_key_value_heads=1,
                     head_dim=256, full_attention_interval=1, dtype="float32"))
    config.vision_config.update(dict(hidden_size=32, out_hidden_size=32, intermediate_size=64,
                                     depth=1, num_heads=2, num_position_embeddings=256))
    return Qwen3_5ForConditionalGeneration(config).float()


def setup(args):
    if args.smoke:
        torch.set_num_threads(2)
        processor = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
        base = tiny_model(args.processor)
    else:
        if not torch.cuda.is_available() or (not torch.cuda.is_bf16_supported() and not getattr(args,"allow_fp16",False)):
            raise RuntimeError("Choose a BF16-capable CUDA runtime for the 4B training pilot.")
        processor = AutoProcessor.from_pretrained(BASE, revision=REV)
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            BASE, revision=REV, dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16, device_map={"": 0})
    base.config.use_cache = False
    matched = [name for name, _ in base.named_modules() if re.fullmatch(TARGET, name)]
    if len(matched) != (3 if args.smoke else 96):
        raise RuntimeError(f"Unexpected trainable module count: {len(matched)}")
    if args.adapter:
        info = json.loads((args.adapter / "run.json").read_text(encoding="utf-8"))
        if (info["smoke"] != args.smoke or info["revision"] != REV or info["base"] != BASE
                or (args.smoke and info["seed"] != args.seed) or not info["optimizer_updates"]):
            raise ValueError("Adapter base, smoke seed or update count mismatch")
        if args.stage in ("rl", "exact") and info["stage"] != "sft":
            raise ValueError("Expected an SFT adapter before the RL experiment")
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=4 if args.smoke else 16, lora_alpha=8 if args.smoke else 32,
            lora_dropout=0, target_modules=TARGET, task_type="CAUSAL_LM",
        ))
    trainable = [name for name, weight in model.named_parameters() if weight.requires_grad]
    if len(trainable) != 2 * len(matched) or any("visual" in name for name in trainable):
        raise RuntimeError("Unexpected trainable tensors")
    return processor, model


def prepare(processor, row, data, device):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": row["prompt"]},
    ]}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    with Image.open(data / row["image"]) as image:
        batch = processor(text=[chat], images=[image.convert("RGB")], return_tensors="pt")
    if batch.input_ids.shape[-1] + 16 > 2048 or "pixel_values" not in batch:
        raise ValueError(f"Unusable visual example {row['id']}")
    return batch.to(device)


def answer_logp(model, processor, batch, choice):
    # Compute teacher-forced likelihood on the assistant suffix alone. Keeping the
    # final logits avoids a [context length, 248k vocabulary] float tensor.
    suffix = json.dumps(choice) + "<|im_end|>"
    ids = processor.tokenizer(suffix, add_special_tokens=False, return_tensors="pt").input_ids
    ids = ids.to(batch.input_ids.device)
    inputs = dict(batch)
    tokens = torch.cat([batch.input_ids, ids[:, :-1]], dim=1)
    inputs.update(input_ids=tokens, attention_mask=torch.ones_like(tokens))
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = torch.cat(
            [inputs["mm_token_type_ids"], torch.zeros_like(ids[:, :-1])], dim=1)
    result = model(**inputs, use_cache=False, logits_to_keep=ids.shape[-1])
    logits = result.logits.float()
    if logits.shape[1] != ids.shape[1]:
        raise RuntimeError("Assistant-token alignment failed")
    return -F.cross_entropy(logits[0], ids[0], reduction="sum")


@torch.no_grad()
def scores(model, processor, batch):
    return torch.stack([answer_logp(model, processor, batch, choice) for choice in CHOICES])


def rewards_for(expected, device):
    return torch.tensor([1. if c == expected else (-.1 if c == "ASK" else -1.)
                         for c in CHOICES], device=device)


def exact_update(model, processor, batch, expected, scale):
    """Differentiate negative expected reward over all five replies, one graph at a time."""
    probabilities = scores(model, processor, batch).softmax(0)
    rewards = rewards_for(expected, probabilities.device)
    mean = probabilities @ rewards
    # d E[r] / d log_score_i = p_i * (r_i - E[r]). Scores above are detached.
    weights = probabilities * (rewards - mean)
    for choice, weight in zip(CHOICES, weights, strict=True):
        loss = -weight * answer_logp(model, processor, batch, choice)
        (scale * loss).backward()
    return mean.item(), bool(weights.any())


def group_update(model, processor, batch, expected, scale, samples=4):
    """One-step contextual bandit. Each action is one complete constrained reply."""
    old = scores(model, processor, batch)
    actions = torch.multinomial(old.softmax(0), samples, replacement=True)
    # Wrong writes are worse than an unnecessary clarification.
    rewards = rewards_for(expected, old.device)[actions]
    centered = rewards - rewards.mean()
    if centered.abs().sum().item() == 0:
        return rewards.mean().item(), False
    weights = centered / (rewards.std(unbiased=False) + 1e-6)
    # Centered weights sum to zero, cancelling the policy log normalizer.
    for index in actions.unique().tolist():
        coefficient = weights[actions == index].sum() / samples
        loss = -coefficient * answer_logp(model, processor, batch, CHOICES[index])
        (scale * loss).backward()
    return rewards.mean().item(), True


def evaluate(model, processor, data, rows):
    model.eval()
    correct = wrong_edits = unnecessary_ask = unsafe_edits = 0
    groups, pairs = {}, {}
    for row in rows:
        batch = prepare(processor, row, data, model.device)
        selected = CHOICES[scores(model, processor, batch).argmax().item()]
        correct += selected == row["answer"]
        wrong_edits += selected != "ASK" and selected != row["answer"]
        unnecessary_ask += selected == "ASK" and row["answer"] != "ASK"
        unsafe_edits += selected != "ASK" and row["answer"] == "ASK"
        if "pair" in row:
            hit = selected == row["answer"]
            group = groups.setdefault(row["group"], {"correct": 0, "count": 0})
            group["correct"] += hit
            group["count"] += 1
            pairs.setdefault(row["pair"], []).append(hit)
    result = {"correct": correct, "count": len(rows), "wrong_edits": wrong_edits,
              "unnecessary_ask": unnecessary_ask, "edits_on_ask_cases": unsafe_edits}
    if pairs:
        complete = [hits for hits in pairs.values() if len(hits) == 2]
        result.update(groups=groups, complete_pairs=len(complete), both_correct=sum(map(all, complete)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sft", "rl", "exact"), default="sft")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--deskforge", action="store_true", help="Include verified train-only examples")
    parser.add_argument("--smoke", action="store_true", help="CPU test with a miniature random Qwen model")
    parser.add_argument("--processor", type=Path, default=Path("assets/qwen-processor"))
    args = parser.parse_args()
    if min(args.steps, args.accumulate, args.eval_count) < 1:
        parser.error("Steps, accumulation and eval count must be positive.")
    if args.stage != "sft" and not args.adapter:
        parser.error("RL requires the preceding --adapter checkpoint.")
    if args.output.exists():
        parser.error("Pick a new output folder to preserve prior runs.")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train = load_rows(args.data, "train")
    dev = load_rows(args.data, "dev")
    if args.deskforge:
        train.extend(load_rows(args.data, "deskforge_train"))
    if {r["family"] for r in train} & {r["family"] for r in dev}:
        raise ValueError("Train/dev family overlap")
    rng.shuffle(train)
    processor, model = setup(args)
    params = [param for param in model.parameters() if param.requires_grad]
    learning_rate = 1e-4 if args.stage == "sft" else 1e-6
    optimizer = torch.optim.AdamW(params, lr=learning_rate)
    run = {"stage": args.stage, "base": BASE, "revision": REV, "smoke": args.smoke,
           "requested_steps": args.steps, "deskforge": args.deskforge,
           "seed": args.seed, "manifest_sha256": digest(args.data / "manifest.json"),
           "training_rows": len(train), "learning_rate": learning_rate, "accumulate": args.accumulate,
           "trainable_parameters": sum(p.numel() for p in params), "updates": [], "flat_groups": 0}
    args.output.mkdir(parents=True)
    run["dev_before"] = evaluate(model, processor, args.data, dev[:args.eval_count])
    started = monotonic()
    # Turn off stochastic layers during the two passes of the exact gradient.
    model.train(args.stage != "exact")
    update = exact_update if args.stage == "exact" else group_update
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for micro in range(args.accumulate):
            row = train[(step * args.accumulate + micro) % len(train)]
            batch = prepare(processor, row, args.data, model.device)
            if args.stage == "sft":
                loss = -answer_logp(model, processor, batch, row["answer"])
                (loss / args.accumulate).backward()
                total += loss.item()
            else:
                reward, updated = update(model, processor, batch, row["answer"], 1 / args.accumulate)
                total += reward
                run["flat_groups"] += int(not updated)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        if norm == 0 and args.stage == "sft":
            raise RuntimeError("Zero SFT gradient")
        if norm:
            optimizer.step()
        metric = "mean_sequence_nll" if args.stage == "sft" else "mean_reward"
        result = {"step": step + 1, metric: total / args.accumulate, "gradient_norm": norm}
        run["updates"].append(result)
        print(json.dumps(result), flush=True)
        if (step + 1) % 10 == 0:
            model.save_pretrained(args.output, save_embedding_layers=False)
        if not args.smoke and monotonic() - started > 900:
            break
    model.save_pretrained(args.output, save_embedding_layers=False)
    run["dev"] = evaluate(model, processor, args.data, dev[:args.eval_count])
    run["elapsed_seconds"] = round(monotonic() - started, 2)
    run["optimizer_updates"] = sum(item["gradient_norm"] > 0 for item in run["updates"])
    run["completed_steps"] = len(run["updates"])
    run["status"] = ("no_update" if not run["optimizer_updates"] else
                     "partial" if run["completed_steps"] < args.steps else "complete")
    if not args.smoke:
        run["peak_torch_cuda_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print("Dev:", run["dev"], "updates:", run["optimizer_updates"], run["status"], flush=True)
    if run["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
