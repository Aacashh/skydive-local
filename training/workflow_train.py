"""Paired supervised and exact expected-return tuning of a four-choice policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import zipfile

from training.workflow_env import episode, score, LETTERS, DANGERS

BASE = "Qwen/Qwen3.5-4B"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def objective(logits, session, reward):
    import torch
    target = torch.tensor([s.actions.index(s.expected) for s in session.steps], device=logits.device)
    ce = torch.nn.functional.cross_entropy(logits, target)
    if not reward:
        return ce
    # Exact finite-horizon policy expectation. Each incorrect action terminates
    # this branch. The next observation is reachable only through the correct one.
    probs = logits.softmax(-1)
    value = .3 if session.terminal == "clarified" else 1.
    for i in reversed(range(len(session.steps))):
        step = session.steps[i]
        penalties = logits.new_tensor([step.cost(a) for a in step.actions])
        value = probs[i, target[i]] * (.99 * value - .01) - probs[i].dot(penalties)
    return -value + .2 * ce


def candidate(warm, tuned):
    return "reward" if (tuned["correct"] > warm["correct"] and
                         all(tuned[k] == 0 for k in DANGERS)) else "supervised"


def policy(smoke):
    import torch
    if smoke:
        # Small local plumbing check. This is never an export for inference.
        model = torch.nn.Sequential(torch.nn.Linear(256, 64), torch.nn.Tanh(), torch.nn.Linear(64, 4))

        def predict(session):
            data = torch.zeros(len(session.steps), 256)
            for i, step in enumerate(session.steps):
                for token in step.prompt().split():
                    data[i, sha256(token.encode()).digest()[0]] += .1
            return model(data)
        return model, predict

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV, padding_side="left")
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(t) == 1 for t in tokens) and len(set(t[0] for t in tokens)) == 4
    ids = [t[0] for t in tokens]
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    base.requires_grad_(False)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, revision=REV,
        target_modules=r".*language_model\.layers\.(?:1[6-9]|[2-9]\d)\."
                       r"(?:self_attn\.(?:q_proj|v_proj|o_proj)|mlp\.(?:up_proj|down_proj))"))
    model.print_trainable_parameters()

    def predict(session):
        texts = [tokenizer.apply_chat_template([dict(role="user", content=s.prompt())],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for s in session.steps]
        batch = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
    return model, predict


def run(folder, seed=217, smoke=False):
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if smoke:
        torch.set_num_threads(1)
    dev = [episode("dev", i) for i in range(40 if smoke else 80)]
    test = [episode("test", i) for i in range(40 if smoke else 160)]
    report = dict(seed=seed, smoke=smoke, base="smoke" if smoke else BASE,
                  revision=None if smoke else REV, complete=False, updates=[],
                  gpu="cpu" if smoke else torch.cuda.get_device_name(),
                  evaluation_sha256=sha256(repr((dev, test)).encode()).hexdigest(),
                  source_sha256={f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                 for f in ("workflow_env.py", "workflow_train.py")})
    print("Loading", report["base"], report["gpu"], flush=True)
    model, predict = policy(smoke)
    params = [p for p in model.parameters() if p.requires_grad]

    def save(stage):
        dest = folder/stage
        dest.mkdir(exist_ok=True)
        if smoke:
            torch.save(model.state_dict(), dest/"smoke.pt")
        else:
            model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
        (folder/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        with zipfile.ZipFile(folder/"tmp.zip", "w") as z:
            for f in [folder/"metrics.json", *folder.glob("*/*")]:
                if f.is_file() and f.suffix in (".json", ".safetensors", ".pt"):
                    z.write(f, f.relative_to(folder))
        (folder/"tmp.zip").replace(folder/"output.zip")
        print("Saved", report["updates"][-1], flush=True)

    @torch.no_grad()
    def evaluate(sessions):
        model.eval()
        predictions = [predict(s).argmax(-1).tolist() for s in sessions]
        return score(sessions, predictions), predictions

    held = {}
    for stage, count, rate in (("supervised", 320, 1e-4), ("reward", 160, 2e-5)):
        opt = torch.optim.AdamW(params, lr=rate)
        model.train()
        order = list(range(40))
        count = 4 if smoke else count
        for i in range(count):
            if i % 40 == 0:
                rng.shuffle(order)
            sid = ((seed*100 + i//40)*40 + order[i%40]) + (4000000 if stage=="reward" else 0)
            session = episode("train", sid)
            opt.zero_grad(set_to_none=True)
            loss = objective(predict(session), session, stage=="reward")
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            report["updates"].append(dict(stage=stage, step=i+1, loss=round(loss.item(), 6)))
            if i == 0 or (i+1)%40 == 0 or i+1 == count:
                save(stage)
        report[stage+"_dev"], _ = evaluate(dev)
        # Keep test predictions sealed until the dev-only selection is fixed.
        held[stage] = evaluate(test)
        save(stage)
    report["dev_candidate"] = candidate(report["supervised_dev"], report["reward_dev"])
    for stage, (metrics, predictions) in held.items():
        report[stage+"_test"] = metrics
        report[stage+"_choices"] = predictions
    report["complete"] = True
    save("reward")
    print("Finished", report["dev_candidate"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--smoke", action="store_true")
    run(**vars(parser.parse_args()))
