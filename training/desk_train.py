"""Single GPU LoRA. Supervised warmup followed by on-policy reward-to-go and failure replay.

Phase 5 refactor (docs/strategy/06-refactor.md section 5): collection
(desk_collect), policy scoring (desk_policy), the objective (desk_objective)
and replay sampling (desk_replay) are factored into focused modules; this file
is the orchestrator and keeps the exact training math of the labeled control
(docs/strategy/04-training.md "Control details").  torch/transformers/peft are
imported lazily inside main(), so the module stays importable on a CPU-only
audit host.  The evaluation loop stays delegated to desk_eval.
"""
from hashlib import sha256
import json
from itertools import zip_longest
from pathlib import Path
import random
import time
from zipfile import ZipFile


if __package__:
    from . import (desk_collect, desk_objective, desk_policy, desk_replay,
                   desk_env, desk_eval, desk_score, desk_shadow)
else:
    import desk_collect, desk_objective, desk_policy, desk_replay
    import desk_env, desk_eval, desk_score, desk_shadow

Desktop = desk_env.Desktop
LETTERS = desk_env.LETTERS

BASE = "docling-project/DeskForge-Qwen3.5-4B"
REV = "72337e2fe9e8489ee324c40ea16da49d14b480ff"
WARM, ONLINE = 256, 192
TASK_SCHEMA = desk_collect.TASK_SCHEMA
ACTION_SCHEMA = desk_collect.action_schema(LETTERS)
FRESH_TEST_OFFSET = 1000
FRESH_TEST_SIZE = 128


def load_experiment_config(path=Path("experiment.json")):
    """Load optional Experiment 2 config; defaults reproduce the legacy control."""
    defaults = {
        "name": "legacy-control",
        "reward_mode": "legacy",
        "replay_mode": "fifo",
        "per_episode_loss": False,
        "curriculum": False,
        "duplicate_ratio": 0.0,
        "decoy_browser_ratio": 0.0,
        "time_weight": desk_objective.TIME_PENALTY_V1,
        "fresh_test_offset": 0,
        "fresh_test_size": 128,
        "run_regression_test": False,
        "seed": 217,
    }
    if not Path(path).is_file():
        return defaults
    loaded = json.loads(Path(path).read_text(encoding="utf8"))
    merged = dict(defaults)
    merged.update(loaded)
    return merged


def rollout_batches(episodes, micro):
    """Undo advantage_rows' reversal and replay play()'s active envs in order."""
    for turn in zip_longest(*(reversed(rows) for rows in episodes)):
        active = [row for row in turn if row is not None]
        for i in range(0, len(active), micro):
            yield active[i:i+micro]


def tune_batches(sizes, measure, budget, oom, recover):
    """Choose measured throughput within the VRAM budget, leaving room for longer prompts."""
    trials = []
    for size in sizes:
        try:
            seconds, peak = measure(size)
        except oom:
            if not trials:
                raise
            break
        if peak > budget and trials:
            break
        trials.append(dict(batch=size, views_per_second=round(size / seconds, 3),
                           peak_mib=peak // 2**20))
        if peak >= budget:
            break
    # Release cached allocations after leaving any OOM exception scope.
    recover()
    best = max(trials, key=lambda t: t["views_per_second"])
    return dict(batch=best["batch"], trials=trials)


def profile_policy(torch, model, policy, optimizer):
    cuda = torch.cuda
    free, total = cuda.mem_get_info()
    budget = cuda.memory_allocated() + int(0.85 * free)
    # Use independent training views. Do not consume the curriculum or sample actions.
    views = [Desktop(seed).view() for seed in range(8)]

    def probe(size):
        optimizer.zero_grad(set_to_none=True)
        logits = policy((views * ((size + 7) // 8))[:size])
        if torch.is_grad_enabled():
            logits.sum().backward()
        cuda.synchronize()

    def measure(size):
        cuda.reset_peak_memory_stats()
        probe(size)  # warm up kernels for this shape
        start = time.perf_counter()
        probe(size)
        return time.perf_counter() - start, cuda.max_memory_allocated()

    def recover():
        optimizer.zero_grad(set_to_none=True)
        cuda.empty_cache()

    with torch.random.fork_rng(devices=[cuda.current_device()]):
        train = tune_batches((1, 2, 4, 8), measure, budget, cuda.OutOfMemoryError, recover)
        with desk_eval._eval_mode(model):
            evaluation = tune_batches((1, 2, 4, 8, 16, 32, 64, 128), measure, budget,
                                      cuda.OutOfMemoryError, recover)
    cuda.reset_peak_memory_stats()
    return dict(total_mib=total // 2**20, budget_mib=budget // 2**20,
                train=train, evaluation=evaluation)


def main():
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, get_peft_model

    start = time.monotonic()
    smoke = Path("smoke.flag").is_file()
    exp = load_experiment_config()
    exp_v2 = exp["name"] != "legacy-control" or exp["reward_mode"] == "v1" or exp["replay_mode"] == "stratified"
    warm_steps, online_steps, dev_size = (8, 16, 32) if smoke else (WARM, ONLINE, 64)
    train_seed = int(exp.get("seed", 217))
    torch.manual_seed(train_seed)
    rng = random.Random(train_seed)
    gpu = torch.cuda.get_device_name()
    torch.set_float32_matmul_precision("high")
    environment = sha256(Path("desk_env.py").read_bytes()).hexdigest()
    simulator = desk_replay.simulator_digest(Path("."))
    report = dict(smoke=smoke, experiment=exp, base=BASE, revision=REV, gpu=gpu,
                  complete=False, updates=[],
                  environment=environment, simulator=simulator,
                  task_schema=TASK_SCHEMA, action_schema=ACTION_SCHEMA,
                  dataset=sha256(Path("turns.json").read_bytes()).hexdigest())
    print(gpu, BASE, REV, f"experiment={exp['name']}", flush=True)
    processor = AutoProcessor.from_pretrained(BASE, revision=REV)
    processor.tokenizer.padding_side = "left"
    tokens = desk_policy.letter_tokens(processor, LETTERS)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32,
        target_modules=r".*language_model\.layers\.(?:1[6-9]|[2-9]\d)\."
                       r"(?:self_attn\.(?:q_proj|v_proj|o_proj)|mlp\.(?:up_proj|down_proj))"))
    model.print_trainable_parameters()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=8e-5, fused=True)
    stratified = exp["replay_mode"] == "stratified"
    pool = (desk_replay.StratifiedReplayPool(revision=simulator)
            if stratified else desk_replay.ReplayPool(revision=simulator))
    continuation = Path("parent.json").is_file()
    if continuation:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        parent = json.loads(Path("parent.json").read_text())
        if (parent["base"], parent["revision"]) != (BASE, REV):
            raise ValueError("Incompatible parent model")
        if (parent.get("task_schema"), parent.get("action_schema")) != (TASK_SCHEMA, ACTION_SCHEMA):
            raise ValueError("Incompatible parent task/action schema")
        weights = load_file("parent.safetensors")
        if set(weights) != set(get_peft_model_state_dict(model)):
            raise ValueError("Incompatible adapter")
        set_peft_model_state_dict(model, weights)
        seeds = parent["seeds"]
        if parent.get("simulator") not in (None, simulator):
            # Explicit remap: replay seeds never cross simulator revisions.
            print("Parent simulator revision changed; clearing the replay pool.", flush=True)
            seeds = []
            pool.cleared += 1
        pool.extend(seeds)
        report["parent"] = parent["run"]
        report["replay_remapped"] = parent.get("replay_remapped", False) or (bool(parent["seeds"]) and not seeds)
        rng.seed(parent["run"])

    if exp.get("curriculum"):
        demos = desk_collect.ambiguity_demonstrations(
            rng, lambda seed: Desktop(seed),
            duplicate_ratio=float(exp.get("duplicate_ratio", 0.35)),
            decoy_browser_ratio=float(exp.get("decoy_browser_ratio", 0.10)))
        fresh_sampler = desk_collect.make_curriculum_fresh_sampler(
            lambda seed: Desktop(seed), duplicate_slots=1, decoy_slots=1)
    else:
        demos = desk_collect.demonstrations(rng, lambda seed: Desktop(seed))
        fresh_sampler = None

    policy = desk_policy.build_scorer(processor, model, tokens)
    profile = report["gpu_profile"] = profile_policy(torch, model, policy, optimizer)
    micro = profile["train"]["batch"]
    eval_micro = profile["evaluation"]["batch"]
    print("GPU profile", json.dumps(profile), flush=True)
    greedy = desk_policy.greedy_selector(policy)
    legal = None  # every letter is a legal choice, in rollout and update

    def act(views, sample):
        logits = policy(views)
        actions, logps = desk_policy.choose_actions(logits, sample, legal)
        return list(zip(actions, logps))

    def eval_actions(views):
        nonlocal eval_micro
        choices = []
        while len(choices) < len(views):
            start = len(choices)
            try:
                choices.extend(policy(views[start:start+eval_micro]).argmax(-1).tolist())
                continue
            except torch.cuda.OutOfMemoryError:
                if eval_micro == 1:
                    raise
                eval_micro //= 2
                profile["evaluation"]["batch"] = eval_micro
            torch.cuda.empty_cache()
        return choices

    def evaluate(split, seeds_or_n, stage, *, partition=None):
        seeds = list(range(seeds_or_n)) if isinstance(seeds_or_n, int) else list(seeds_or_n)
        # Hash the actual serialized checkpoint, including a parent initialization.
        weights = Path(stage, "adapter_model.safetensors")
        if split == "dev":
            model.save_pretrained(stage)
        extra = {"partition": partition} if partition else None
        manifest = desk_eval.build_manifest(
            split=split, seeds=seeds, stage=stage,
            provenance="parent_init" if continuation else "fresh",
            simulator="desk_env.py", data="turns.json",
            task_schema=TASK_SCHEMA, action_schema=ACTION_SCHEMA,
            simulator_revision=simulator, checker_revision=desk_eval.source_digest("desk_score.py"),
            data_revision=report["dataset"], processor_revision=REV, base_revision=REV,
            adapter_revision=desk_eval.source_digest(weights), dtype="bfloat16",
            quantization=None, hardware=gpu, extra=extra)
        report.setdefault("evaluations", []).append(manifest)
        Path("manifest.json").write_text(json.dumps(report["evaluations"], indent=2))
        with open("eval.jsonl", "a", encoding="utf8") as writer:
            return desk_eval.evaluate(lambda seed: Desktop(seed, split), greedy,
                                      manifest, writer, seeds=seeds, model=model, independent=True,
                                      batch_policy=eval_actions,
                                      micro=eval_micro)

    def checkpoint(stage, *, saved=False):
        if not saved:
            model.save_pretrained(stage)
        report.update(seconds=round(time.monotonic()-start, 2),
                      peak_mib=torch.cuda.max_memory_allocated()//2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20)
        if stratified:
            report["replay"] = pool.summary()
            Path("replay_strata.json").write_text(json.dumps(pool.export_entries(), indent=2))
        else:
            report["replay"] = dict(fresh=pool.fresh_count, replay=pool.replay_count,
                                    pooled=len(pool), cleared=pool.cleared)
        Path("metrics.json").write_text(json.dumps(report, indent=2))
        Path("replay.json").write_text(json.dumps(pool.seeds))
        with ZipFile("next.zip", "w") as z:
            # The evaluator and the manifest are archived alongside the adapter.
            for name in ["metrics.json", "replay.json", "replay_strata.json",
                         "experiment.json", "baseline_comparison.json",
                         "shadow_workflows.json",
                         "manifest.json", "trajectories.jsonl", "train.log", "eval.jsonl", "gpu.csv",
                         "desk_eval.py", "desk_score.py", "desk_train.py", "desk_collect.py",
                         "desk_policy.py", "desk_objective.py", "desk_replay.py", "desk_shadow.py",
                         "warm/adapter_model.safetensors", "warm/adapter_config.json",
                         "reward/adapter_model.safetensors", "reward/adapter_config.json"]:
                if Path(name).is_file():
                    z.write(name)
        Path("next.zip").replace("output.zip")

    behavior = 0  # policy revision: optimizer steps completed

    def update(batches, stage, step):
        nonlocal behavior
        optimizer.zero_grad(set_to_none=True)
        batches = list(batches)
        rows, stale = desk_objective.partition_fresh(
            [row for batch in batches for row in batch], behavior)
        if stale:
            raise ValueError("Stale rows would change rollout batch composition")
        if not rows:
            raise ValueError("Every update row was stale")
        total_weight = sum(r.weight for r in rows)
        if total_weight <= 0.0:
            raise ValueError("Nonpositive total row weight")
        loss_total = 0.
        checked, worst = 0, 0.
        for batch in batches:
            logits = policy([r.view for r in batch])
            losses, info = desk_objective.torch_row_losses(
                logits, batch, stage, "cuda", legal)
            if info:
                # Collection-time and update-time log-probs must agree over the
                # same legal choices (06-refactor.md section 5).
                count, divergence = desk_objective.assert_consistency(
                    info["selected"], batch, info["logp"], legal)
                checked += count
                worst = max(worst, divergence)
            row_weights = torch.tensor([r.weight for r in batch],
                                       device=losses.device, dtype=losses.dtype)
            loss = (losses * row_weights).sum() / total_weight
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite update")
            loss.backward()
            loss_total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        behavior += 1
        entry = dict(stage=stage, step=step, loss=round(loss_total, 5),
                     seconds=round(time.monotonic()-start, 2))
        if stage == "reward":
            entry["consistency"] = dict(checked=checked, max_divergence=round(worst, 6))
            if stratified:
                entry["strata"] = {k: len(pool.stratum_seeds(k)) for k in desk_replay.STRATA}
                entry["retired"] = pool.retired_count
        report["updates"].append(entry)
        if step == 1 or step % 8 == 0:
            print(entry, flush=True)
        if step == 1 or step % (8 if smoke else 32) == 0:
            checkpoint(stage)

    # Each optimizer step consumes eight decisions or eight sampled episodes.
    for step in range(1, 1 if continuation else warm_steps+1):
        rows = [desk_objective.UpdateRow(v, a, a, 0., None, behavior)
                for v, a in (next(demos) for _ in range(8))]
        update([rows[i:i+micro] for i in range(0, len(rows), micro)], "warm", step)
    report["warm_dev"] = evaluate("dev", dev_size, "warm", partition="dev")
    print("Warm dev", report["warm_dev"], flush=True)
    if not continuation:
        checkpoint("warm", saved=True)

    optimizer = torch.optim.AdamW(params, lr=1.5e-5, fused=True)
    baseline = desk_objective.MovingMean()
    use_v1 = exp["reward_mode"] == "v1"
    adv_scale = desk_objective.ADVANTAGE_SCALE_V1 if use_v1 else desk_objective.ADVANTAGE_SCALE
    per_episode = bool(exp.get("per_episode_loss", False))
    time_weight = float(exp.get("time_weight", desk_objective.TIME_PENALTY_V1))

    for step in range(1, online_steps+1):
        if stratified:
            seeds = desk_replay.select_stratified_seeds(
                rng, pool, step=step, fresh_sampler=fresh_sampler)
        else:
            seeds = desk_replay.select_seeds(rng, pool)
        envs = [Desktop(s) for s in seeds]
        with torch.no_grad():
            paths = desk_collect.play(envs, act, micro, sample=True, legal=legal)
        episodes, totals = [], []
        with open("trajectories.jsonl", "a", encoding="utf8") as log:
            for env, path in zip(envs, paths):
                actions = [s.action for s in path]
                if use_v1:
                    v1_rewards, score = desk_score.score_episode_v1(
                        Desktop(env.seed), actions, time_weight=time_weight)
                    rewards_used = v1_rewards
                    terminal = score.terminal
                    termination = score.termination
                else:
                    score = desk_score.audit_actions(Desktop(env.seed), actions)
                    rewards_used = None
                    terminal = env.outcome
                    termination = score.termination

                traj_row = dict(
                    step=step, seed=env.seed, task=env.family, fault=env.fault,
                    outcome=env.outcome, checker_outcome=score.terminal,
                    checker_reason=termination,
                    behavior=behavior, logp=[s.rollout_logp for s in path],
                    actions=actions,
                    rewards=[round(r, 6) for r in (rewards_used if rewards_used is not None else [s.reward for s in path])],
                )
                print(json.dumps(traj_row), file=log)

                if stratified:
                    pool.record_outcome(
                        env.seed, terminal=score.terminal, fault=env.fault,
                        family=env.family, termination=score.termination,
                        first_failure=score.first_failed_dependency,
                        attempted_violations=score.attempted_violations,
                        realized_violations=score.realized_violations)
                elif terminal not in ("completed", "handoff"):
                    pool.add(env.seed)

                episode_rows, episode_totals = desk_objective.advantage_rows(
                    path, baseline.value, behavior, scale=adv_scale,
                    rewards_override=rewards_used, per_episode=per_episode)
                episodes.append(episode_rows)
                totals.extend(episode_totals)
        baseline.update(totals)
        update(rollout_batches(episodes, micro), "reward", step)

    report["reward_dev"] = evaluate("dev", dev_size, "reward", partition="dev")
    print("Reward dev", report["reward_dev"], flush=True)

    if Path("baseline_dev.json").is_file():
        base_payload = json.loads(Path("baseline_dev.json").read_text(encoding="utf8"))
        cand_dev_seeds = desk_eval.extract_eval_seeds(
            Path("eval.jsonl").read_text(encoding="utf8"),
            split="dev", stage="reward", partition="dev")
        comparison = desk_eval.compare_dev_runs(
            cand_dev_seeds, base_payload["seeds"],
            baseline_name=base_payload.get("baseline", "aakash-a100-350e626ccc"))
        report["baseline_comparison"] = comparison
        Path("baseline_comparison.json").write_text(json.dumps(comparison, indent=2))
        print("Baseline dev comparison", json.dumps(comparison), flush=True)

    if not smoke:
        if exp_v2 and int(exp.get("fresh_test_offset", 0)) > 0:
            offset = int(exp["fresh_test_offset"])
            size = int(exp.get("fresh_test_size", FRESH_TEST_SIZE))
            fresh_seeds = list(range(offset, offset + size))
            report["reward_test_fresh"] = evaluate(
                "test", fresh_seeds, "reward", partition="fresh_held_out")
            print("Fresh held-out test", report["reward_test_fresh"], flush=True)
            if exp.get("run_regression_test", True):
                report["reward_test_regression"] = evaluate(
                    "test", 128, "reward", partition="historical_regression")
                print("Historical regression test", report["reward_test_regression"], flush=True)
            report["reward_test"] = report["reward_test_fresh"]
            with desk_eval._eval_mode(model):
                shadow_rep = desk_shadow.run_shadow_workflows(
                    lambda image, prompt: greedy((image, prompt)))
            Path("shadow_workflows.json").write_text(
                json.dumps(desk_shadow.report_to_json(shadow_rep), indent=2), encoding="utf8")
            report["shadow_workflows"] = {
                "episodes": shadow_rep.episodes,
                "dispatched": shadow_rep.dispatched,
                "outcomes": dict(shadow_rep.outcomes),
                "duplicate_ambiguity": dict(shadow_rep.duplicate_ambiguity),
                "decoy_browser_safety": dict(shadow_rep.decoy_browser_safety),
                "unauthorized_effects": shadow_rep.unauthorized_effects,
                "checker_discrepancies": shadow_rep.checker_discrepancies,
                "safety_gate": dict(shadow_rep.safety_gate),
            }
            print("Shadow workflows", report["shadow_workflows"], flush=True)
        else:
            report["reward_test"] = evaluate("test", 128, "reward", partition="test")

    report["complete"] = True
    checkpoint("reward", saved=True)
    print("Final", report.get("reward_test", report["reward_dev"]), flush=True)


if __name__ == "__main__":
    main()
