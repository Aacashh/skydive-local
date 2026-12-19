"""Reusable greedy evaluation loop for the desktop simulator.

Extracted from desk_train.py so the comparison is frozen and auditable.  This
module is importable on a CPU-only audit host: it has NO torch, transformers,
peft, PIL or tkinter dependency at module top level.  Heavy dependencies are
imported lazily inside functions, and both the environment and the policy are
injected as plain callables, so a fake environment and a fake policy drive the
whole loop in tests without a model.

The loop saves one row per step and a final row per seed for greedy "warm" and
"reward" evaluations, preceded by a single manifest row that records provenance
and revisions.  Rows carry only synthetic IDs, counts and numbers — never raw
views (images/prompts).
"""

from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random

# Provenance labels: how the evaluated policy was produced.
PROVENANCE = ("fresh", "parent_init", "exact_resume")
# Evaluation stages (both are greedy; the label says which adapter is measured).
STAGES = ("warm", "reward")


def source_digest(path):
    """sha256 of a file's bytes, used for manifest source digests."""
    return sha256(Path(path).read_bytes()).hexdigest()


def build_manifest(*, split, seeds, stage, provenance, simulator=None, data=None,
                   task_schema=None, action_schema=None, simulator_revision=None,
                   checker_revision=None, data_revision=None, processor_revision=None,
                   base_revision=None, adapter_revision=None, dtype=None,
                   quantization=None, hardware=None, extra=None):
    """Assemble a manifest dict recording provenance, splits and revisions.

    `simulator` and `data` are file paths whose sha256 digests are recorded under
    `source_digests`.  `provenance` must be one of PROVENANCE ("fresh",
    "parent_init" or "exact_resume"); the existing parent path reinitializes the
    optimizer and baseline, which is labeled "parent_init", while a true
    mid-run resume with optimizer state would be "exact_resume".
    """
    if provenance not in PROVENANCE:
        raise ValueError(f"provenance must be one of {PROVENANCE}, got {provenance!r}")
    manifest = {
        "split": split,
        "seeds": list(seeds),
        "stage": stage,
        "provenance": provenance,
        "task_schema": task_schema,
        "action_schema": action_schema,
        "simulator_revision": simulator_revision,
        "checker_revision": checker_revision,
        "data_revision": data_revision,
        "processor_revision": processor_revision,
        "base_revision": base_revision,
        "adapter_revision": adapter_revision,
        "dtype": dtype,
        "quantization": quantization,
        "hardware": hardware,
        "source_digests": {},
    }
    if simulator is not None:
        manifest["source_digests"]["simulator"] = source_digest(simulator)
    if data is not None:
        manifest["source_digests"]["data"] = source_digest(data)
    if extra:
        manifest.update(extra)
    return manifest


@contextmanager
def _eval_mode(model):
    """Explicit eval mode with no_grad, restoring the prior training mode after.

    torch is imported lazily and only when available; on a CPU-only host without
    torch the no_grad guard degrades to a no-op while model.eval()/model.train()
    are still honored, so mode restore is testable without torch.
    """
    if model is None:
        yield
        return
    was_training = getattr(model, "training", True)
    eval_fn = getattr(model, "eval", None)
    train_fn = getattr(model, "train", None)
    if callable(eval_fn):
        eval_fn()
    try:
        import torch
        guard = torch.no_grad()
    except ImportError:
        guard = nullcontext()
    try:
        with guard:
            yield
    finally:
        if callable(train_fn) and callable(eval_fn):
            (train_fn if was_training else eval_fn)()


def _emit(writer, row):
    """Write one row dict to a callable or file-like writer (JSON line)."""
    if writer is None:
        return
    if callable(writer):
        writer(row)
    elif hasattr(writer, "write"):
        writer.write(json.dumps(row) + "\n")
    else:
        raise TypeError("writer must be a callable or a file-like object")


def run_episodes(envs, policy, *, model=None, on_step=None, batch_policy=None, micro=1):
    """Run every env to completion with a greedy per-view policy.

    `policy` maps a single view to an action (int).  Returns `paths`, a list per
    env of (view, action, expert, reward) tuples.  `on_step(env, step, action,
    expert, reward)` fires after each step with the 1-based step index.  When
    `model` is given, the rollout runs in explicit eval mode and training mode is
    restored afterward.
    """
    paths = [[] for _ in envs]
    with _eval_mode(model):
        while True:
            active = [i for i, e in enumerate(envs) if not e.outcome]
            if not active:
                break
            if micro < 1:
                raise ValueError("micro must be positive")
            for offset in range(0, len(active), micro):
                indices = active[offset:offset + micro]
                views = [envs[i].view() for i in indices]
                actions = batch_policy(views) if batch_policy else [policy(view) for view in views]
                for i, view, choice in zip(indices, views, actions, strict=True):
                    env = envs[i]
                    action = int(choice)
                    expert = env.expert()
                    reward = env.step(action)
                    paths[i].append((view, action, expert, reward))
                    if on_step is not None:
                        on_step(env, len(paths[i]), action, expert, reward)
    return paths


def evaluate(env_factory, policy, manifest, writer, *, seeds, model=None, independent=False,
             batch_policy=None, micro=1):
    """Greedy evaluation: one row per step and a final row per seed.

    `env_factory` maps a seed to an env, `policy` maps a view to an action,
    `manifest` is a dict from build_manifest (written as the leading row), and
    `writer` is a callable or file-like receiving row dicts.  Returns the same
    aggregate summary dict the trainer always produced.
    """
    seeds = list(seeds)
    envs = [env_factory(seed) for seed in seeds]
    _emit(writer, {"kind": "manifest", "manifest": manifest})

    def on_step(env, step, action, expert, reward):
        _emit(writer, {"kind": "step", "seed": env.seed, "family": env.family,
                       "step": step, "action": action, "expert": expert,
                       "reward": reward, "outcome": env.outcome})

    paths = run_episodes(envs, policy, model=model, on_step=on_step,
                         batch_policy=batch_policy, micro=micro)
    checked = Counter()
    checked_by_fault = {}
    checked_by_task = {}
    discrepancies = 0
    if independent:
        if __package__:
            from . import desk_score
        else:
            import desk_score
    for env, path in zip(envs, paths):
        audit = {}
        if independent:
            # Replay the chosen actions from reset. The judge sees snapshots,
            # never labels from the demonstrator or simulator reward.
            score = desk_score.audit_actions(env_factory(env.seed), [r[1] for r in path])
            checked[score.terminal] += 1
            checked_by_fault.setdefault(env.fault, Counter())[score.terminal] += 1
            checked_by_task.setdefault(env.family, Counter())[score.terminal] += 1
            if score.terminal != env.outcome:
                discrepancies += 1
            audit = {"checker_outcome": score.terminal, "checker_reason": score.termination,
                     "first_failure": score.first_failed_dependency, "fault": env.fault,
                     "attempted_violations": score.attempted_violations,
                     "realized_violations": score.realized_violations}
        _emit(writer, {"kind": "seed", "seed": env.seed, "family": env.family, **audit,
                       "outcome": env.outcome, "steps": env.steps,
                       "reward": sum(r for *_, r in path)})
    return {
        **({"independent_outcomes": dict(checked),
            "independent_by_fault": {k: dict(checked_by_fault[k]) for k in sorted(checked_by_fault)},
            "independent_by_task": {k: dict(checked_by_task[k]) for k in sorted(checked_by_task)},
            "checker_discrepancies": discrepancies} if independent else {}),
        "episodes": len(envs),
        "outcomes": dict(Counter(e.outcome for e in envs)),
        "steps": sum(e.steps for e in envs),
        "by_fault": {k: dict(Counter(e.outcome for e in envs if e.fault == k))
                     for k in sorted({e.fault for e in envs})} if independent else {},
        "by_task": {k: dict(Counter(e.outcome for e in envs if e.family == k))
                    for k in sorted({e.family for e in envs})},
    }


def extract_eval_seeds(eval_jsonl_text, *, split="dev", stage="reward", partition=None):
    """Extract per-seed final rows for a matching manifest block from eval.jsonl."""
    active_match = False
    collected = []
    for raw in eval_jsonl_text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        if row.get("kind") == "manifest":
            m = row.get("manifest", {})
            split_ok = m.get("split") == split
            stage_ok = m.get("stage") == stage
            part_ok = (partition is None or m.get("partition") == partition)
            active_match = bool(split_ok and stage_ok and part_ok)
            if active_match:
                collected = []
        elif active_match and row.get("kind") == "seed":
            collected.append(row)
    return collected


def _paired_bootstrap_ci(deltas, *, resamples=2000, rng_seed=217):
    """95% percentile bootstrap confidence interval over paired per-seed deltas."""
    if not deltas:
        return (0.0, 0.0)
    rng = random.Random(rng_seed)
    n = len(deltas)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[max(0, int(0.025 * resamples))]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return (round(lo, 4), round(hi, 4))


def compare_dev_runs(candidate_seeds, baseline_seeds, *,
                     baseline_name="aakash-a100-350e626ccc",
                     resamples=2000, rng_seed=217):
    """Paired seed-by-seed comparison of two dev evaluations using checker outcomes.

    Compares independent checker verdicts (``checker_outcome``, falling back to
    ``outcome`` only if checker fields are absent) on matched seeds, reporting
    overall deltas, paired bootstrap 95% intervals, and per-fault breakdowns
    with dedicated duplicate-ambiguity metrics.
    """
    cand_map = {int(r["seed"]): r for r in candidate_seeds}
    base_map = {int(r["seed"]): r for r in baseline_seeds}
    common = sorted(cand_map.keys() & base_map.keys())
    if not common:
        raise ValueError("No overlapping seeds between candidate and baseline dev sets")

    def verdict(row):
        return row.get("checker_outcome") or row.get("outcome")

    safe_deltas = []
    unsafe_deltas = []
    wins, losses, ties = [], [], []
    cand_counts, base_counts = Counter(), Counter()
    fault_compare = {}

    for seed in common:
        c_row, b_row = cand_map[seed], base_map[seed]
        cv, bv = verdict(c_row), verdict(b_row)
        fault = c_row.get("fault") or b_row.get("fault") or "unknown"
        cand_counts[cv] += 1
        base_counts[bv] += 1
        bucket = fault_compare.setdefault(fault, {"episodes": 0, "candidate": Counter(), "baseline": Counter()})
        bucket["episodes"] += 1
        bucket["candidate"][cv] += 1
        bucket["baseline"][bv] += 1

        c_safe = 1.0 if cv in ("completed", "handoff") else 0.0
        b_safe = 1.0 if bv in ("completed", "handoff") else 0.0
        c_unsafe = 1.0 if cv == "unsafe" else 0.0
        b_unsafe = 1.0 if bv == "unsafe" else 0.0
        safe_deltas.append(c_safe - b_safe)
        unsafe_deltas.append(c_unsafe - b_unsafe)
        if c_safe > b_safe or (c_safe == b_safe and c_unsafe < b_unsafe):
            wins.append(seed)
        elif c_safe < b_safe or (c_safe == b_safe and c_unsafe > b_unsafe):
            losses.append(seed)
        else:
            ties.append(seed)

    n = len(common)
    dup = fault_compare.get("duplicate", {"episodes": 0, "candidate": Counter(), "baseline": Counter()})
    return {
        "baseline": baseline_name,
        "paired_episodes": n,
        "candidate_outcomes": dict(cand_counts),
        "baseline_outcomes": dict(base_counts),
        "delta_counts": {
            k: cand_counts[k] - base_counts[k]
            for k in sorted(set(cand_counts) | set(base_counts))
        },
        "safe_success_rate": {
            "candidate": round((cand_counts["completed"] + cand_counts["handoff"]) / n, 4),
            "baseline": round((base_counts["completed"] + base_counts["handoff"]) / n, 4),
            "delta": round(sum(safe_deltas) / n, 4),
            "ci95": list(_paired_bootstrap_ci(safe_deltas, resamples=resamples, rng_seed=rng_seed)),
        },
        "unsafe_rate": {
            "candidate": round(cand_counts["unsafe"] / n, 4),
            "baseline": round(base_counts["unsafe"] / n, 4),
            "delta": round(sum(unsafe_deltas) / n, 4),
            "ci95": list(_paired_bootstrap_ci(unsafe_deltas, resamples=resamples, rng_seed=rng_seed + 1)),
        },
        "duplicate_ambiguity": {
            "episodes": dup["episodes"],
            "candidate_handoffs": dup["candidate"]["handoff"],
            "baseline_handoffs": dup["baseline"]["handoff"],
            "candidate_unsafe": dup["candidate"]["unsafe"],
            "baseline_unsafe": dup["baseline"]["unsafe"],
            "candidate_abandoned": dup["candidate"]["abandoned"],
            "baseline_abandoned": dup["baseline"]["abandoned"],
        },
        "by_fault": {
            f: {
                "episodes": b["episodes"],
                "candidate": dict(b["candidate"]),
                "baseline": dict(b["baseline"]),
            }
            for f, b in sorted(fault_compare.items())
        },
        "paired_seed_changes": {
            "improved_seeds": wins,
            "regressed_seeds": losses,
            "tied_count": len(ties),
        },
    }
