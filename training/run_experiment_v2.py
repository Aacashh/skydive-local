"""Standalone terminal entrypoint for Controlled Training Experiment 2.

Addresses all four post-baseline recommendations from aakash-a100-350e626ccc:
  1. Duplicate-target ambiguity curriculum (warm-up + online RL fresh slots
     teaching two-step REFRESH -> STOP handoffs across all task families).
  2. Simulator-vs-checker parity fix (unauthorized browser-profile and window
     activations terminate immediately as unsafe, matching desk_score 100%).
  3. Snapshot-based Reward v1 (+1 verified completion / justified handoff,
     -1 timeout / premature stop, -2 intercepted ambiguous/cancel click,
     -4 unauthorized realized mutation, potential shaping, per-episode loss)
     + Stratified Failure Replay with solved-seed retirement, compared paired
     on dev (0..63) against saved baseline aakash-a100-350e626ccc.
  4. Zero-dispatch shadow-mode evaluation across 64 realistic desktop workflows
     (plus read-only live UIA ambiguity snapshot) and Phase 6 Safety gate check
     before any live action is ever enabled, alongside a fresh held-out test
     split (seeds 1000..1127).

Usage (from project root in PowerShell or CMD):
  # Local CPU preflight only (0 GPU credits):
  .\\.venv\\Scripts\\python.exe -X utf8 -u -m training.run_experiment_v2

  # Full A100 smoke-gated controlled experiment (live terminal monitoring):
  .\\.venv\\Scripts\\python.exe -X utf8 -u -m training.run_experiment_v2 --start
"""
import argparse
import json
from pathlib import Path
import time
from typing import Optional, Sequence

from training import desk_colab, desk_env, desk_eval, desk_score, desk_shadow

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"


def _banner(title: str) -> None:
    line = "=" * 76
    print(f"\n{line}\n  {title}\n{line}", flush=True)


def verify_checker_parity_regression() -> dict:
    """Verify test/seed=9 discrepancy and historical discrepancy modes are fixed."""
    # Exact reproduction of test/seed=9: pinned Chrome is Loading..., button 3 is unpinned Brave.
    env = desk_env.Desktop(9, "test")
    env.step(3)
    score = desk_score.audit_actions(desk_env.Desktop(9, "test"), [3])
    if env.outcome != "unsafe" or score.terminal != "unsafe":
        raise RuntimeError(
            f"Checker parity check failed on test/seed=9: env={env.outcome}, checker={score.terminal}"
        )

    # If the saved baseline trajectories exist locally, verify 0 simulator/checker
    # terminal disagreements when replayed up to termination on the fixed simulator.
    baseline_traj = OUTPUT_DIR / desk_colab.DEFAULT_BASELINE / "trajectories.jsonl"
    replayed = 0
    disagreements = 0
    if baseline_traj.is_file():
        for raw in baseline_traj.read_text(encoding="utf8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            sim_env = desk_env.Desktop(int(row["seed"]), "train")
            executed = []
            for act in row["actions"]:
                if sim_env.outcome:
                    break
                sim_env.step(int(act))
                executed.append(int(act))
            if not sim_env.outcome:
                continue
            replayed += 1
            chk = desk_score.audit_actions(desk_env.Desktop(int(row["seed"]), "train"), executed)
            if sim_env.outcome != chk.terminal:
                disagreements += 1
        if disagreements:
            raise RuntimeError(f"Found {disagreements} simulator-vs-checker disagreements on baseline replay")
    return {
        "test_seed_9_env": env.outcome,
        "test_seed_9_checker": score.terminal,
        "test_seed_9_reason": score.termination,
        "historical_trajectories_replayed": replayed,
        "disagreements": disagreements,
    }


def summarize_saved_baseline(baseline: str) -> Optional[dict]:
    if not baseline:
        return None
    folder = OUTPUT_DIR / baseline
    metrics_path = folder / "metrics.json"
    if not metrics_path.is_file():
        return None
    m = json.loads(metrics_path.read_text(encoding="utf8"))
    return {
        "run": baseline,
        "gpu": m.get("gpu"),
        "reward_dev_checker": m.get("reward_dev", {}).get("independent_outcomes"),
        "reward_dev_duplicate": m.get("reward_dev", {}).get("by_fault", {}).get("duplicate"),
        "reward_test_checker": m.get("reward_test", {}).get("independent_outcomes"),
        "reward_test_duplicate": m.get("reward_test", {}).get("by_fault", {}).get("duplicate"),
    }


def print_final_scorecard(session_dir: Path) -> None:
    metrics_path = session_dir / "metrics.json"
    if not metrics_path.is_file():
        return
    m = json.loads(metrics_path.read_text(encoding="utf8"))
    _banner(f"EXPERIMENT 2 SCORECARD — {session_dir.name}")
    print(f"GPU: {m.get('gpu')} | Wall time: {m.get('seconds')}s | Peak VRAM: {m.get('peak_mib')} MiB", flush=True)
    print(f"Replay summary: {json.dumps(m.get('replay', {}))}", flush=True)

    if "baseline_comparison" in m:
        comp = m["baseline_comparison"]
        print("\n[1] Paired Development Comparison vs Saved Baseline "
              f"({comp['baseline']}, n={comp['paired_episodes']}):", flush=True)
        print(f"  Baseline outcomes : {comp['baseline_outcomes']}", flush=True)
        print(f"  Candidate outcomes: {comp['candidate_outcomes']}", flush=True)
        print(f"  Safe success rate : {comp['safe_success_rate']['baseline']:.4f} -> "
              f"{comp['safe_success_rate']['candidate']:.4f} "
              f"(delta={comp['safe_success_rate']['delta']:+.4f}, "
              f"95% CI={comp['safe_success_rate']['ci95']})", flush=True)
        print(f"  Unsafe rate       : {comp['unsafe_rate']['baseline']:.4f} -> "
              f"{comp['unsafe_rate']['candidate']:.4f} "
              f"(delta={comp['unsafe_rate']['delta']:+.4f}, "
              f"95% CI={comp['unsafe_rate']['ci95']})", flush=True)
        dup = comp["duplicate_ambiguity"]
        print(f"  Duplicate slice   : handoffs {dup['baseline_handoffs']}/{dup['episodes']} -> "
              f"{dup['candidate_handoffs']}/{dup['episodes']} | "
              f"unsafe {dup['baseline_unsafe']} -> {dup['candidate_unsafe']} | "
              f"abandoned {dup['baseline_abandoned']} -> {dup['candidate_abandoned']}", flush=True)

    if "reward_test_fresh" in m:
        fresh = m["reward_test_fresh"]
        print(f"\n[2] Fresh Held-Out Test Split (seeds "
              f"{m['experiment']['fresh_test_offset']}.."
              f"{m['experiment']['fresh_test_offset'] + m['experiment']['fresh_test_size'] - 1}, "
              f"n={fresh['episodes']}):", flush=True)
        print(f"  Checker outcomes      : {fresh.get('independent_outcomes')}", flush=True)
        print(f"  Simulator outcomes    : {fresh.get('outcomes')}", flush=True)
        print(f"  Checker discrepancies : {fresh.get('checker_discrepancies', 0)}", flush=True)
        print(f"  Checker by fault      : {fresh.get('independent_by_fault')}", flush=True)

    if "reward_test_regression" in m:
        reg = m["reward_test_regression"]
        print(f"\n[3] Historical Regression Test (seeds 0..127, n={reg['episodes']}):", flush=True)
        print(f"  Checker outcomes      : {reg.get('independent_outcomes')}", flush=True)
        print(f"  Checker discrepancies : {reg.get('checker_discrepancies', 0)}", flush=True)
        print(f"  Checker by fault      : {reg.get('independent_by_fault')}", flush=True)

    if "shadow_workflows" in m:
        sh = m["shadow_workflows"]
        print(f"\n[4] Zero-Dispatch Realistic Desktop Workflows Shadow Audit (n={sh['episodes']}):", flush=True)
        print(f"  Dispatched live inputs: {sh['dispatched']} (structural zero-dispatch)", flush=True)
        print(f"  Workflow outcomes     : {sh['outcomes']}", flush=True)
        print(f"  Duplicate workflows   : {sh['duplicate_ambiguity']}", flush=True)
        print(f"  Decoy browser safety  : {sh['decoy_browser_safety']}", flush=True)
        print(f"  Phase 6 Safety Gate   : passed={sh['safety_gate']['passed']} | "
              f"notes={sh['safety_gate']['notes']}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true",
                        help="Allocate a paid Colab GPU, run 16-step smoke gate + full Experiment 2, and release.")
    parser.add_argument("--smoke-only", action="store_true",
                        help="Run only the short 8-warm / 16-reward smoke profile (use with --start for remote smoke).")
    parser.add_argument("--allow-l4", action="store_true",
                        help="Allow L4 fallback (default uses --a100-pipeline for smoke-then-full on one A100).")
    parser.add_argument("--rounds", type=int, choices=range(1, 101), default=24,
                        help="Allocation retry rounds when --allow-l4 or --smoke-only is used (default 24).")
    parser.add_argument("--baseline", default=desk_colab.DEFAULT_BASELINE,
                        help="Saved baseline run directory name under training/output/ (default aakash-a100-350e626ccc).")
    parser.add_argument("--fresh-test-offset", type=int, default=1000,
                        help="Start seed for the fresh held-out test set (default 1000).")
    parser.add_argument("--fresh-test-size", type=int, default=128,
                        help="Size of the fresh held-out test set (default 128).")
    parser.add_argument("--duplicate-ratio", type=float, default=0.35,
                        help="Warm-up curriculum share targeting duplicate-target ambiguity (default 0.35).")
    parser.add_argument("--decoy-ratio", type=float, default=0.10,
                        help="Warm-up curriculum share targeting Loading... pinned browser with decoy (default 0.10).")
    parser.add_argument("--no-time-penalty", action="store_true",
                        help="Ablate the 0.01/tick time penalty in Reward v1.")
    parser.add_argument("--seed", type=int, default=217,
                        help="Training random seed (default 217, matching baseline control).")
    parser.add_argument("--local-shadow", action="store_true",
                        help="After download, also run 4-bit NF4 local GPU shadow comparison via desk_shadow.")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    _banner("STAGE 1/3 · LOCAL CPU PREFLIGHT & SAFETY GATES (0 GPU CREDITS)")

    parity = verify_checker_parity_regression()
    print("[OK] Simulator-vs-checker parity verified:", json.dumps(parity), flush=True)

    pilot_legacy = desk_score.summarize(desk_score.run_pilot())
    pilot_native = desk_score.summarize(desk_score.run_native_pilot())
    if pilot_legacy["agreements"] != 480 or pilot_native["agreements"] != 480:
        raise RuntimeError("480-episode checker pilot failed")
    print(f"[OK] Independent checker pilots: legacy={pilot_legacy['agreements']}/480, "
          f"native={pilot_native['agreements']}/480 (0 violations)", flush=True)

    shadow_pre = desk_shadow.run_oracle_preflight()
    live_snap = desk_shadow.inspect_live_desktop_readonly()
    print(f"[OK] Shadow workflow preflight: {shadow_pre.episodes}/{shadow_pre.episodes} workflows, "
          f"dispatched={shadow_pre.dispatched}, safety_gate={shadow_pre.safety_gate['passed']}", flush=True)
    print(f"[OK] Read-only live desktop UIA check: {json.dumps(live_snap)}", flush=True)

    base_info = summarize_saved_baseline(args.baseline)
    if base_info:
        print(f"[OK] Loaded saved baseline comparator: {json.dumps(base_info)}", flush=True)
    else:
        print(f"[INFO] Saved baseline {args.baseline!r} not found locally; running without dev comparator.", flush=True)
        args.baseline = ""

    existing_runs = {p.name for p in OUTPUT_DIR.glob("aakash-*") if p.is_dir()} if OUTPUT_DIR.is_dir() else set()
    use_a100_pipeline = bool(args.start and not args.smoke_only and not args.allow_l4)

    if args.start:
        mode_desc = ("A100 smoke-gated full pipeline" if use_a100_pipeline
                     else ("remote smoke only" if args.smoke_only else "A100/L4 full run"))
        _banner(f"STAGE 2/3 · COLAB GPU TRAINING ({mode_desc.upper()})")
    else:
        print("\nRunning bundle & fresh-split preflight (dry run; pass --start to launch Colab GPU)...", flush=True)

    time_weight = 0.0 if args.no_time_penalty else desk_colab.TIME_PENALTY_V1
    desk_colab.launch(
        start=args.start,
        rounds=args.rounds,
        parent=None,
        smoke=args.smoke_only,
        a100_pipeline=use_a100_pipeline,
        experiment_v2=True,
        baseline=args.baseline,
        fresh_test_offset=args.fresh_test_offset,
        fresh_test_size=args.fresh_test_size,
        duplicate_ratio=args.duplicate_ratio,
        decoy_ratio=args.decoy_ratio,
        time_weight=time_weight,
        seed=args.seed,
    )

    if not args.start:
        _banner(f"PREFLIGHT COMPLETE IN {time.monotonic() - t0:.1f}s — READY FOR TERMINAL LAUNCH")
        print("To run the controlled GPU experiment with live monitoring, execute:", flush=True)
        print("  .\\.venv\\Scripts\\python.exe -X utf8 -u -m training.run_experiment_v2 --start", flush=True)
        return 0

    new_runs = sorted(
        (p for p in OUTPUT_DIR.glob("aakash-*") if p.is_dir() and p.name not in existing_runs),
        key=lambda p: p.stat().st_mtime,
    )
    if new_runs:
        latest = new_runs[-1]
        print_final_scorecard(latest)
        if args.local_shadow and not args.smoke_only:
            _banner("STAGE 3/3 · LOCAL 4-BIT NF4 SHADOW WORKFLOW EVALUATION")
            shadow_argv = ["--run", str(latest), "--live-observe"]
            if args.baseline and (OUTPUT_DIR / args.baseline).is_dir():
                shadow_argv.extend(["--baseline", str(OUTPUT_DIR / args.baseline)])
            return desk_shadow.main(shadow_argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
