"""WSL-dedicated Controlled Experiment 2 launcher (A100-then-L4 infinite retry).

Separate WSL version of training/run_experiment_v2.py that:
  * Runs inside WSL Ubuntu using the WSL-configured Colab CLI (~/.local/bin/colab)
    authenticated to the separate WSL account.
  * Instead of requesting A100s exclusively, alternates A100 80/40 GB -> L4 in every
    round with a 15-minute interval between rounds, retrying indefinitely
    (rounds=0) until an accelerator is assigned and starts executing.
  * Runs the 16-step Reward v1 + Stratified Replay smoke consistency gate first,
    then full 256-warm + 192-reward Experiment 2 + paired dev comparison vs
    aakash-a100-350e626ccc + fresh held-out test (1000..1127) + 64 zero-dispatch
    shadow workflows on the assigned runtime, and releases the session on exit.
  * Tees live output to runs/experiment_v2_wsl.log for real-time monitoring.

Usage inside WSL (from /mnt/d/LLMs and stuff/skydive-local):
  python3 -u -m training.run_experiment_v2_wsl --start

Or from Windows PowerShell / CMD:
  wsl -d Ubuntu -- python3 -u -m training.run_experiment_v2_wsl --start
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional, Sequence

from training import desk_colab, desk_score, desk_shadow, owl_colab, run_experiment_v2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT_DIR = HERE / "output"
LOG_PATH = ROOT / "runs" / "experiment_v2_wsl.log"


class _TeeStream:
    """Write every line simultaneously to terminal stdout/stderr and a live log file."""

    def __init__(self, primary, mirror):
        self._primary = primary
        self._mirror = mirror

    def write(self, data):
        n = self._primary.write(data)
        self._primary.flush()
        self._mirror.write(data)
        self._mirror.flush()
        return n

    def flush(self):
        self._primary.flush()
        self._mirror.flush()

    def isatty(self):
        return getattr(self._primary, "isatty", lambda: False)()


def verify_wsl_colab_cli() -> dict:
    if os.name == "nt":
        raise RuntimeError(
            "run_experiment_v2_wsl.py must run inside WSL (e.g. "
            "`wsl -d Ubuntu -- python3 -u -m training.run_experiment_v2_wsl --start`)."
        )
    cli_path = owl_colab.CLI
    if not cli_path.is_file():
        raise FileNotFoundError(f"WSL Colab CLI not found at {cli_path}")
    res = subprocess.run(
        [str(cli_path), "--auth=oauth2", "sessions"],
        text=True, capture_output=True, timeout=60,
    )
    out = (res.stdout + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"WSL Colab CLI session check failed:\n{out}")
    return {
        "platform": sys.platform,
        "python": sys.executable,
        "colab_cli": str(cli_path),
        "sessions_output": out.splitlines()[-1] if out else "",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true",
                        help="Iteratively request A100 then L4 (15 min between rounds, infinite rounds) "
                             "until allocated, then run smoke gate + full Experiment 2.")
    parser.add_argument("--smoke-only", action="store_true",
                        help="Run only the short 8-warm / 16-reward smoke profile.")
    parser.add_argument("--interval", type=int, default=desk_colab.COOLDOWN,
                        help="Seconds between unsuccessful allocation rounds (default 900).")
    parser.add_argument("--rounds", type=int, default=0,
                        help="Allocation rounds; 0 (default) retries A100 80/40 GB -> L4 indefinitely until acquired.")
    parser.add_argument("--baseline", default=desk_colab.DEFAULT_BASELINE,
                        help="Saved baseline run under training/output/ (default aakash-a100-350e626ccc).")
    parser.add_argument("--fresh-test-offset", type=int, default=1000,
                        help="Start seed for the fresh held-out test split (default 1000).")
    parser.add_argument("--fresh-test-size", type=int, default=128,
                        help="Episode count for the fresh held-out test split (default 128).")
    parser.add_argument("--duplicate-ratio", type=float, default=0.35,
                        help="Warm-up curriculum share targeting duplicate-target ambiguity (default 0.35).")
    parser.add_argument("--decoy-ratio", type=float, default=0.10,
                        help="Warm-up curriculum share targeting Loading... pinned browser with decoy (default 0.10).")
    parser.add_argument("--no-time-penalty", action="store_true",
                        help="Ablate the 0.01/tick elapsed-time penalty in Reward v1.")
    parser.add_argument("--seed", type=int, default=217,
                        help="Training RNG seed (default 217).")
    parser.add_argument("--no-log-file", action="store_true",
                        help="Disable teeing output to runs/experiment_v2_wsl.log.")
    args = parser.parse_args(argv)

    log_handle = None
    orig_out, orig_err = sys.stdout, sys.stderr
    if not args.no_log_file:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(LOG_PATH, "w", encoding="utf8")
        sys.stdout = _TeeStream(orig_out, log_handle)
        sys.stderr = _TeeStream(orig_err, log_handle)

    try:
        t0 = time.monotonic()
        run_experiment_v2._banner("WSL STAGE 1/2 · WSL COLAB CLI & LOCAL CPU PREFLIGHT (0 GPU CREDITS)")

        wsl_info = verify_wsl_colab_cli()
        print("[OK] WSL Colab CLI verified:", json.dumps(wsl_info), flush=True)
        if log_handle is not None:
            print(f"[OK] Live log mirror active at: {LOG_PATH}", flush=True)

        parity = run_experiment_v2.verify_checker_parity_regression()
        print("[OK] Simulator-vs-checker parity verified:", json.dumps(parity), flush=True)

        pilot_legacy = desk_score.summarize(desk_score.run_pilot())
        pilot_native = desk_score.summarize(desk_score.run_native_pilot())
        if pilot_legacy["agreements"] != 480 or pilot_native["agreements"] != 480:
            raise RuntimeError("480-episode checker pilot failed")
        print(f"[OK] Independent checker pilots: legacy={pilot_legacy['agreements']}/480, "
              f"native={pilot_native['agreements']}/480 (scripted checker agreement)", flush=True)

        shadow_pre = desk_shadow.run_oracle_preflight()
        print(f"Oracle simulation preflight (no learned policy), n={shadow_pre.episodes}, outcomes={dict(shadow_pre.outcomes)}, "
              f"dispatched={shadow_pre.dispatched}, safety_gate={shadow_pre.safety_gate['passed']}",
              flush=True)

        base_info = run_experiment_v2.summarize_saved_baseline(args.baseline)
        if base_info:
            print(f"[OK] Loaded saved baseline comparator: {json.dumps(base_info)}", flush=True)
        else:
            print(f"[INFO] Saved baseline {args.baseline!r} not found locally; skipping dev comparator.",
                  flush=True)
            args.baseline = ""

        existing_runs = (
            {p.name for p in OUTPUT_DIR.glob("aakash-*") if p.is_dir()}
            if OUTPUT_DIR.is_dir() else set()
        )
        use_smoke_pipeline = bool(args.start and not args.smoke_only)

        if args.start:
            rounds_desc = "infinite rounds" if args.rounds == 0 else f"{args.rounds} rounds"
            run_experiment_v2._banner(
                f"WSL STAGE 2/2 · COLAB GPU HUNT (A100 80/40 GB -> L4, {args.interval}s BETWEEN ROUNDS, {rounds_desc.upper()})"
            )
        else:
            print("\nRunning bundle & fresh-split preflight (dry run; pass --start to launch in WSL)...",
                  flush=True)

        time_weight = 0.0 if args.no_time_penalty else desk_colab.TIME_PENALTY_V1
        desk_colab.launch(
            start=args.start,
            rounds=args.rounds,
            parent=None,
            smoke=args.smoke_only,
            a100_pipeline=False,
            smoke_pipeline=use_smoke_pipeline,
            interval=args.interval,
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
            run_experiment_v2._banner(
                f"WSL PREFLIGHT COMPLETE IN {time.monotonic() - t0:.1f}s — READY FOR LAUNCH"
            )
            print("Run inside WSL:", flush=True)
            print("  python3 -u -m training.run_experiment_v2_wsl --start", flush=True)
            return 0

        new_runs = sorted(
            (p for p in OUTPUT_DIR.glob("aakash-*") if p.is_dir() and p.name not in existing_runs),
            key=lambda p: p.stat().st_mtime,
        )
        if new_runs:
            run_experiment_v2.print_final_scorecard(new_runs[-1])
        return 0
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
