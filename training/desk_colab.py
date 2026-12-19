"""Desk training with optional A100-only smoke and full pipeline."""
import argparse
from hashlib import sha256
import importlib.util
import json
import re
from pathlib import Path
import subprocess
import threading
import time
import zipfile
from training import owl_colab as cli
from training.desk_env import Desktop, LETTERS
from training.desk_collect import TASK_SCHEMA, action_schema
from training.desk_eval import extract_eval_seeds
from training.desk_objective import TIME_PENALTY_V1
from training.desk_replay import SIMULATOR_FILES, combined_digest

DEFAULT_BASELINE = "aakash-a100-350e626ccc"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Files uploaded to /content for a training run.  desk_worker.py keeps its own
# explicit copy of this list (it runs standalone in the Colab kernel); the
# factor tests assert the two lists stay identical and cover the import closure.
BUNDLE = ("desk_train.py", "desk_env.py", "desk_tasks.py", "desk_state.py",
          "desk_render.py", "desk_score.py", "desk_eval.py", "desk_collect.py", "desk_policy.py",
          "desk_objective.py", "desk_replay.py", "desk_shadow.py", "turns.json", "requirements.txt")
ROOT_BUNDLE = ("decision.py", "promotion_gates.py")  # shared versioned records & gates at repo root
ACTION_SCHEMA = action_schema(LETTERS)


def bundle_files():
    """Name -> bytes for every file uploaded to /content."""
    files = {n: (HERE/n).read_bytes() for n in BUNDLE}
    files.update({n: (ROOT/n).read_bytes() for n in ROOT_BUNDLE})
    return files


def simulator_revision(files):
    """Combined digest of the bundled simulator sources (replay eligibility)."""
    return combined_digest({n: files[n] for n in SIMULATOR_FILES if n in files})


def backup(name, folder, finish, remote="/content"):
    while not finish.wait(60):
        try:
            partial = folder/"partial.zip"
            if cli.call(name,"download",f"{remote}/output.zip",partial,capture=True,timeout=120).returncode:
                continue
            with zipfile.ZipFile(partial) as archive:
                if archive.testzip():
                    continue
                update = json.loads(archive.read("metrics.json"))["updates"][-1]
            partial.replace(folder/"checkpoint.zip")
            print("Backed up",update,flush=True)
        except (ValueError,OSError,zipfile.BadZipFile,subprocess.SubprocessError,KeyError) as exc:
            print("Backup retry",type(exc).__name__,flush=True)


def previous_round(run,digest,files,output_root=None):
    """Validate a prior run and return its adapter plus replay parent files.

    Rejects dataset, task-schema and action-schema mismatch: old action labels
    are never reinterpreted under a changed schema.  When the simulator
    revision changed, the replay pool is explicitly remapped — seeds collected
    under a different environment revision are cleared, never silently reused.
    """
    if not re.fullmatch(r"aakash-(?:l4|a100)-[a-f0-9]{10}",run):
        raise ValueError("Expected an A100 or L4 session name.")
    folder = (Path(output_root) if output_root else HERE/"output")/run
    bundle = folder/"output.zip"
    if not bundle.is_file():
        bundle = folder/"checkpoint.zip"
    with zipfile.ZipFile(bundle) as z:
        metrics = json.loads(z.read("metrics.json"))
        if metrics["dataset"]!=digest or metrics["updates"][-1]["stage"]!="reward":
            raise ValueError("Expected a reward checkpoint from this corpus.")
        if (metrics.get("task_schema"),metrics.get("action_schema"))!=(TASK_SCHEMA,ACTION_SCHEMA):
            raise ValueError(f"Parent schema {metrics.get('task_schema')!r}/"
                             f"{metrics.get('action_schema')!r} does not match current "
                             f"{TASK_SCHEMA}/{ACTION_SCHEMA}; refusing to continue.")
        seeds = json.loads(z.read("replay.json"))
        if not isinstance(seeds,list) or len(seeds)>512 or any(
                type(i)!=int or not 0<=i<2**31 for i in seeds):
            raise ValueError("Invalid replay list")
        revision = simulator_revision(files)
        remapped = (metrics.get("simulator") or metrics.get("environment"))!=revision
        if remapped:
            # Explicit remap: replay seeds never cross simulator revisions.
            print("Simulator revision changed; clearing the replay pool.",flush=True)
            seeds = []
        return {"parent.safetensors":z.read("reward/adapter_model.safetensors"),
                "parent.json":json.dumps(dict(run=run,seeds=seeds,base=metrics["base"],
                                              revision=metrics["revision"],
                                              task_schema=TASK_SCHEMA,
                                              action_schema=ACTION_SCHEMA,
                                              simulator=revision,
                                              replay_remapped=remapped)).encode()}


def build_experiment_v2_payload(*, baseline=DEFAULT_BASELINE, fresh_test_offset=1000,
                                fresh_test_size=128, duplicate_ratio=0.35,
                                decoy_ratio=0.10, time_weight=TIME_PENALTY_V1,
                                seed=217, output_root=None):
    """Build experiment.json (and optional baseline_dev.json) for Experiment 2."""
    if fresh_test_offset < 128:
        raise ValueError("fresh_test_offset must be >= 128 to stay disjoint from historical test 0..127")
    if fresh_test_size < 16:
        raise ValueError("fresh_test_size must be >= 16")
    extra_files = {}
    exp_cfg = {
        "name": "experiment-v2-ambiguity-reward-v1",
        "reward_mode": "v1",
        "replay_mode": "stratified",
        "per_episode_loss": True,
        "curriculum": True,
        "duplicate_ratio": float(duplicate_ratio),
        "decoy_browser_ratio": float(decoy_ratio),
        "time_weight": float(time_weight),
        "fresh_test_offset": int(fresh_test_offset),
        "fresh_test_size": int(fresh_test_size),
        "run_regression_test": True,
        "seed": int(seed),
        "baseline": baseline or "",
    }
    extra_files["experiment.json"] = json.dumps(exp_cfg, indent=2).encode("utf8")
    if baseline:
        root = Path(output_root) if output_root else HERE / "output"
        eval_file = root / baseline / "eval.jsonl"
        if not eval_file.is_file():
            bundle = root / baseline / "output.zip"
            if not bundle.is_file():
                raise FileNotFoundError(f"Saved baseline not found: {root / baseline}")
            with zipfile.ZipFile(bundle) as z:
                raw_eval = z.read("eval.jsonl").decode("utf8")
        else:
            raw_eval = eval_file.read_text(encoding="utf8")
        dev_seeds = extract_eval_seeds(raw_eval, split="dev", stage="reward")
        if len(dev_seeds) != 64:
            raise ValueError(f"Expected 64 reward dev seeds in baseline {baseline}, got {len(dev_seeds)}")
        extra_files["baseline_dev.json"] = json.dumps(
            {"baseline": baseline, "seeds": dev_seeds}, indent=2).encode("utf8")
    return exp_cfg, extra_files


def check_smoke(report):
    checks = [u["consistency"] for u in report["updates"] if u["stage"] == "reward"]
    if (not report["complete"] or not report["smoke"] or len(checks) != 16
            or not all(c["checked"] > 0 and 0 <= c["max_divergence"] < 0.01 for c in checks)):
        raise RuntimeError("Smoke consistency gate failed. Full training skipped.")
    print("Smoke passed. Maximum divergence", max(c["max_divergence"] for c in checks), flush=True)


COOLDOWN = 15 * 60


def gpu_order(help_text):
    """Only send accelerator names explicitly advertised by this CLI."""
    variants = {int(size): token for token, size in re.findall(
        r"\b(A100[-_]?(80|40)G(?:B)?)\b", help_text, re.I)}
    order = [variants[size] for size in (80, 40) if size in variants]
    if not order or (40 not in variants and re.search(r"\bA100\b(?!-)", help_text, re.I)):
        order.append("A100")
    return (*order, "L4")


def available_gpus():
    result = subprocess.run([str(cli.CLI), "help", "new"], capture_output=True,
                            text=True, encoding="utf8", errors="replace", timeout=60, check=True)
    order = gpu_order(result.stdout)
    if order == ("A100", "L4"):
        print("Colab assigns A100 capacity automatically (80 or 40 GB).", flush=True)
    return order


def launch(start=False,rounds=24,parent=None,*,smoke=False,a100_pipeline=False,
           smoke_pipeline=False,interval=COOLDOWN,
           experiment_v2=False,baseline=DEFAULT_BASELINE,fresh_test_offset=1000,
           fresh_test_size=128,duplicate_ratio=0.35,decoy_ratio=0.10,
           time_weight=TIME_PENALTY_V1,seed=217):
    if (a100_pipeline or smoke_pipeline) and (smoke or parent):
        raise ValueError("Use --a100-pipeline alone for fresh smoke and full runs.")
    if a100_pipeline and smoke_pipeline:
        raise ValueError("Choose either a100_pipeline or smoke_pipeline, not both.")
    if experiment_v2 and parent:
        raise ValueError("Experiment 2 trains a fresh controlled run rather than extending --parent.")
    files = bundle_files()
    if experiment_v2:
        exp_cfg, exp_files = build_experiment_v2_payload(
            baseline=baseline, fresh_test_offset=fresh_test_offset,
            fresh_test_size=fresh_test_size, duplicate_ratio=duplicate_ratio,
            decoy_ratio=decoy_ratio, time_weight=time_weight, seed=seed)
        files.update(exp_files)
        print(f"Experiment 2 profile: reward_mode={exp_cfg['reward_mode']}, "
              f"replay_mode={exp_cfg['replay_mode']}, per_episode_loss={exp_cfg['per_episode_loss']}, "
              f"duplicate_ratio={exp_cfg['duplicate_ratio']}, decoy_ratio={exp_cfg['decoy_browser_ratio']}, "
              f"baseline={baseline or 'none'}, "
              f"fresh_test={fresh_test_offset}..{fresh_test_offset + fresh_test_size - 1}",
              flush=True)
    if smoke:
        files["smoke.flag"] = b"1"
        print("Smoke profile: 8 warm updates (fresh only), 16 reward updates, dev only.")
    worker = HERE/"desk_worker.py"
    for name,src in {**files,worker.name:worker.read_bytes()}.items():
        if name.endswith(".py"):
            compile(src,name,"exec")
    from training.desk_score import audit_actions, score_episode_v1
    has_pil = importlib.util.find_spec("PIL") is not None
    for s in range(128):
        env = Desktop(s)
        actions = []
        while not env.outcome:
            if has_pil:
                env.view()
            actions.append(env.expert())
            env.step(actions[-1])
        audit = audit_actions(Desktop(s), actions)
        if env.outcome not in ("completed", "handoff") or audit.terminal != env.outcome:
            raise RuntimeError(f"Checker disagreement for seed {s}: {audit.termination}")
        if experiment_v2:
            v1_rewards, v1_score = score_episode_v1(Desktop(s), actions, time_weight=time_weight)
            if v1_score.terminal != env.outcome or len(v1_rewards) != len(actions):
                raise RuntimeError(f"Reward v1 disagreement for train seed {s}")
    if experiment_v2:
        for s in range(fresh_test_offset, fresh_test_offset + fresh_test_size):
            env = Desktop(s, "test")
            actions = []
            while not env.outcome:
                actions.append(env.expert())
                env.step(actions[-1])
            audit = audit_actions(Desktop(s, "test"), actions)
            if env.outcome not in ("completed", "handoff") or audit.terminal != env.outcome:
                raise RuntimeError(f"Fresh held-out checker disagreement for test seed {s}")
        print(f"Validated {fresh_test_size} fresh held-out test episodes "
              f"(seeds {fresh_test_offset}..{fresh_test_offset + fresh_test_size - 1}).",
              flush=True)
    digest = sha256(files["turns.json"]).hexdigest()
    if parent:
        files.update(previous_round(parent,digest,files))
        print("Continuing reward practice from",parent,flush=True)
    print("Validated 128 synthetic episodes. Corpus",digest,flush=True)
    if not start:
        return
    if a100_pipeline:
        name,gpu = cli.acquire(0,interval,gpus=("A100",),per_attempt=True)
    else:
        order = available_gpus()
        print(" -> ".join(order), f"with {interval}s between requests", flush=True)
        name,gpu = cli.acquire(rounds,interval,gpus=order,per_attempt=True)
    folder = HERE/"output"/name
    try:
        folder.mkdir(parents=True)
        if a100_pipeline or smoke_pipeline:
            report = run_phase(name,gpu,folder/"smoke",{**files,"smoke.flag":b"1"},digest)
            check_smoke(report)
        run_phase(name,gpu,folder,files,digest)
    finally:
        cli.stop(name)


def download_result(name,remote,folder):
    partial = folder/"result.partial"
    for attempt in range(3):
        try:
            cli.call(name,"download",f"{remote}/output.zip",partial)
            with zipfile.ZipFile(partial) as archive:
                if archive.testzip():
                    raise zipfile.BadZipFile("Invalid output checksum")
            partial.replace(folder/"output.zip")
            return
        except (OSError, subprocess.SubprocessError, zipfile.BadZipFile):
            if attempt == 2:
                raise
            time.sleep(10)


def run_phase(name,gpu,folder,files,digest):
    worker = HERE/"desk_worker.py"
    smoke = "smoke.flag" in files
    remote = "/content/smoke" if smoke else "/content"
    print("Starting", "smoke" if smoke else "full", folder, flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(folder/"desk.zip","w") as z:
        for filename,data in files.items():
            z.writestr(filename,data)
        z.writestr("gpu.txt",gpu)
    cli.call(name,"upload",folder/"desk.zip","/content/desk.zip")
    finished = threading.Event()
    sync = threading.Thread(target=backup,args=(name,folder,finished,remote),daemon=True)
    sync.start()
    try:
        cli.call(name,"exec","--timeout","0","-f",worker,timeout=10800)
    finally:
        finished.set()
        sync.join()
        try:
            cli.call(name,"download",f"{remote}/train.log",folder/"train.log",capture=True)
        finally:
            download_result(name,remote,folder)
    with zipfile.ZipFile(folder/"output.zip") as archive:
        report = json.loads(archive.read("metrics.json"))
        if (archive.testzip() or not report["complete"] or report["dataset"]!=digest
                or gpu not in report["gpu"]
                or report.get("smoke") != smoke
                or report.get("simulator") != simulator_revision(files)
                or (report.get("task_schema"),report.get("action_schema"))
                   !=(TASK_SCHEMA,ACTION_SCHEMA)):
            if (folder/"train.log").is_file():
                print("--- Remote train.log tail ---\n"
                      + (folder/"train.log").read_text(encoding="utf8", errors="replace")[-3000:],
                      flush=True)
            raise RuntimeError("Incomplete or mismatched result")
        names = archive.namelist()
        for filename in ("metrics.json","gpu.csv","trajectories.jsonl","replay.json",
                         "replay_strata.json","experiment.json","baseline_comparison.json",
                         "shadow_workflows.json",
                         "manifest.json","desk_eval.py","eval.jsonl","desk_score.py"):
            if filename in names:
                (folder/filename).write_bytes(archive.read(filename))
        print("Verified",folder,report.get("reward_test",report["reward_dev"]),flush=True)
        if "baseline_comparison" in report:
            print("Dev vs baseline:", json.dumps(report["baseline_comparison"], indent=2), flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a100-pipeline",action="store_true",
                        help="Retry A100 indefinitely, smoke then full on one VM. Requires --start.")
    parser.add_argument("--experiment-v2",action="store_true",
                        help="Controlled Experiment 2: duplicate-ambiguity curriculum, Reward v1, "
                             "stratified failure replay, dev baseline comparison, and fresh held-out test.")
    parser.add_argument("--baseline",default=DEFAULT_BASELINE,
                        help="Saved baseline session in training/output/ for paired dev comparison "
                             "(pass '' to skip).")
    parser.add_argument("--fresh-test-offset",type=int,default=1000,
                        help="Starting seed for the fresh held-out test split (default 1000).")
    parser.add_argument("--fresh-test-size",type=int,default=128,
                        help="Episode count for the fresh held-out test split (default 128).")
    parser.add_argument("--duplicate-ratio",type=float,default=0.35,
                        help="Warm-up curriculum share targeting duplicate-target ambiguity.")
    parser.add_argument("--decoy-ratio",type=float,default=0.10,
                        help="Warm-up curriculum share targeting Loading... pinned browser with decoy.")
    parser.add_argument("--no-time-penalty",action="store_true",
                        help="Ablate the 0.01/tick elapsed-time penalty in Reward v1.")
    parser.add_argument("--seed",type=int,default=217,help="Training RNG seed (default 217).")
    parser.add_argument("--start",action="store_true")
    parser.add_argument("--rounds",type=int,choices=range(1,101),default=24)
    parser.add_argument("--parent",help="Prior reward run. Reuse its adapter and difficult training seeds.")
    parser.add_argument("--smoke",action="store_true",help="Short dev-only profile. Still requires --start to allocate.")
    args = parser.parse_args()
    launch(args.start,args.rounds,args.parent,smoke=args.smoke,a100_pipeline=args.a100_pipeline,
           experiment_v2=args.experiment_v2,baseline=args.baseline,
           fresh_test_offset=args.fresh_test_offset,fresh_test_size=args.fresh_test_size,
           duplicate_ratio=args.duplicate_ratio,decoy_ratio=args.decoy_ratio,
           time_weight=0.0 if args.no_time_penalty else TIME_PENALTY_V1,
           seed=args.seed)
