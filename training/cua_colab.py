"""Windows Colab A100 one-minute auto-allocator and verified local checkpoint saver.

Features:
- Uses native Windows Colab CLI (`~/.local/bin/colab.exe --auth=oauth2`) or optional WSL CLI.
- Auto-discovers A100 tiers from `colab help new` (`A100-80GB` -> `A100-40GB` -> `A100`)
  and stays strictly A100-only unless `--allow-l4` is passed.
- Polls for A100 allocation every 60 seconds (unlimited rounds by default) with
  single-instance `runner.lock` protection and clean transient vs fatal error classification.
- Streams full resumable checkpoints (adapter + visual_merger + optimizer + scheduler +
  RNG + cursor + metrics) locally to `training/output/<run_id>/checkpoints/` inside this
  script itself, verifying SHA-256 + zip integrity + `os.fsync()` before atomic replace.
- Automatically recovers from Colab disconnects or 3-hour runtime caps by releasing the
  old session, re-entering the one-minute A100 loop, uploading the latest verified local
  checkpoint, and resuming at the exact next optimizer step.
- Supports unattended background mode (`--start --background`), `--status`, and `--stop`.

Dry-run preflight by default unless `--start` is explicitly provided.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from training import owl_colab as cli

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT_ROOT = HERE / "output"
RUNS_ROOT = ROOT / "runs" / "cua9b"

DEFAULT_INTERVAL = 60
DEFAULT_SYNC_INTERVAL = 60
DEFAULT_EXEC_TIMEOUT = 11400  # 3h10m (> worker's 2h50m graceful flush)
TRANSIENT_POLL_ROUNDS = 15
TRANSIENT_POLL_SLEEP = 20
KEEP_LOCAL_CHECKPOINTS = 3

STAGE_ORDER = {"sft": 0, "grpo": 1, "export": 2}
REQUIRED_CKPT_MEMBERS = {
    "cursor.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pt",
}
BUNDLE_CODE = (
    ("cua_protocol.py", ROOT / "cua_protocol.py"),
    ("training/__init__.py", HERE / "__init__.py"),
    ("training/deskforge_protocol.py", HERE / "deskforge_protocol.py"),
    ("training/cua_data.py", HERE / "cua_data.py"),
    ("training/cua_env.py", HERE / "cua_env.py"),
    ("training/cua_worker.py", HERE / "cua_worker.py"),
    ("training/requirements.txt", HERE / "requirements.txt"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_STATE_LOCK = threading.Lock()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf8")
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def checkpoint_rank(stage: str, step: int) -> tuple[int, int]:
    if stage not in STAGE_ORDER:
        raise ValueError(f"Unknown checkpoint stage: {stage!r}")
    if not isinstance(step, int) or step < 0:
        raise ValueError(f"Invalid checkpoint step: {step!r}")
    return (STAGE_ORDER[stage], step)


def discover_a100_tiers(help_text: str, *, allow_l4: bool = False) -> tuple[str, ...]:
    """Parse `colab help new` and return A100 tiers in descending VRAM order."""
    variants = {
        int(size): token
        for token, size in re.findall(r"\b(A100[-_]?(80|40)G(?:B)?)\b", help_text, re.I)
    }
    order = [variants[size] for size in (80, 40) if size in variants]
    if not order or (40 not in variants and re.search(r"\bA100\b(?!-)", help_text, re.I)):
        if "A100" not in [t.upper() for t in order]:
            order.append("A100")
    if allow_l4:
        order.append("L4")
    return tuple(order)


def classify_alloc_error(detail: str) -> str:
    """Return 'timeout', 'denied', 'transient', or 'fatal' for a colab `new` error."""
    if cli.allocation_timed_out(detail) or re.search(r"ConnectionResetError|Connection aborted|WinError 10054", detail, re.I):
        return "timeout"
    if re.search(r"backend rejected accelerator", detail, re.I):
        return "denied"
    if cli.unavailable(detail):
        return "transient"
    return "fatal"


def _read_env_hf_token(env_file: Path) -> str:
    if not env_file.is_file():
        return ""
    for raw_line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, val = line.partition("=")
        if sep and key.strip() == "HF_TOKEN":
            return val.strip().strip("'\"")
    return ""


def load_hf_token(
    *,
    env_paths: tuple[Path, ...] | None = None,
    cache_path: Path | None = None,
) -> str:
    """Resolve optional HF_TOKEN from env -> repo .env -> parent .env -> HF cache.

    Returns "" with a warning when absent (Qwen/Qwen3.5-9B is a public Apache-2.0 repo).
    """
    value = os.getenv("HF_TOKEN", "").strip()
    if not value:
        paths = env_paths if env_paths is not None else (ROOT / ".env", ROOT.parent / ".env")
        for env_file in paths:
            value = _read_env_hf_token(env_file)
            if value:
                break
    if not value:
        token_cache = cache_path if cache_path is not None else (Path.home() / ".cache" / "huggingface" / "token")
        if token_cache.is_file():
            value = token_cache.read_text(encoding="utf-8-sig").strip()
    if not value:
        print(
            "[preflight] Warning: HF_TOKEN not configured; continuing anonymously for public model downloads.",
            flush=True,
        )
        return ""
    if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", value):
        print(
            "[preflight] Warning: HF_TOKEN has unexpected format; continuing without uploading auth.",
            flush=True,
        )
        return ""
    return value


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class RunnerLock:
    """Single-instance lockfile preventing concurrent paid GPU allocations."""

    def __init__(self, lock_path: Path, run_id: str):
        self.path = lock_path
        self.run_id = run_id
        self._acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file():
            try:
                existing = json.loads(self.path.read_text(encoding="utf8"))
                old_pid = int(existing.get("pid", 0))
                if old_pid and old_pid != os.getpid() and _pid_alive(old_pid):
                    raise RuntimeError(
                        f"Another runner is already active (pid={old_pid}, run_id={existing.get('run_id')}). "
                        f"Use --status or --stop before starting another GPU allocation."
                    )
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        atomic_write_json(
            self.path,
            {"pid": os.getpid(), "run_id": self.run_id, "started_utc": utc_now()},
        )
        self._acquired = True

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self.path.is_file():
                existing = json.loads(self.path.read_text(encoding="utf8"))
                if int(existing.get("pid", 0)) == os.getpid():
                    self.path.unlink(missing_ok=True)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        self._acquired = False

    def __enter__(self) -> "RunnerLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class ColabClient:
    """Thin wrapper over native Windows colab.exe (or optional WSL colab)."""

    def __init__(self, *, use_wsl: bool = False, cli_path: Path | None = None):
        self.use_wsl = bool(use_wsl and os.name == "nt")
        self.cli_path = cli_path or cli.CLI

    def _base_cmd(self) -> list[str]:
        if self.use_wsl:
            return ["wsl", "-d", "Ubuntu", "--", "/home/vulcan/.local/bin/colab", "--auth=oauth2"]
        return [str(self.cli_path), "--auth=oauth2"]

    def _to_cli_path(self, path: Path) -> str:
        resolved = path.resolve()
        if not self.use_wsl:
            return str(resolved)
        drive = resolved.drive.rstrip(":").lower()
        rest = resolved.as_posix().split(":/", 1)[-1]
        return f"/mnt/{drive}/{rest}"

    def check_installed(self) -> None:
        if self.use_wsl:
            res = subprocess.run(
                ["wsl", "-d", "Ubuntu", "--", "test", "-x", "/home/vulcan/.local/bin/colab"],
                capture_output=True,
                timeout=30,
            )
            if res.returncode != 0:
                raise FileNotFoundError("WSL Colab CLI not found at /home/vulcan/.local/bin/colab")
            return
        if not self.cli_path.is_file():
            raise FileNotFoundError(f"Windows Colab CLI not found at {self.cli_path}")

    def help_new(self) -> str:
        res = subprocess.run(
            [*self._base_cmd(), "help", "new"],
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=60,
            check=True,
        )
        return res.stdout + "\n" + res.stderr

    def sessions_empty(self) -> bool:
        try:
            res = subprocess.run(
                [*self._base_cmd(), "sessions"],
                capture_output=True,
                text=True,
                encoding="utf8",
                errors="replace",
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return False
        out = (res.stdout + res.stderr).lower()
        return res.returncode == 0 and "no active sessions found on server" in out

    def call(
        self,
        session: str,
        op: str,
        *args: str | Path,
        timeout: int = 240,
        capture: bool = False,
    ) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if op == "new":
            env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "90")
            env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        cli_args = [
            self._to_cli_path(a) if isinstance(a, Path) else str(a)
            for a in args
        ]
        cmd = [*self._base_cmd(), op, "-s", session, *cli_args]
        return subprocess.run(
            cmd,
            timeout=timeout,
            text=True,
            encoding="utf8",
            errors="replace",
            capture_output=capture,
            check=not capture,
            env=env,
        )

    def stop(self, session: str) -> None:
        for _ in range(3):
            try:
                res = self.call(session, "stop", timeout=90, capture=True)
                out = res.stdout + res.stderr
                if res.returncode == 0:
                    print(f"[colab] Released session {session}", flush=True)
                    return
                if re.search(r"session(?: '[^']+')? not found", out, re.I):
                    print(f"[colab] Session {session} already gone.", flush=True)
                    return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(3)
        raise RuntimeError(f"Could not confirm release of Colab session {session}.")

    def wait_until_idle(self, interval: int = 30, max_wait: int = 1800) -> None:
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            if self.sessions_empty():
                return
            time.sleep(min(interval, 30))
        raise RuntimeError("Colab still reports an active session after stop; check `colab sessions`.")


def verify_checkpoint_archive(path: Path, expected_sha: str | None = None) -> dict:
    """Verify SHA-256, zip integrity, and mandatory resumable checkpoint members."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Empty or missing checkpoint archive: {path}")
    actual_sha = file_sha256(path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt zip member {bad} in {path}")
        names = set(z.namelist())
        missing = REQUIRED_CKPT_MEMBERS - names
        if missing:
            raise ValueError(f"Checkpoint archive missing required resume files: {sorted(missing)}")
        cursor = json.loads(z.read("cursor.json").decode("utf8"))
        checkpoint_rank(cursor["stage"], int(cursor["step"]))
    return {"sha256": actual_sha, "cursor": cursor, "size_bytes": path.stat().st_size}


def prune_local_checkpoints(ckpt_dir: Path, keep: int = KEEP_LOCAL_CHECKPOINTS, protected: set[str] | None = None) -> None:
    """Retain the newest `keep` resumable checkpoints plus any protected (best/final) files."""
    protected = protected or set()
    archives = sorted(
        (p for p in ckpt_dir.glob("ckpt_*.zip") if p.is_file() and p.name not in protected),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in archives[keep:]:
        stale.unlink(missing_ok=True)


def load_run_state(run_dir: Path) -> dict:
    state_path = run_dir / "state.json"
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf8"))
    return {
        "run_id": run_dir.name,
        "status": "initialized",
        "complete": False,
        "allocation_round": 0,
        "session": "",
        "gpu": "",
        "last_verified": None,
        "best_dev": None,
        "exports": [],
        "updated_utc": utc_now(),
    }


def save_run_state(run_dir: Path, state: dict, lock: threading.Lock | None = None) -> None:
    active_lock = lock or _STATE_LOCK
    with active_lock:
        state["updated_utc"] = utc_now()
        snapshot = dict(state)
        atomic_write_json(run_dir / "state.json", snapshot)


def read_promotion(log_file):
    marker = "[CUA_PROMOTION] "
    for line in reversed(log_file.read_text(encoding="utf8", errors="replace").splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    return None


def sync_one_checkpoint(
    client: ColabClient,
    session: str,
    run_dir: Path,
    state: dict,
    *,
    stop_flag: Path | None = None,
    state_lock: threading.Lock | None = None,
) -> bool:
    """Check remote `/content/ckpt/latest.json` and atomically save any newer checkpoint locally."""
    active_lock = state_lock or _STATE_LOCK
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Propagate local --stop request into remote VM so worker flushes gracefully.
    if stop_flag is not None and stop_flag.is_file():
        try:
            client.call(session, "upload", stop_flag, "/content/stop.flag", capture=True, timeout=30)
        except subprocess.SubprocessError:
            pass

    # Mirror live logs & GPU telemetry opportunistically.
    for remote_name, local_name in (("/content/train.log", "train.log"), ("/content/gpu.csv", "gpu.csv")):
        tmp_log = run_dir / f"{local_name}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            res = client.call(session, "download", remote_name, tmp_log, capture=True, timeout=30)
            if res.returncode == 0 and tmp_log.is_file():
                tmp_log.replace(run_dir / local_name)
        except (OSError, subprocess.SubprocessError):
            tmp_log.unlink(missing_ok=True)

    manifest_tmp = ckpt_dir / f"latest.remote.{os.getpid()}.{threading.get_ident()}.json"
    res = client.call(session, "download", "/content/ckpt/latest.json", manifest_tmp, capture=True, timeout=30)
    if res.returncode != 0 or not manifest_tmp.is_file():
        return False
    manifest = json.loads(manifest_tmp.read_text(encoding="utf8"))
    manifest_tmp.unlink(missing_ok=True)
    stage = str(manifest["stage"])
    step = int(manifest["step"])
    filename = str(manifest["filename"])
    expected_sha = str(manifest["sha256"])
    remote_rank = checkpoint_rank(stage, step)

    with active_lock:
        prev = state.get("last_verified")
    if prev and checkpoint_rank(prev["stage"], int(prev["step"])) >= remote_rank:
        return False

    part_path = ckpt_dir / f"{filename}.{os.getpid()}.{threading.get_ident()}.part"
    try:
        dl = client.call(session, "download", f"/content/ckpt/{filename}", part_path, capture=True, timeout=300)
        if dl.returncode != 0:
            raise RuntimeError(dl.stderr.strip() or f"Failed to download {filename}")
        verified = verify_checkpoint_archive(part_path, expected_sha=expected_sha)
        with part_path.open("rb+") as fh:
            os.fsync(fh.fileno())
        dest = ckpt_dir / filename
        part_path.replace(dest)
        # Re-verify destination after atomic rename.
        verify_checkpoint_archive(dest, expected_sha=expected_sha)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    cursor = verified["cursor"]
    with active_lock:
        state["last_verified"] = {
            "stage": stage,
            "step": step,
            "filename": filename,
            "path": str(dest),
            "sha256": verified["sha256"],
            "size_bytes": verified["size_bytes"],
            "sft_finished": bool(cursor.get("deskforge_4b") and cursor.get("complete") and stage == "sft"),
            "loss": cursor.get("loss"),
            "dev_score": cursor.get("dev_score"),
            "saved_utc": utc_now(),
        }
        if cursor.get("is_best"):
            best_dest = ckpt_dir / f"best_{stage}.zip"
            shutil.copy2(dest, best_dest)
            state["best_dev"] = {
                "stage": stage,
                "step": step,
                "path": str(best_dest),
                "dev_score": cursor.get("dev_score"),
                "sha256": verified["sha256"],
            }
        if cursor.get("complete") and not (state.get("phase") == "sft" and cursor.get("deskforge_4b")):
            state["complete"] = True
            state["status"] = "completed"
        state["updated_utc"] = utc_now()
        atomic_write_json(run_dir / "state.json", dict(state))
    prune_local_checkpoints(ckpt_dir, keep=KEEP_LOCAL_CHECKPOINTS)
    print(
        f"[ckpt] Verified local backup: {stage} step={step} -> {dest.name} "
        f"({verified['size_bytes'] / (1 << 20):.1f} MiB, sha256={verified['sha256'][:12]})",
        flush=True,
    )
    return True


def acquire_a100(
    client: ColabClient,
    tiers: tuple[str, ...],
    *,
    interval: int = DEFAULT_INTERVAL,
    rounds: int = 0,
    run_dir: Path,
    state: dict,
    stop_flag: Path,
    sleep_fn=time.sleep,
    jitter: float = 0.0,
) -> tuple[str, str]:
    """Poll Colab every `interval` seconds (default 60s) until an A100 is allocated."""
    denied: set[str] = set()
    previous_start = None
    for round_num in (range(1, rounds + 1) if rounds > 0 else count(1)):
        if stop_flag.is_file():
            raise KeyboardInterrupt("Stop requested via stop.flag during A100 wait.")
        state["status"] = "waiting_a100"
        state.update(session="", gpu="")
        state["allocation_round"] = round_num
        save_run_state(run_dir, state)

        for gpu in tiers:
            if gpu in denied:
                continue
            if stop_flag.is_file():
                raise KeyboardInterrupt("Stop requested via stop.flag during A100 wait.")
            if previous_start is not None:
                delay = max(0.0, previous_start - time.monotonic() + interval + (random.uniform(-jitter, jitter) if jitter > 0 else 0.0))
                print(
                    f"[alloc] Waiting {delay:.0f}s before next A100 poll (round {round_num})...",
                    flush=True,
                )
                # Sleep in 2s slices so `--stop` reacts immediately.
                end_at = time.monotonic() + delay
                while time.monotonic() < end_at:
                    if stop_flag.is_file():
                        raise KeyboardInterrupt("Stop requested via stop.flag during cooldown.")
                    sleep_fn(min(2.0, max(0.0, end_at - time.monotonic())))
            if stop_flag.is_file():
                raise KeyboardInterrupt("Stopped before allocation.")
            previous_start = time.monotonic()
            family = "A100" if gpu.upper().startswith("A100") else gpu.upper()
            session = f"cua9b-{family.lower()}-{secrets.token_hex(5)}"
            print(
                f"[alloc] Round {round_num}{f'/{rounds}' if rounds else ''} · requesting {gpu} · {session}",
                flush=True,
            )
            try:
                try:
                    res = client.call(session, "new", "--gpu", gpu, capture=True, timeout=660)
                except subprocess.TimeoutExpired:
                    print(f"[alloc] {gpu} allocation timed out; reconciling session...", flush=True)
                    try:
                        client.stop(session)
                    except RuntimeError:
                        pass
                    client.wait_until_idle(interval=30)
                    continue
                if res.returncode == 0:
                    state["status"] = "allocated"
                    state["session"] = session
                    state["gpu"] = family
                    save_run_state(run_dir, state)
                    print(f"[alloc] Acquired {gpu} ({session}) on round {round_num}!", flush=True)
                    return session, family

                detail = (res.stdout + res.stderr).strip()
                kind = classify_alloc_error(detail)
                if kind == "timeout":
                    print(f"[alloc] {gpu} read timeout; reconciling...", flush=True)
                    try:
                        client.stop(session)
                    except RuntimeError:
                        pass
                    client.wait_until_idle(interval=30)
                    continue
                if kind == "denied":
                    denied.add(gpu)
                    print(f"[alloc] Account not entitled to {gpu}; skipping tier.", flush=True)
                    continue
                if kind == "transient":
                    print(f"[alloc] Temporary capacity refusal for {gpu}. Target interval {interval}s.", flush=True)
                    continue
                raise RuntimeError(detail[-1200:] or f"Fatal Colab allocation failure for {gpu}")
            except BaseException:
                try:
                    client.stop(session)
                except RuntimeError:
                    pass
                raise

        if len(denied) >= len(tiers):
            raise RuntimeError(f"Colab denied all requested accelerator tiers: {tiers}")

    raise RuntimeError(f"No {tiers} allocated within {rounds} rounds.")


def build_source_bundle(
    dest_zip: Path,
    *,
    dataset_dir: Path,
    config: dict,
    resume_checkpoint: Path | None = None,
) -> dict[str, str]:
    """Pack allowlisted code + dataset bundle + optional verified resume checkpoint."""
    digests: dict[str, str] = {}
    for arcname, src in BUNDLE_CODE:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required source file for bundle: {src}")
        raw = src.read_bytes()
        if arcname.endswith(".py"):
            compile(raw, arcname, "exec")
        digests[arcname] = sha256(raw).hexdigest()

    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset bundle not found at {dataset_dir}. Run `python -m training.cua_data` first."
        )

    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for arcname, src in BUNDLE_CODE:
            z.write(src, arcname)
        for item in sorted(dataset_dir.rglob("*")):
            if item.is_file():
                rel = item.relative_to(dataset_dir).as_posix()
                z.write(item, f"dataset/{rel}")
        z.writestr("run_config.json", json.dumps({**config, "source_sha256": digests}, indent=2))
        if resume_checkpoint is not None:
            verify_checkpoint_archive(resume_checkpoint)
            z.write(resume_checkpoint, "resume_ckpt.zip")
    return digests


def upload_file_reliable(
    client: ColabClient,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_bytes: int = 24 * 1024 * 1024,
    retries: int = 3,
    timeout: int = 300,
) -> None:
    """Upload a local file to Colab with automatic chunking (>chunk_bytes) and retries."""
    size = local_path.stat().st_size

    def _upload_with_retry(src: Path, dst: str) -> None:
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                res = client.call(session, "upload", src, dst, capture=True, timeout=timeout)
                if res.returncode == 0:
                    return
                detail = (res.stdout + res.stderr).strip()
                last_err = RuntimeError(detail[-600:] or f"Upload failed for {dst}")
            except subprocess.SubprocessError as exc:
                last_err = exc
            if attempt < retries:
                wait_s = 4 * attempt
                print(f"[upload] Retry {attempt}/{retries - 1} for {dst} in {wait_s}s ({last_err})", flush=True)
                time.sleep(wait_s)
        raise RuntimeError(f"Failed uploading {dst} after {retries} attempts: {last_err}")

    if size <= chunk_bytes:
        _upload_with_retry(local_path, remote_path)
        return

    full_sha = file_sha256(local_path)
    remote_parent = remote_path.rsplit("/", 1)[0] if "/" in remote_path else "/content"
    remote_name = remote_path.rsplit("/", 1)[-1]
    n_chunks = (size + chunk_bytes - 1) // chunk_bytes
    print(
        f"[upload] Chunking {local_path.name} ({size / (1 << 20):.1f} MiB) into {n_chunks} x "
        f"{chunk_bytes // (1 << 20)} MiB parts...",
        flush=True,
    )
    part_names: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with local_path.open("rb") as fh:
            for idx in range(n_chunks):
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                pname = f"{remote_name}.part{idx:03d}"
                local_part = tmp_dir / pname
                local_part.write_bytes(buf)
                _upload_with_retry(local_part, f"{remote_parent}/{pname}")
                local_part.unlink(missing_ok=True)
                part_names.append(pname)
        meta = {"filename": remote_name, "sha256": full_sha, "size_bytes": size, "parts": part_names}
        meta_file = tmp_dir / f"{remote_name}.parts.json"
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf8")
        _upload_with_retry(meta_file, f"{remote_parent}/{remote_name}.parts.json")
    print(f"[upload] Completed chunked upload of {remote_name} ({n_chunks} parts, sha256={full_sha[:12]})", flush=True)


def upload_ephemeral_auth(client: ColabClient, session: str, token: str) -> None:
    """Upload HF_TOKEN via ephemeral temp file (never in CLI args, logs, or zips)."""
    with tempfile.TemporaryDirectory() as tmp:
        auth_file = Path(tmp) / "cua.auth"
        auth_file.write_text(token, encoding="ascii")
        client.call(session, "upload", auth_file, "/content/cua.auth", capture=True, timeout=60).check_returncode()


def download_exports(client: ColabClient, session: str, run_dir: Path, state: dict) -> list[str]:
    """Download Stage 3 merged GGUF + mmproj + final report (supporting chunked large files)."""
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest_tmp = export_dir / "exports.remote.json"
    res = client.call(session, "download", "/content/exports/manifest.json", manifest_tmp, capture=True, timeout=60)
    if res.returncode != 0 or not manifest_tmp.is_file():
        return []
    manifest = json.loads(manifest_tmp.read_text(encoding="utf8"))
    downloaded: list[str] = []

    def _dl_with_retry(remote_src: str, local_dst: Path, expected_part_sha: str | None = None) -> bool:
        for attempt in range(1, 4):
            dl = client.call(session, "download", remote_src, local_dst, capture=True, timeout=900)
            if dl.returncode == 0 and local_dst.is_file():
                if expected_part_sha and file_sha256(local_dst) != expected_part_sha:
                    local_dst.unlink(missing_ok=True)
                else:
                    return True
            time.sleep(3 * attempt)
        return False

    for entry in manifest.get("files", []):
        fname = entry["filename"]
        expected_sha = entry.get("sha256")
        dest = export_dir / fname
        parts = entry.get("parts")
        if parts:
            assembled = export_dir / f"{fname}.part"
            try:
                with assembled.open("wb") as out_fh:
                    for p in parts:
                        p_name = p["filename"]
                        p_local = export_dir / f"{p_name}.dl"
                        if not _dl_with_retry(f"/content/exports/{p_name}", p_local, p.get("sha256")):
                            raise RuntimeError(f"Failed downloading export chunk {p_name}")
                        with p_local.open("rb") as in_fh:
                            shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
                        p_local.unlink(missing_ok=True)
                if expected_sha and file_sha256(assembled) != expected_sha:
                    raise ValueError(f"Export SHA-256 mismatch for {fname}")
                assembled.replace(dest)
                downloaded.append(str(dest))
                print(f"[export] Downloaded verified chunked artifact: {dest.name}", flush=True)
            finally:
                assembled.unlink(missing_ok=True)
        else:
            part = export_dir / f"{fname}.part"
            if _dl_with_retry(f"/content/exports/{fname}", part, expected_sha):
                part.replace(dest)
                downloaded.append(str(dest))
                print(f"[export] Downloaded verified artifact: {dest.name}", flush=True)
            else:
                part.unlink(missing_ok=True)
                raise ValueError(f"Export download or SHA-256 verification failed for {fname}")
    state["exports"] = downloaded
    save_run_state(run_dir, state)
    return downloaded


def promote_deskforge_session(run_dir, state):
    last = state["last_verified"]
    cursor = verify_checkpoint_archive(Path(last["path"]), last["sha256"])["cursor"]
    if cursor["stage"] != "sft" or not cursor.get("complete") or not cursor.get("deskforge_4b"):
        raise ValueError("Need a completed DeskForge SFT checkpoint")
    state.update(complete=False, phase="grpo", status="awaiting_evaluation_gpu", session="", gpu="")
    save_run_state(run_dir, state)


def run_supervised_loop(args: argparse.Namespace) -> Path:
    run_id = args.run_id or (
        f"deskforge4b-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        if args.deskforge_4b
        else f"cua9b-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    if args.deskforge_4b and (not run_id.startswith("deskforge4b-") or args.stage != "all" or args.resume_from):
        raise ValueError("Use a separate deskforge4b-* run with --stage all (no --resume-from).")
    if not args.deskforge_4b and run_id.startswith("deskforge4b-"):
        raise ValueError("DeskForge checkpoint requires --deskforge-4b")
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = run_dir / "stop.flag"
    if not args.resume_from and stop_flag.is_file():
        stop_flag.unlink(missing_ok=True)

    default_ds = HERE / "generated" / ("deskforge_stop_v1" if args.deskforge_4b else "cua9b_dataset_v2")
    dataset_dir = Path(args.dataset) if args.dataset else default_ds
    client = ColabClient(use_wsl=args.wsl)

    # Stage 0: Offline preflight (0 GPU credits)
    for arcname, src in BUNDLE_CODE:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required source file: {src}")
        if arcname.endswith(".py"):
            compile(src.read_bytes(), arcname, "exec")
    if not (dataset_dir / "manifest.json").is_file():
        build_hint = (
            ".\\.venv\\Scripts\\python.exe -m training.cua_data --protocol deskforge-pyautogui-v1"
            if args.deskforge_4b
            else ".\\.venv\\Scripts\\python.exe -m training.cua_data"
        )
        raise FileNotFoundError(
            f"Dataset manifest missing at {dataset_dir / 'manifest.json'}. "
            f"Build it first with: {build_hint}"
        )

    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf8"))
    protocol = str(manifest.get("protocol", "ril-v1"))
    if manifest.get("version") not in (2, 3):
        raise ValueError("Rebuild the stopping-aware dataset with python -m training.cua_data")
    if args.deskforge_4b and protocol != "deskforge-pyautogui-v1" and not args.allow_ril_deskforge:
        raise ValueError(
            f"DeskForge-4B expects native deskforge-pyautogui-v1 dataset (got {protocol!r}). "
            f"Build it with: python -m training.cua_data --protocol deskforge-pyautogui-v1"
        )
    if args.stage in ("all", "grpo"):
        dev = [json.loads(line) for line in (dataset_dir / "dev.jsonl").read_text(encoding="utf8").splitlines() if line]
        if not any(r.get("source") == "groundcua" and r.get("gt_box") for r in dev):
            raise ValueError("Missing held-out GroundCUA targets. Rebuild before allocation.")
        if protocol == "deskforge-pyautogui-v1" and not any(
            r.get("source") == "deskforge_pair" and r.get("subkind") == "after_stop" for r in dev
        ):
            raise ValueError("Missing held-out real DeskForge after_stop pairs in dev.jsonl. Rebuild dataset.")
        if args.stage == "grpo" and not args.resume_from and not load_run_state(run_dir).get("last_verified"):
            raise ValueError("Direct GRPO requires --resume-from a trained checkpoint")

    tiers = ("A100", "L4") if args.allow_l4 else ("A100",)
    if client.use_wsl or client.cli_path.is_file():
        try:
            tiers = discover_a100_tiers(client.help_new(), allow_l4=args.allow_l4)
        except Exception as exc:
            print(f"[preflight] Could not query `colab help new` ({type(exc).__name__}); using default tiers {tiers}.", flush=True)

    eff_sft_epochs = args.sft_epochs if args.sft_epochs is not None else (2.0 if args.deskforge_4b else 1.5)
    eff_grpo_updates = args.grpo_updates if args.grpo_updates is not None else (40 if args.deskforge_4b else 180)
    eff_lora_r = args.lora_r if args.lora_r is not None else (16 if args.deskforge_4b else 32)
    eff_sft_lr = args.sft_lr if args.sft_lr is not None else (3e-5 if args.deskforge_4b else 1e-4)
    eff_freeze_vision = args.freeze_vision if args.freeze_vision is not None else bool(args.deskforge_4b)

    print(
        f"[preflight] OK · run_id={run_id} · protocol={protocol} · tiers={' -> '.join(tiers)} · "
        f"lora_r={eff_lora_r} · sft_lr={eff_sft_lr} · freeze_vision={eff_freeze_vision} · "
        f"sft_epochs={eff_sft_epochs} · grpo_updates={eff_grpo_updates} · "
        f"export_gguf={not args.skip_export} · dataset={dataset_dir}",
        flush=True,
    )
    if not args.start:
        print("[preflight] Dry run complete (0 GPU credits spent). Pass --start to allocate A100.", flush=True)
        return run_dir

    client.check_installed()
    hf_token = load_hf_token()
    # Record foreground/daemon PID metadata so --status always reports process_alive & active PID.
    runner_dir = RUNS_ROOT / run_id
    runner_dir.mkdir(parents=True, exist_ok=True)
    runner_meta_path = runner_dir / "runner.json"
    existing_log = ""
    if runner_meta_path.is_file():
        try:
            existing_log = str(json.loads(runner_meta_path.read_text(encoding="utf8")).get("log", ""))
        except (OSError, json.JSONDecodeError):
            pass
    meta = {
        "pid": os.getpid(),
        "run_id": run_id,
        "started_utc": utc_now(),
        "log": existing_log or str(runner_dir / "runner.log"),
        "output_dir": str(run_dir),
    }
    atomic_write_json(runner_meta_path, meta)
    atomic_write_json(RUNS_ROOT / "latest_runner.json", meta)

    state = load_run_state(run_dir)
    if args.resume_from:
        resume_path = Path(args.resume_from)
        verified = verify_checkpoint_archive(resume_path)
        state["last_verified"] = {
            "stage": verified["cursor"]["stage"],
            "step": int(verified["cursor"]["step"]),
            "filename": resume_path.name,
            "path": str(resume_path.resolve()),
            "sha256": verified["sha256"],
            "size_bytes": verified["size_bytes"],
            "saved_utc": utc_now(),
        }
        save_run_state(run_dir, state)

    worker_script = HERE / "cua_worker.py"
    run_config = {
        "run_id": run_id,
        "seed": args.seed,
        "deskforge_4b": args.deskforge_4b,
        "protocol": protocol,
        "freeze_vision": eff_freeze_vision,
        "lora_r": eff_lora_r,
        "lora_alpha": eff_lora_r * 2,
        "sft_lr": eff_sft_lr,
        "stage": args.stage,
        "sft_epochs": eff_sft_epochs,
        "grpo_updates": eff_grpo_updates,
        "save_every_sft": args.save_every_sft,
        "save_every_grpo": args.save_every_grpo,
        "allow_non_a100": args.allow_l4,
        "export_gguf": not args.skip_export,
        "smoke": args.smoke,
    }

    with RunnerLock(run_dir / "runner.lock", run_id):
        max_sessions = args.max_sessions
        session_num = 0
        while not state.get("complete"):
            if stop_flag.is_file():
                state["status"] = "stopped_by_user"
                save_run_state(run_dir, state)
                print("[runner] Stopped cleanly via stop.flag.", flush=True)
                break
            session_num += 1
            if max_sessions > 0 and session_num > max_sessions:
                raise RuntimeError(f"Reached --max-sessions={max_sessions} before training completed.")

            if args.deskforge_4b:
                run_config["stage"] = state.get("phase", "sft")
                state["phase"] = run_config["stage"]
                print(f"[deskforge] requesting GPU for {run_config['stage']}", flush=True)
            session, gpu = acquire_a100(
                client,
                tiers,
                interval=args.interval,
                rounds=args.rounds,
                run_dir=run_dir,
                state=state,
                stop_flag=stop_flag,
            )
            previous_verified = state.get("last_verified")
            resume_ckpt = None
            if state.get("last_verified"):
                candidate = Path(state["last_verified"]["path"])
                if candidate.is_file():
                    resume_ckpt = candidate
                    print(
                        f"[runner] Packing resume checkpoint: {candidate.name} "
                        f"({state['last_verified']['stage']} step={state['last_verified']['step']})",
                        flush=True,
                    )

            bundle_zip = run_dir / f"bundle_{session}.zip"
            done_evt = threading.Event()

            def _sync_loop() -> None:
                while not done_evt.wait(args.sync_interval):
                    try:
                        sync_one_checkpoint(client, session, run_dir, state, stop_flag=stop_flag)
                    except Exception as exc:
                        print(f"[ckpt] Sync retry ({type(exc).__name__}: {exc})", flush=True)

            try:
                build_source_bundle(
                    bundle_zip,
                    dataset_dir=dataset_dir,
                    config={**run_config, "requested_gpu": gpu},
                    resume_checkpoint=None,
                )
                upload_file_reliable(client, session, bundle_zip, "/content/cua_bundle.zip")
                if resume_ckpt is not None:
                    verify_checkpoint_archive(resume_ckpt)
                    upload_file_reliable(client, session, resume_ckpt, "/content/resume_ckpt.zip")
                if hf_token:
                    upload_ephemeral_auth(client, session, hf_token)
                state["status"] = "training"
                save_run_state(run_dir, state)

                sync_thread = threading.Thread(target=_sync_loop, daemon=True)
                sync_thread.start()
                try:
                    try:
                        client.call(session, "exec", "--timeout", "0", "-f", worker_script, timeout=DEFAULT_EXEC_TIMEOUT)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        print(
                            f"[runner] Remote exec interrupted ({type(exc).__name__}); "
                            f"probing remote kernel before release...",
                            flush=True,
                        )
                        for _ in range(TRANSIENT_POLL_ROUNDS):
                            if stop_flag.is_file():
                                break
                            time.sleep(TRANSIENT_POLL_SLEEP)
                            try:
                                sync_one_checkpoint(client, session, run_dir, state, stop_flag=stop_flag)
                            except Exception:
                                pass
                            log_file = run_dir / "train.log"
                            if log_file.is_file():
                                tail = log_file.read_text(encoding="utf8", errors="replace")[-2000:]
                                if "[CUA_WORKER_COMPLETE]" in tail or "[CUA_WORKER_FLUSHED]" in tail:
                                    break
                                if "Traceback (most recent call last)" in tail:
                                    break
                finally:
                    done_evt.set()
                    sync_thread.join(timeout=60)
                    # Final synchronous checkpoint + export sweep before stopping VM.
                    try:
                        sync_one_checkpoint(client, session, run_dir, state, stop_flag=stop_flag)
                    except Exception as exc:
                        print(f"[ckpt] Final sweep warning: {exc}", flush=True)
                    if state.get("complete") and not args.skip_export:
                        try:
                            download_exports(client, session, run_dir, state)
                        except Exception as exc:
                            print(f"[export] Download warning: {exc}", flush=True)
            finally:
                try:
                    client.stop(session)
                except RuntimeError as exc:
                    print(f"[colab] Stop warning: {exc}", flush=True)
                client.wait_until_idle(interval=20, max_wait=600)
                bundle_zip.unlink(missing_ok=True)

            if args.deskforge_4b and state["phase"] == "sft" and state.get("last_verified") and state["last_verified"].get("sft_finished"):
                promote_deskforge_session(run_dir, state)
                continue
            # A rejected policy is a terminal result, not a disconnected VM.
            log_file = run_dir / "train.log"
            if log_file.is_file():
                report = read_promotion(log_file)
                if report is not None:
                    atomic_write_json(run_dir / "promotion.json", report)
                    if not report["passed"]:
                        state["status"] = "promotion_failed"
                        save_run_state(run_dir, state)
                        raise RuntimeError("RL blocked by SFT evaluation: " + ", ".join(report["reasons"]))

            if state.get("complete"):
                print(f"[runner] Training & checkpoint verification COMPLETE in {run_dir}", flush=True)
                break
            if stop_flag.is_file():
                state["status"] = "stopped_by_user"
                save_run_state(run_dir, state)
                print("[runner] Graceful stop finished; latest checkpoint saved locally.", flush=True)
                break
            if state.get("last_verified") == previous_verified:
                state["status"] = "no_checkpoint_progress"
                save_run_state(run_dir, state)
                raise RuntimeError("Session ended without advancing a verified checkpoint. Check train.log before spending another allocation.")
            state["status"] = "reconnecting"
            save_run_state(run_dir, state)
            print(
                "[runner] Session ended before completion (disconnect or 3h cap). "
                "Re-entering one-minute A100 allocator to resume from last verified checkpoint...",
                flush=True,
            )
    return run_dir


def spawn_background(argv: list[str], run_id: str) -> Path:
    """Launch this module detached in the background on Windows/POSIX."""
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = RUNS_ROOT / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "runner.log"
    filtered = [a for a in argv if a != "--background"]
    if "--run-id" not in filtered:
        filtered.extend(["--run-id", run_id])
    cmd = [sys.executable, "-X", "utf8", "-u", "-m", "training.cua_colab", *filtered]
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            close_fds=True,
        )
    meta = {
        "pid": proc.pid,
        "run_id": run_id,
        "started_utc": utc_now(),
        "log": str(log_path),
        "output_dir": str(OUTPUT_ROOT / run_id),
    }
    atomic_write_json(log_dir / "runner.json", meta)
    atomic_write_json(RUNS_ROOT / "latest_runner.json", meta)
    print(f"[background] Launched PID {proc.pid} · run_id={run_id}", flush=True)
    print(f"[background] Live log: {log_path}", flush=True)
    print(f"[background] Check status: .\\.venv\\Scripts\\python.exe -m training.cua_colab --status --run-id {run_id}", flush=True)
    print(f"[background] Graceful stop: .\\.venv\\Scripts\\python.exe -m training.cua_colab --stop --run-id {run_id}", flush=True)
    return log_path


def resolve_latest_run_id(run_id: str | None) -> str:
    if run_id:
        return run_id
    latest = RUNS_ROOT / "latest_runner.json"
    if latest.is_file():
        return str(json.loads(latest.read_text(encoding="utf8"))["run_id"])
    candidates = sorted(
        (p for p in OUTPUT_ROOT.glob("cua9b-*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0].name
    raise FileNotFoundError("No cua9b runs found. Pass --run-id explicitly.")


def cmd_status(run_id: str | None) -> int:
    rid = resolve_latest_run_id(run_id)
    run_dir = OUTPUT_ROOT / rid
    state = load_run_state(run_dir)
    runner_meta = RUNS_ROOT / rid / "runner.json"
    pid = None
    alive = False
    if runner_meta.is_file():
        meta = json.loads(runner_meta.read_text(encoding="utf8"))
        pid = int(meta.get("pid", 0))
        alive = _pid_alive(pid)
    summary = {
        "run_id": rid,
        "pid": pid,
        "process_alive": alive,
        "status": state.get("status"),
        "phase": state.get("phase"),
        "complete": state.get("complete"),
        "allocation_round": state.get("allocation_round"),
        "session": state.get("session"),
        "gpu": state.get("gpu"),
        "last_verified": state.get("last_verified"),
        "best_dev": state.get("best_dev"),
        "exports": state.get("exports"),
        "updated_utc": state.get("updated_utc"),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_stop(run_id: str | None) -> int:
    rid = resolve_latest_run_id(run_id)
    run_dir = OUTPUT_ROOT / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = run_dir / "stop.flag"
    stop_flag.write_text(utc_now() + "\n", encoding="utf8")
    print(f"[stop] Wrote {stop_flag}. Active runner will flush checkpoint, download, and release Colab VM.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Windows Colab A100 one-minute auto-allocator & local checkpoint saver.")
    p.add_argument("--start", action="store_true", help="Request billable Colab A100 GPU and begin training.")
    p.add_argument("--background", action="store_true", help="Run detached in the background with live log.")
    p.add_argument("--status", action="store_true", help="Show status of an active or completed run.")
    p.add_argument("--stop", action="store_true", help="Request graceful checkpoint flush & VM release.")
    p.add_argument("--run-id", default="", help="Explicit run ID under training/output/<run-id>.")
    p.add_argument("--dataset", default="", help="Built dataset folder (defaults by model: deskforge_stop_v1 vs cua9b_dataset_v2).")
    p.add_argument("--resume-from", default="", help="Path to a verified local ckpt_*.zip archive to resume.")
    p.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="Seconds between A100 polls (default 60).")
    p.add_argument("--sync-interval", type=int, default=DEFAULT_SYNC_INTERVAL, help="Seconds between checkpoint syncs.")
    p.add_argument("--rounds", type=int, default=0, help="0 = retry A100 indefinitely until allocated.")
    p.add_argument("--max-sessions", type=int, default=12, help="Max Colab sessions across auto-resumes (0=unlimited).")
    p.add_argument("--deskforge-4b", action="store_true", help="Post-train DeskForge-Qwen3.5-4B in native PyAutoGUI with frozen vision.")
    p.add_argument("--allow-ril-deskforge", action="store_true", help="Allow legacy RIL v1 dataset with --deskforge-4b.")
    p.add_argument("--allow-l4", action="store_true", help="Opt-in L4 fallback (default is strictly A100-only).")
    p.add_argument("--wsl", action="store_true", help="Use WSL Colab CLI account instead of Windows colab.exe.")
    p.add_argument("--stage", choices=("all", "sft", "grpo", "export"), default="all")
    p.add_argument("--sft-epochs", type=float, default=None)
    p.add_argument("--grpo-updates", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=None, help="LoRA rank (default 16 for DeskForge-4B, 32 for 9B).")
    p.add_argument("--sft-lr", type=float, default=None, help="Stage 1 SFT LR (default 3e-5 for DeskForge-4B, 1e-4 for 9B).")
    p.add_argument("--freeze-vision", dest="freeze_vision", action="store_true", default=None)
    p.add_argument("--unfreeze-vision", dest="freeze_vision", action="store_false")
    p.add_argument("--save-every-sft", type=int, default=10)
    p.add_argument("--save-every-grpo", type=int, default=10)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Short A100 smoke profile (4 SFT + 4 GRPO steps).")
    p.add_argument("--seed", type=int, default=217)
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    if args.status:
        return cmd_status(args.run_id or None)
    if args.stop:
        return cmd_stop(args.run_id or None)
    if args.background:
        if not args.start:
            raise SystemExit("--background requires --start")
        rid = args.run_id or (
            f"deskforge4b-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            if args.deskforge_4b
            else f"cua9b-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        spawn_background(raw_argv, rid)
        return 0
    run_supervised_loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
