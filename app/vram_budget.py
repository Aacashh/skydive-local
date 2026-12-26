"""VRAM budget probing and deterministic STT device placement for 6 GB GPUs."""
from __future__ import annotations

import os
import subprocess
from threading import Lock
import time
from typing import Callable, Optional, Tuple

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Estimated peak VRAM footprints (MiB) on RTX 2060 6 GB class GPUs.
VLM_RESERVE_MIB: dict[str, int] = {
    "Rules only": 0,
    "Mistral Realtime CUA": 0,
    "4B": 3400,
    "DeskForge-Qwen3.5-4B": 4200,
    "Trained": 4000,
    "GUI-Owl": 4000,
    "9B": 4400,
    "Local 9B CUA": 5300,
}

WHISPER_SMALL_GPU_MIB = 500
SAFETY_HEADROOM_MIB = 768
DESKFORGE_SAFETY_HEADROOM_MIB = 600
EXPLICIT_CUDA_MIN_FREE_MIB = 700
CACHE_TTL_SECONDS = 0.5

_cache_lock = Lock()
_cache_time: float = -1.0
_cache_value: Optional[Tuple[int, int, int]] = None

VramProbe = Callable[[], Optional[Tuple[int, int, int]]]


def clear_vram_cache() -> None:
    """Clear the cached nvidia-smi probe result."""
    global _cache_time, _cache_value
    with _cache_lock:
        _cache_time = -1.0
        _cache_value = None


def query_vram_mib(*, force: bool = False) -> Optional[Tuple[int, int, int]]:
    """Return ``(total_mib, used_mib, free_mib)`` from nvidia-smi, cached 0.5 s.

    Returns ``None`` if nvidia-smi is unavailable, times out, or fails to parse.
    """
    global _cache_time, _cache_value
    now = time.monotonic()
    if not force:
        with _cache_lock:
            if _cache_time >= 0.0 and (now - _cache_time) < CACHE_TTL_SECONDS:
                return _cache_value

    result: Optional[Tuple[int, int, int]] = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in first_line.split(",")]
            if len(parts) >= 3:
                total, used, free = (int(float(parts[i])) for i in range(3))
                if total > 0 and used >= 0 and free >= 0:
                    result = (total, used, free)
    except (OSError, subprocess.SubprocessError, ValueError):
        result = None

    with _cache_lock:
        _cache_time = time.monotonic()
        _cache_value = result
    return result


def default_cpu_threads() -> int:
    """Choose a balanced physical-core thread count for CPU inference."""
    return max(4, min(8, (os.cpu_count() or 8) // 2))


def plan_stt_device(
    local_mode: str,
    *,
    requested: str = "auto",
    vlm_loaded: bool = False,
    probe: VramProbe = query_vram_mib,
) -> Tuple[str, str]:
    """Decide whether Whisper Small STT should run on ``"cuda"`` or ``"cpu"``.

    Returns ``(device, reason)`` where ``device`` is ``"cuda"`` or ``"cpu"``.
    When ``vlm_loaded=True``, the VLM's footprint is already reflected in
    ``free_mib`` so it is not double-counted against ``VLM_RESERVE_MIB``.
    """
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Invalid requested STT device: {requested!r}")

    if req == "cpu":
        return "cpu", "requested CPU (0 MiB VRAM)"

    vram = probe()
    free = vram[2] if vram is not None else None

    if req == "cuda":
        if free is not None and free < EXPLICIT_CUDA_MIN_FREE_MIB:
            return (
                "cpu",
                f"forced CUDA guarded: {free} MiB free < {EXPLICIT_CUDA_MIN_FREE_MIB} MiB minimum",
            )
        detail = f"{free} MiB free" if free is not None else "VRAM probe unavailable"
        return "cuda", f"requested CUDA ({detail})"

    # req == "auto"
    if free is None:
        return "cpu", "VRAM probe unavailable; defaulting to CPU (0 MiB VRAM)"

    headroom = (
        DESKFORGE_SAFETY_HEADROOM_MIB
        if local_mode == "DeskForge-Qwen3.5-4B"
        else SAFETY_HEADROOM_MIB
    )

    if vlm_loaded:
        needed = WHISPER_SMALL_GPU_MIB + headroom
        if free >= needed:
            return (
                "cuda",
                f"{free} MiB free >= {needed} MiB (VLM loaded; STT {WHISPER_SMALL_GPU_MIB} + {headroom} headroom)",
            )
        return (
            "cpu",
            f"{free} MiB free < {needed} MiB (VLM loaded; reserving VRAM, STT on CPU 0 MiB)",
        )

    reserve = VLM_RESERVE_MIB.get(local_mode, 0)
    needed = reserve + WHISPER_SMALL_GPU_MIB + headroom
    if free >= needed:
        return (
            "cuda",
            f"{free} MiB free >= {needed} MiB ({local_mode}: VLM {reserve} + STT {WHISPER_SMALL_GPU_MIB} + {headroom} headroom)",
        )
    return (
        "cpu",
        f"{free} MiB free < {needed} MiB ({local_mode}: VLM {reserve} + STT {WHISPER_SMALL_GPU_MIB} + {headroom} headroom; STT on CPU 0 MiB)",
    )
