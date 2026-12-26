"""Local Qwen3.5-9B GGUF/LoRA PolicyBackend speaking the exact RIL v1 contract.

Uses `local_llama.worker` (private loopback `llama-server.exe` attached to
`windows_guard.InferenceJob`) with strict `RIL_GBNF` grammar enforcement (0%
syntax error rate), `--reasoning off`, `cache_prompt=True`, optional `--lora`,
and optional `--mmproj` with automatic `--no-mmproj-offload` CPU-ViT fallback
when VRAM headroom is tight on 6 GB RTX 2060 laptops.
"""
from __future__ import annotations

import http.client
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional

from cua_protocol import (
    AgentAction,
    AgentObservation,
    RIL_GBNF,
    RIL_SYSTEM_PROMPT,
    StreamingRilParser,
    build_ril_gbnf,
    format_observation_text,
)
from app import local_llama

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = (
    ROOT / "assets/cua-9b-UD-IQ3_XXS.gguf",
    ROOT / "assets/Qwen3.5-9B-UD-IQ3_XXS.gguf",
)
DEFAULT_MMPROJS = (
    ROOT / "assets/cua-9b-mmproj-f16.gguf",
    ROOT / "assets/Qwen3.5-9B-mmproj-f16.gguf",
)
MIN_VRAM_FOR_GPU_MMPROJ_MIB = 5100


def required_vram_for_gpu_mmproj_mib(
    model_path: Optional[Path],
    mmproj_path: Optional[Path],
    *,
    overhead_mib: int = 900,
) -> int:
    """Estimate free VRAM (MiB) needed to keep `mmproj_path` on GPU with `model_path`."""
    try:
        model_mib = model_path.stat().st_size / (1024 * 1024) if model_path and model_path.is_file() else 0.0
        mmproj_mib = mmproj_path.stat().st_size / (1024 * 1024) if mmproj_path and mmproj_path.is_file() else 0.0
    except OSError:
        return MIN_VRAM_FOR_GPU_MMPROJ_MIB
    # Stub/tiny test files fall back to the conservative 9B threshold.
    if model_mib < 500 or mmproj_mib < 50:
        return MIN_VRAM_FOR_GPU_MMPROJ_MIB
    return max(3600, int(round(model_mib + mmproj_mib + overhead_mib)))


def estimate_visual_tokens(frame, *, factor: int = 32) -> int:
    """Estimate patch-merged ViT token count for a ScreenFrame."""
    if frame is None:
        return 0
    f = max(1, int(factor))
    return max(0, (int(frame.width) // f) * (int(frame.height) // f))


def free_vram_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=4,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


def discover_model(explicit: Optional[str | Path] = None) -> Path:
    if explicit:
        return Path(explicit)
    env_path = os.getenv("LOCAL_9B_MODEL", "").strip()
    if env_path:
        return Path(env_path)
    for candidate in DEFAULT_MODELS:
        if candidate.is_file():
            return candidate
    return DEFAULT_MODELS[-1]


def discover_mmproj(explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env_path = os.getenv("LOCAL_9B_MMPROJ", "").strip()
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    for candidate in DEFAULT_MMPROJS:
        if candidate.is_file():
            return candidate
    return None


def discover_lora(explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env_path = os.getenv("LOCAL_9B_LORA", "").strip()
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    return None


class Local9BPolicy:
    """Drop-in local Qwen3.5-9B PolicyBackend over `llama-server.exe` + `RIL_GBNF`."""

    def __init__(
        self,
        *,
        model_path: Optional[str | Path] = None,
        mmproj_path: Optional[str | Path] = None,
        lora_path: Optional[str | Path] = None,
        no_mmproj_offload: Optional[bool] = None,
        context: int = 4096,
        kv_cache: str = "q8_0",
        cache_ram: int = 256,
        batch_size: int = 1024,
        ubatch_size: int = 512,
        image_min_tokens: Optional[int] = 256,
        image_max_tokens: Optional[int] = 640,
        mtmd_batch_max_tokens: Optional[int] = 640,
        jinja: bool = True,
        min_vram_mib: Optional[int] = None,
        max_tokens: int = 48,
        timeout: float = 20.0,
        include_ui: bool = True,
        worker_factory=None,
        vram_probe: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self.model_path = discover_model(model_path)
        self.mmproj_path = discover_mmproj(mmproj_path)
        self.lora_path = discover_lora(lora_path)
        self._explicit_no_mmproj_offload = no_mmproj_offload
        self.no_mmproj_offload = bool(no_mmproj_offload) if no_mmproj_offload is not None else False
        self.context = int(context)
        self.kv_cache = kv_cache
        self.cache_ram = int(cache_ram)
        self.batch_size = int(batch_size)
        self.ubatch_size = int(ubatch_size)
        self.image_min_tokens = image_min_tokens
        self.image_max_tokens = image_max_tokens
        self.mtmd_batch_max_tokens = mtmd_batch_max_tokens
        self.jinja = bool(jinja)
        self.min_vram_mib = int(min_vram_mib) if min_vram_mib is not None else None
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.include_ui = bool(include_ui)
        self._worker_factory = worker_factory or local_llama.worker
        self._vram_probe = vram_probe or free_vram_mib

        self._lock = threading.RLock()
        self._shutdown = threading.Event()
        self._ctx = None
        self._client = None
        self.last_stats: Dict[str, object] = {}

    @property
    def multimodal(self) -> bool:
        return self.mmproj_path is not None

    def _required_vram_mib(self) -> int:
        if self.min_vram_mib is not None:
            return self.min_vram_mib
        return required_vram_for_gpu_mmproj_mib(self.model_path, self.mmproj_path)

    def _decide_mmproj_offload(self) -> bool:
        if self._explicit_no_mmproj_offload is not None:
            return bool(self._explicit_no_mmproj_offload)
        if self.mmproj_path is None:
            return False
        free = self._vram_probe()
        # Model-size-aware check: keep 4B ViT on GPU (~4.1 GiB), offload 9B ViT on tight 6 GB GPUs (~5.6 GiB).
        return free is not None and free < self._required_vram_mib()

    def _worker_kwargs(self) -> Dict[str, object]:
        return {
            "context": self.context,
            "cache": self.kv_cache,
            "shutdown": self._shutdown,
            "mmproj": self.mmproj_path,
            "lora": self.lora_path,
            "no_mmproj_offload": self.no_mmproj_offload,
            "cache_ram": self.cache_ram,
            "reasoning": "off",
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "image_min_tokens": self.image_min_tokens,
            "image_max_tokens": self.image_max_tokens,
            "mtmd_batch_max_tokens": self.mtmd_batch_max_tokens,
            "jinja": self.jinja,
        }

    def warm(self, stop: threading.Event) -> None:
        with self._lock:
            if self._client is not None:
                return
            if stop.is_set() or self._shutdown.is_set():
                raise RuntimeError("Cancelled")
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Local 9B GGUF not found: {self.model_path}")
            self.no_mmproj_offload = self._decide_mmproj_offload()
            ctx = self._worker_factory(
                self.model_path,
                **self._worker_kwargs(),
            )
            client = ctx.__enter__()
            self._ctx = ctx
            self._client = client
            # Warm system prompt prefix & GBNF grammar compiler once so turn 1 is fast.
            try:
                self._warm_client(client, stop)
            except Exception:
                self._ctx = None
                self._client = None
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass
                raise

    def _warm_client(self, client, stop):
        warm_req = {
            "messages": [
                {"role": "system", "content": RIL_SYSTEM_PROMPT},
                {"role": "user", "content": "Goal: ready check\nApp: desktop | Ready | Cursor: 0,0 | Delta: 0% | Step: 1/1"},
            ],
            "max_tokens": 6,
            "temperature": 0,
        }
        if hasattr(client, "stream"):
            client.stream(warm_req, stop=stop, timeout=15, grammar=RIL_GBNF, cache_prompt=True)
        else:
            client({**warm_req, "grammar": RIL_GBNF, "cache_prompt": True}, timeout=15)

    def _build_messages(self, obs: AgentObservation) -> List[Dict[str, object]]:
        text_block = format_observation_text(obs, include_ui=self.include_ui)
        if self.multimodal and obs.frame is not None and obs.frame.jpeg_b64:
            mime = getattr(obs.frame, "mime_type", None) or "image/jpeg"
            user_content: object = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{obs.frame.jpeg_b64}"},
                },
                {"type": "text", "text": text_block},
            ]
        else:
            user_content = text_block
        return [
            {"role": "system", "content": RIL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def decide(
        self,
        obs: AgentObservation,
        stop: threading.Event,
        on_action: Optional[Callable[[AgentAction], None]] = None,
    ) -> List[AgentAction]:
        if stop.is_set() or self._shutdown.is_set():
            raise RuntimeError("Cancelled")
        if self._client is None:
            self.warm(stop)
        client = self._client
        if client is None:
            raise RuntimeError("Local 9B worker is not ready")

        req = {
            "messages": self._build_messages(obs),
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "seed": 42,
        }
        started = time.perf_counter()
        grammar = build_ril_gbnf([node.id for node in obs.nodes])
        emitted_count = 0
        raw_text = ""
        ttft_ms = None
        usage = None
        parser = StreamingRilParser()

        def handle_delta(chunk: str) -> None:
            parser.feed(chunk)

        for attempt in range(2):
            if stop.is_set() or self._shutdown.is_set():
                raise RuntimeError("Cancelled")
            parser = StreamingRilParser()
            try:
                if hasattr(client, "stream"):
                    meta = client.stream(
                        req,
                        on_delta=handle_delta,
                        stop=stop,
                        timeout=self.timeout,
                        grammar=grammar,
                        cache_prompt=True,
                    )
                    raw_text = meta["content"]
                    ttft_ms = meta.get("ttft_ms")
                    usage = meta.get("usage")
                else:
                    resp = client({**req, "grammar": grammar, "cache_prompt": True}, timeout=self.timeout)
                    raw_text = resp["choices"][0]["message"]["content"]
                    handle_delta(raw_text)
                    ttft_ms = None
                    usage = resp.get("usage")
                break
            except Exception as exc:
                is_conn = local_llama._is_transient_conn_error(exc)
                if not is_conn or attempt == 1 or stop.is_set() or self._shutdown.is_set() or emitted_count > 0:
                    raise
                if hasattr(client, "_drop_conn"):
                    client._drop_conn()
                elif hasattr(client, "abort"):
                    client.abort()

        # A valid grammar cannot guarantee that an anchor exists on this frame.
        actions = parser.finish()
        anchors = {node.id for node in obs.nodes}
        for act in actions:
            if act.target_id is not None and act.target_id not in anchors:
                raise ValueError(f"Unknown UI anchor @{act.target_id}. No input this step.")
        for act in actions:
            if on_action is not None and not stop.is_set():
                on_action(act)
                emitted_count += 1
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        image_size = (obs.frame.width, obs.frame.height) if obs.frame is not None else None
        visual_tokens = estimate_visual_tokens(obs.frame, factor=32) if (self.multimodal and obs.frame is not None) else 0
        self.last_stats = {
            "backend": "local_9b_cua",
            "model": self.model_path.name,
            "multimodal": self.multimodal,
            "no_mmproj_offload": self.no_mmproj_offload,
            "lora": self.lora_path.name if self.lora_path else None,
            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
            "total_ms": total_ms,
            "raw_ril": raw_text,
            "action_count": len(actions),
            "streamed_count": emitted_count,
            "usage": usage,
            "image_size": image_size,
            "visual_tokens": visual_tokens,
        }
        return actions

    def cancel_inflight(self) -> None:
        client = self._client
        if client is not None and hasattr(client, "abort"):
            client.abort()

    def close(self) -> None:
        self._shutdown.set()
        self.cancel_inflight()
        with self._lock:
            ctx = self._ctx
            self._ctx = None
            self._client = None
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
