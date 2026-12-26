"""Thread-safe Mistral API session cost accounting across Chat/Vision, STT, and TTS.

Pricing reflects official Mistral AI standard API rates (USD):
  - Chat / Vision / Reasoning models (per 1M tokens: input, cached_input, output):
      * mistral-5-flash:        $0.21  / $0.025  / $0.60
      * mistral-5-nano:         $0.105 / $0.0125 / $0.30
      * mistral-large-latest /
        mistral-large-4 /
        mistral-5-large:        $0.70  / $0.07   / $2.10
      * mistral-large-3:        $0.50  / $0.05   / $1.50
      * mistral-small-latest /
        mistral-small-4:        $0.15  / $0.015  / $0.60
      * mistral-small-3:        $0.10  / $0.01   / $0.30
      * mistral-medium:         $0.40  / $0.04   / $2.00
      * magistral-small:        $0.50  / $0.05   / $1.50
      * magistral-medium:       $2.00  / $0.20   / $5.00
    Note: Mistral reasoning/thinking tokens are included in ``completion_tokens``
    and billed at the output token rate; cached prompt tokens are billed at the
    discounted cached input rate (uncached = prompt_tokens - cached_tokens).
  - Audio transcription (USD per minute):
      * voxtral-mini-transcribe-realtime*: $0.008 / min
      * voxtral-small*:                    $0.004 / min
      * voxtral-mini* (offline):           $0.0035 / min
  - Text-to-speech (USD per 1M input characters):
      * voxtral-mini-tts*:                 $13.00 / 1M chars

Pure Python stdlib (OS-free, zero GPU/network/Tk dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ChatRates",
    "UsageRecord",
    "CostSnapshot",
    "SessionCostTracker",
    "lookup_chat_rates",
    "lookup_audio_rate_per_min",
    "lookup_tts_rate_per_m_chars",
    "extract_token_usage",
    "estimate_chat_tokens",
    "compute_chat_cost_usd",
    "compute_audio_cost_usd",
    "compute_tts_cost_usd",
    "format_usd",
    "get_cost_tracker",
    "set_cost_tracker",
    "reset_session_cost",
    "record_chat_usage",
    "record_audio_usage",
    "record_tts_usage",
]


@dataclass(frozen=True)
class ChatRates:
    """USD per 1,000,000 tokens for a Mistral chat/vision model."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


# Longest-prefix-first lookup table for Mistral chat / multimodal models.
_CHAT_RATE_TABLE: Tuple[Tuple[str, ChatRates], ...] = (
    ("mistral-5-flash", ChatRates(0.21, 0.025, 0.60)),
    ("mistral-5-nano", ChatRates(0.105, 0.0125, 0.30)),
    ("mistral-5-large", ChatRates(0.70, 0.07, 2.10)),
    ("mistral-large-latest", ChatRates(0.70, 0.07, 2.10)),
    ("mistral-large-4", ChatRates(0.70, 0.07, 2.10)),
    ("mistral-large-3", ChatRates(0.50, 0.05, 1.50)),
    ("mistral-large-25", ChatRates(0.50, 0.05, 1.50)),
    ("mistral-large", ChatRates(0.70, 0.07, 2.10)),
    ("mistral-small-latest", ChatRates(0.15, 0.015, 0.60)),
    ("mistral-small-4", ChatRates(0.15, 0.015, 0.60)),
    ("mistral-small-3", ChatRates(0.10, 0.01, 0.30)),
    ("mistral-small", ChatRates(0.15, 0.015, 0.60)),
    ("mistral-medium", ChatRates(0.40, 0.04, 2.00)),
    ("magistral-medium", ChatRates(2.00, 0.20, 5.00)),
    ("magistral-small", ChatRates(0.50, 0.05, 1.50)),
)
_DEFAULT_CHAT_RATES = ChatRates(0.21, 0.025, 0.60)  # mistral-5-flash fallback

_AUDIO_REALTIME_PER_MIN = 0.008
_AUDIO_SMALL_PER_MIN = 0.004
_AUDIO_MINI_OFFLINE_PER_MIN = 0.0035
_TTS_PER_M_CHARS = 13.00


def lookup_chat_rates(model: str) -> ChatRates:
    """Resolve USD/1M token rates for a Mistral chat/vision model name."""
    norm = (model or "").strip().casefold()
    if norm:
        for prefix, rates in _CHAT_RATE_TABLE:
            if norm == prefix or norm.startswith(prefix):
                return rates
    return _DEFAULT_CHAT_RATES


def lookup_audio_rate_per_min(model: str) -> float:
    """Resolve USD/minute rate for a Mistral Voxtral STT model."""
    norm = (model or "").strip().casefold()
    if "realtime" in norm:
        return _AUDIO_REALTIME_PER_MIN
    if "small" in norm:
        return _AUDIO_SMALL_PER_MIN
    return _AUDIO_MINI_OFFLINE_PER_MIN


def lookup_tts_rate_per_m_chars(model: str) -> float:
    """Resolve USD per 1M characters for a Mistral Voxtral TTS model."""
    _ = model
    return _TTS_PER_M_CHARS


def _safe_nonneg_int(val: object) -> int:
    try:
        n = int(val)  # type: ignore[arg-type]
        return n if n > 0 else 0
    except (TypeError, ValueError):
        return 0


def _safe_nonneg_float(val: object) -> float:
    try:
        f = float(val)  # type: ignore[arg-type]
        return f if (math.isfinite(f) and f > 0.0) else 0.0
    except (TypeError, ValueError):
        return 0.0


def extract_token_usage(usage: Optional[Mapping[str, object]]) -> Tuple[int, int, int]:
    """Extract ``(prompt_tokens, cached_tokens, completion_tokens)`` from a Mistral usage dict."""
    if not isinstance(usage, Mapping):
        return 0, 0, 0
    prompt = _safe_nonneg_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
    completion = _safe_nonneg_int(usage.get("completion_tokens") or usage.get("output_tokens"))
    total = _safe_nonneg_int(usage.get("total_tokens"))
    if completion == 0 and total > prompt:
        completion = total - prompt

    cached = 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping):
        cached = _safe_nonneg_int(details.get("cached_tokens"))
    if cached == 0:
        cached = _safe_nonneg_int(
            usage.get("cached_tokens") or usage.get("prompt_cache_hit_tokens")
        )
    if cached > prompt:
        cached = prompt

    # If a provider ever reports reasoning_tokens separately outside completion_tokens
    # (detected when total_tokens >= prompt + completion + reasoning), include them.
    comp_details = usage.get("completion_tokens_details")
    reasoning = 0
    if isinstance(comp_details, Mapping):
        reasoning = _safe_nonneg_int(comp_details.get("reasoning_tokens"))
    if reasoning == 0:
        reasoning = _safe_nonneg_int(usage.get("reasoning_tokens"))
    if reasoning > 0 and total >= (prompt + completion + reasoning):
        completion += reasoning

    return prompt, cached, completion


def estimate_chat_tokens(
    messages: Optional[Sequence[Mapping[str, object]]] = None,
    *,
    prompt_chars: int = 0,
    output_chars: int = 0,
    thinking_chars: int = 0,
    image_size: Optional[Tuple[int, int]] = None,
    image_count: int = 0,
) -> Tuple[int, int]:
    """Deterministic fallback token estimator when an API call omits ``usage`` (e.g. cancelled mid-stream)."""
    total_chars = max(0, int(prompt_chars))
    imgs = max(0, int(image_count))
    if messages:
        for msg in messages:
            content = msg.get("content") if isinstance(msg, Mapping) else None
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, Sequence):
                for item in content:
                    if not isinstance(item, Mapping):
                        continue
                    itype = item.get("type")
                    if itype == "text" and isinstance(item.get("text"), str):
                        total_chars += len(item["text"])
                    elif itype == "image_url":
                        imgs += 1

    img_tokens = 0
    if imgs > 0:
        if image_size and image_size[0] > 0 and image_size[1] > 0:
            # Mistral vision encoders use 28px patch stride (~1,196 tokens at 1288x728).
            per_img = max(64, ((int(image_size[0]) + 27) // 28) * ((int(image_size[1]) + 27) // 28))
        else:
            per_img = 1024
        img_tokens = imgs * per_img

    in_tokens = (max(1, (total_chars + 3) // 4) if total_chars > 0 else 0) + img_tokens
    out_chars = max(0, int(output_chars)) + max(0, int(thinking_chars))
    out_tokens = max(1, (out_chars + 3) // 4) if out_chars > 0 else 0
    return in_tokens, out_tokens


def compute_chat_cost_usd(
    model: str,
    *,
    prompt_tokens: int,
    cached_tokens: int = 0,
    completion_tokens: int = 0,
) -> float:
    """Compute exact USD cost for one Mistral chat/vision completion."""
    rates = lookup_chat_rates(model)
    p = max(0, int(prompt_tokens))
    c = max(0, min(p, int(cached_tokens)))
    uncached = p - c
    out = max(0, int(completion_tokens))
    return (
        (uncached * rates.input_per_m)
        + (c * rates.cached_input_per_m)
        + (out * rates.output_per_m)
    ) / 1_000_000.0


def compute_audio_cost_usd(model: str, seconds: float) -> float:
    """Compute exact USD cost for one Mistral Voxtral STT transcription."""
    secs = _safe_nonneg_float(seconds)
    if secs <= 0.0:
        return 0.0
    return (secs / 60.0) * lookup_audio_rate_per_min(model)


def compute_tts_cost_usd(model: str, characters: int) -> float:
    """Compute exact USD cost for one Mistral Voxtral TTS synthesis."""
    chars = max(0, int(characters))
    if chars <= 0:
        return 0.0
    return (chars * lookup_tts_rate_per_m_chars(model)) / 1_000_000.0


def format_usd(amount: float) -> str:
    """Format a USD session cost concisely for live HUD display."""
    val = max(0.0, float(amount or 0.0))
    if val >= 1.0:
        return f"${val:.2f}"
    return f"${val:.4f}"


@dataclass(frozen=True)
class UsageRecord:
    """One billed Mistral API call recorded in the current session."""

    ts: float
    kind: str  # "chat" | "stt" | "tts"
    source: str
    model: str
    cost_usd: float
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    audio_seconds: float = 0.0
    tts_characters: int = 0
    estimated: bool = False


@dataclass(frozen=True)
class CostSnapshot:
    """Immutable snapshot of current session Mistral API usage and cost."""

    total_usd: float
    chat_usd: float
    stt_usd: float
    tts_usd: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    audio_seconds: float
    tts_characters: int
    calls: int
    estimated_calls: int
    by_source: Tuple[Tuple[str, float], ...]
    by_model: Tuple[Tuple[str, float], ...]

    def hud_text(self) -> str:
        return f"API {format_usd(self.total_usd)}"

    def breakdown_text(self) -> str:
        parts = [f"Mistral API {format_usd(self.total_usd)} ({self.calls} call{'s' if self.calls != 1 else ''})"]
        if self.chat_usd > 0 or self.prompt_tokens or self.completion_tokens:
            cache_note = f", {self.cached_tokens:,} cached" if self.cached_tokens else ""
            parts.append(
                f"LLM {format_usd(self.chat_usd)} ({self.prompt_tokens:,} in{cache_note} / {self.completion_tokens:,} out)"
            )
        if self.stt_usd > 0 or self.audio_seconds > 0:
            parts.append(f"STT {format_usd(self.stt_usd)} ({self.audio_seconds:.1f}s)")
        if self.tts_usd > 0 or self.tts_characters > 0:
            parts.append(f"TTS {format_usd(self.tts_usd)} ({self.tts_characters:,} ch)")
        if self.estimated_calls > 0:
            parts.append(f"~{self.estimated_calls} est.")
        return " · ".join(parts)


class SessionCostTracker:
    """Thread-safe accumulator for all Mistral API usage within one session."""

    MAX_HISTORY = 500

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._listeners: List[Callable[[CostSnapshot], None]] = []
        self._records: List[UsageRecord] = []
        self._total_usd = 0.0
        self._chat_usd = 0.0
        self._stt_usd = 0.0
        self._tts_usd = 0.0
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._completion_tokens = 0
        self._audio_seconds = 0.0
        self._tts_characters = 0
        self._calls = 0
        self._estimated_calls = 0
        self._by_source: Dict[str, float] = {}
        self._by_model: Dict[str, float] = {}

    def add_listener(self, fn: Callable[[CostSnapshot], None]) -> None:
        with self._lock:
            if fn not in self._listeners:
                self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[CostSnapshot], None]) -> None:
        with self._lock:
            try:
                self._listeners.remove(fn)
            except ValueError:
                pass

    def reset(self) -> CostSnapshot:
        with self._lock:
            self._records.clear()
            self._total_usd = 0.0
            self._chat_usd = 0.0
            self._stt_usd = 0.0
            self._tts_usd = 0.0
            self._prompt_tokens = 0
            self._cached_tokens = 0
            self._completion_tokens = 0
            self._audio_seconds = 0.0
            self._tts_characters = 0
            self._calls = 0
            self._estimated_calls = 0
            self._by_source.clear()
            self._by_model.clear()
            snap = self._snapshot_locked()
            listeners = list(self._listeners)
        self._notify(listeners, snap)
        return snap

    def _snapshot_locked(self) -> CostSnapshot:
        return CostSnapshot(
            total_usd=self._total_usd,
            chat_usd=self._chat_usd,
            stt_usd=self._stt_usd,
            tts_usd=self._tts_usd,
            prompt_tokens=self._prompt_tokens,
            cached_tokens=self._cached_tokens,
            completion_tokens=self._completion_tokens,
            audio_seconds=self._audio_seconds,
            tts_characters=self._tts_characters,
            calls=self._calls,
            estimated_calls=self._estimated_calls,
            by_source=tuple(sorted(self._by_source.items())),
            by_model=tuple(sorted(self._by_model.items())),
        )

    def snapshot(self) -> CostSnapshot:
        with self._lock:
            return self._snapshot_locked()

    def records(self) -> Tuple[UsageRecord, ...]:
        with self._lock:
            return tuple(self._records)

    @staticmethod
    def _notify(listeners: Sequence[Callable[[CostSnapshot], None]], snap: CostSnapshot) -> None:
        for fn in listeners:
            try:
                fn(snap)
            except Exception:
                pass

    def _append_locked(self, rec: UsageRecord) -> CostSnapshot:
        self._records.append(rec)
        if len(self._records) > self.MAX_HISTORY:
            del self._records[: len(self._records) - self.MAX_HISTORY]
        self._total_usd += rec.cost_usd
        self._calls += 1
        if rec.estimated:
            self._estimated_calls += 1
        self._by_source[rec.source] = self._by_source.get(rec.source, 0.0) + rec.cost_usd
        self._by_model[rec.model] = self._by_model.get(rec.model, 0.0) + rec.cost_usd
        return self._snapshot_locked()

    def record_chat(
        self,
        model: str,
        *,
        usage: Optional[Mapping[str, object]] = None,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        fallback_prompt_tokens: int = 0,
        fallback_completion_tokens: int = 0,
        source: str = "chat",
    ) -> UsageRecord:
        """Record token usage for one Mistral chat/vision API call."""
        estimated = False
        if usage is not None:
            p, c, o = extract_token_usage(usage)
            if p == 0 and o == 0 and (fallback_prompt_tokens > 0 or fallback_completion_tokens > 0):
                p = max(0, int(fallback_prompt_tokens))
                c = 0
                o = max(0, int(fallback_completion_tokens))
                estimated = True
        elif prompt_tokens > 0 or completion_tokens > 0:
            p = max(0, int(prompt_tokens))
            c = max(0, min(p, int(cached_tokens)))
            o = max(0, int(completion_tokens))
        else:
            p = max(0, int(fallback_prompt_tokens))
            c = 0
            o = max(0, int(fallback_completion_tokens))
            estimated = bool(p > 0 or o > 0)

        cost = compute_chat_cost_usd(
            model,
            prompt_tokens=p,
            cached_tokens=c,
            completion_tokens=o,
        )
        rec = UsageRecord(
            ts=time.time(),
            kind="chat",
            source=source or "chat",
            model=(model or "mistral-5-flash").strip(),
            cost_usd=cost,
            prompt_tokens=p,
            cached_tokens=c,
            completion_tokens=o,
            estimated=estimated,
        )
        with self._lock:
            self._chat_usd += cost
            self._prompt_tokens += p
            self._cached_tokens += c
            self._completion_tokens += o
            snap = self._append_locked(rec)
            listeners = list(self._listeners)
        self._notify(listeners, snap)
        return rec

    def record_audio(
        self,
        model: str,
        *,
        seconds: float,
        usage: Optional[Mapping[str, object]] = None,
        source: str = "stt",
        estimated: bool = False,
    ) -> UsageRecord:
        """Record audio duration usage for one Mistral Voxtral STT call/stream."""
        eff_seconds = _safe_nonneg_float(seconds)
        if isinstance(usage, Mapping):
            api_secs = _safe_nonneg_float(
                usage.get("prompt_audio_seconds")
                or usage.get("audio_seconds")
                or usage.get("duration_seconds")
            )
            if api_secs > 0.0:
                eff_seconds = api_secs
                estimated = False
        cost = compute_audio_cost_usd(model, eff_seconds)
        rec = UsageRecord(
            ts=time.time(),
            kind="stt",
            source=source or "stt",
            model=(model or "voxtral-mini-transcribe-realtime-3").strip(),
            cost_usd=cost,
            audio_seconds=eff_seconds,
            estimated=bool(estimated),
        )
        with self._lock:
            self._stt_usd += cost
            self._audio_seconds += eff_seconds
            snap = self._append_locked(rec)
            listeners = list(self._listeners)
        self._notify(listeners, snap)
        return rec

    def record_tts(
        self,
        model: str,
        *,
        characters: int,
        source: str = "tts",
        estimated: bool = False,
    ) -> UsageRecord:
        """Record character usage for one Mistral Voxtral TTS call."""
        chars = max(0, int(characters))
        cost = compute_tts_cost_usd(model, chars)
        rec = UsageRecord(
            ts=time.time(),
            kind="tts",
            source=source or "tts",
            model=(model or "voxtral-mini-tts").strip(),
            cost_usd=cost,
            tts_characters=chars,
            estimated=bool(estimated),
        )
        with self._lock:
            self._tts_usd += cost
            self._tts_characters += chars
            snap = self._append_locked(rec)
            listeners = list(self._listeners)
        self._notify(listeners, snap)
        return rec


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_TRACKER = SessionCostTracker()


def get_cost_tracker() -> SessionCostTracker:
    with _GLOBAL_LOCK:
        return _GLOBAL_TRACKER


def set_cost_tracker(tracker: SessionCostTracker) -> SessionCostTracker:
    global _GLOBAL_TRACKER
    with _GLOBAL_LOCK:
        _GLOBAL_TRACKER = tracker
        return _GLOBAL_TRACKER


def reset_session_cost() -> CostSnapshot:
    return get_cost_tracker().reset()


def record_chat_usage(
    model: str,
    *,
    usage: Optional[Mapping[str, object]] = None,
    prompt_tokens: int = 0,
    cached_tokens: int = 0,
    completion_tokens: int = 0,
    fallback_prompt_tokens: int = 0,
    fallback_completion_tokens: int = 0,
    source: str = "chat",
    tracker: Optional[SessionCostTracker] = None,
) -> UsageRecord:
    tgt = tracker if tracker is not None else get_cost_tracker()
    return tgt.record_chat(
        model,
        usage=usage,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        fallback_prompt_tokens=fallback_prompt_tokens,
        fallback_completion_tokens=fallback_completion_tokens,
        source=source,
    )


def record_audio_usage(
    model: str,
    *,
    seconds: float,
    usage: Optional[Mapping[str, object]] = None,
    source: str = "stt",
    estimated: bool = False,
    tracker: Optional[SessionCostTracker] = None,
) -> UsageRecord:
    tgt = tracker if tracker is not None else get_cost_tracker()
    return tgt.record_audio(
        model,
        seconds=seconds,
        usage=usage,
        source=source,
        estimated=estimated,
    )


def record_tts_usage(
    model: str,
    *,
    characters: int,
    source: str = "tts",
    estimated: bool = False,
    tracker: Optional[SessionCostTracker] = None,
) -> UsageRecord:
    tgt = tracker if tracker is not None else get_cost_tracker()
    return tgt.record_tts(
        model,
        characters=characters,
        source=source,
        estimated=estimated,
    )
