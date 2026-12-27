"""Full Mistral Realtime CUA backend (Vision + RIL v1 SSE + Prompt Caching + Optional TTS).

Implements `cua_protocol.PolicyBackend` over a persistent keep-alive HTTPS
connection to `api.mistral.ai/v1/chat/completions`, streaming responses
and validating each RIL block before dispatch, with immediate socket abort on
`cancel_inflight()`.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import secrets
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from cua_protocol import (
    AgentAction,
    AgentObservation,
    RIL_SYSTEM_PROMPT,
    StreamingRilParser,
    format_observation_text,
)
from app.api_cost import (
    estimate_chat_tokens,
    record_chat_usage,
    record_tts_usage,
)

API_HOST = "api.mistral.ai"
DEFAULT_CHAT_PATH = "/v1/chat/completions"
DEFAULT_MODEL = "mistral-5-flash"
NANO_MODEL = "mistral-5-nano"
FAST_VISION_MODEL = "mistral-small-latest"
TTS_MODEL = "voxtral-mini-tts"
TTS_WS_URL = "wss://api.mistral.ai/v1/audio/speech/realtime?model=" + TTS_MODEL
REASONING_TIERS: Tuple[str, ...] = ("none", "minimal", "low")
_TRANSIENT_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})


def _parse_endpoint_url(base_url: Optional[str]) -> Tuple[str, Optional[int], str, bool]:
    """Validate and parse optional external OpenAI-compatible base_url."""
    raw = (base_url or "").strip()
    if not raw:
        return API_HOST, None, DEFAULT_CHAT_PATH, True
    parts = urlsplit(raw)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").strip()
    if not host:
        raise ValueError(f"Invalid MISTRAL_CUA_BASE_URL: {raw!r}")
    is_local = host in ("127.0.0.1", "localhost", "::1")
    if scheme not in ("https", "http") or (scheme == "http" and not is_local):
        raise ValueError("MISTRAL_CUA_BASE_URL must use https:// (or http:// for localhost).")
    path = (parts.path or "").rstrip("/")
    if not path:
        path = DEFAULT_CHAT_PATH
    elif not path.endswith("/chat/completions"):
        path = path + "/chat/completions"
    return host, parts.port, path, (scheme == "https")


def _extract_delta_text(delta: object) -> str:
    """Extract plain text content from an SSE delta (ignoring thinking chunks)."""
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _count_thinking_chars(delta: object) -> int:
    """Count hidden reasoning/thinking characters in an SSE delta for telemetry."""
    if not isinstance(delta, dict):
        return 0
    total = 0
    for key in ("reasoning_content", "thinking"):
        val = delta.get(key)
        if isinstance(val, str):
            total += len(val)
    content = delta.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "thinking":
                text = item.get("thinking")
                if isinstance(text, str):
                    total += len(text)
                elif isinstance(text, list):
                    for chunk in text:
                        if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                            total += len(chunk["text"])
    return total


class MistralRealtimePolicy:
    """Mistral 5 multimodal streaming RIL v1 PolicyBackend with keep-alive + prefix caching."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        base_url: Optional[str] = None,
        early_stream: Optional[bool] = None,
        adaptive_effort: bool = True,
        session_id: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 20.0,
        include_ui: bool = True,
        probe_reasoning: bool = True,
        reasoning_effort: Optional[str] = None,
        connection_factory: Optional[Callable[[str, float], http.client.HTTPSConnection]] = None,
    ) -> None:
        if api_key is None:
            from app.mistral_voice import configured_key
            api_key = configured_key()
        self.api_key = (api_key or "").strip()
        self.model = (model or os.getenv("MISTRAL_CUA_MODEL") or DEFAULT_MODEL).strip()
        fb_raw = fallback_model if fallback_model is not None else os.getenv("MISTRAL_CUA_FALLBACK_MODEL", "")
        self.fallback_model: Optional[str] = fb_raw.strip() or None
        env_base = base_url if base_url is not None else os.getenv("MISTRAL_CUA_BASE_URL", "")
        self.api_host, self.api_port, self.chat_path, self.use_tls = _parse_endpoint_url(env_base)
        if early_stream is None:
            self.early_stream = os.getenv("MISTRAL_CUA_EARLY_STREAM", "").strip().lower() in ("1", "true", "yes", "on")
        else:
            self.early_stream = bool(early_stream)
        self.adaptive_effort = bool(adaptive_effort)
        self.session_id = session_id or ("skydive-cua-" + secrets.token_hex(8))
        if max_tokens is None:
            self.max_tokens = 1536 if self._is_reasoning_model(self.model) else 256
        else:
            self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.include_ui = bool(include_ui)
        self.probe_reasoning = bool(probe_reasoning)
        self.reasoning_effort: Optional[str] = reasoning_effort
        self._reasoning_probed = reasoning_effort is not None
        self._custom_factory = connection_factory is not None
        if connection_factory is not None:
            self._connection_factory = connection_factory
        elif self.use_tls:
            port = self.api_port
            self._connection_factory = (
                (lambda host, t: http.client.HTTPSConnection(host, port=port, timeout=t))
                if port is not None
                else (lambda host, t: http.client.HTTPSConnection(host, timeout=t))
            )
        else:
            port = self.api_port or 80
            self._connection_factory = lambda host, t: http.client.HTTPConnection(host, port=port, timeout=t)
        self._lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._conn: Optional[http.client.HTTPSConnection] = None
        self._active_conn: Optional[http.client.HTTPSConnection] = None
        self._closed = threading.Event()
        self._include_stream_options = True
        self.last_stats: Dict[str, object] = {}

    def _validate_key(self) -> None:
        if not self.api_key or not self.api_key.isascii() or not self.api_key.isprintable() or " " in self.api_key:
            raise ValueError("Configure a valid MISTRAL_API_KEY for Mistral Realtime CUA.")

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "keep-alive",
        }

    def _drain_response(self, resp) -> None:
        """Drain remaining HTTP/1.1 chunked terminator bytes so keep-alive stays idle."""
        try:
            resp.read()
        except Exception:
            self._drop_conn()
            return
        if hasattr(resp, "isclosed") and not resp.isclosed():
            self._drop_conn()

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn = self._conn
        if conn is not None:
            prev_resp = getattr(conn, "_HTTPConnection__response", None)
            if prev_resp is not None and hasattr(prev_resp, "isclosed") and not prev_resp.isclosed():
                self._drop_conn()
                conn = None
        if conn is None:
            conn = self._connection_factory(self.api_host, self.timeout)
            self._conn = conn
        else:
            conn.timeout = self.timeout
            if getattr(conn, "sock", None) is not None:
                try:
                    conn.sock.settimeout(self.timeout)
                except OSError:
                    pass
        return conn

    def _drop_conn(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _build_messages(self, obs: AgentObservation, *, repair_note: str = "") -> List[Dict[str, object]]:
        # Keep the system prompt byte-identical across every turn so Mistral's
        # 64-token block prefix cache hits reliably via `prompt_cache_key`.
        text_block = format_observation_text(obs, include_ui=self.include_ui)
        if obs.resume_context and obs.goal.startswith("Type "):
            text_block += '\nRespond only with «type!"value"» using the actual value, or «ask!"Please clarify"».'
        if repair_note:
            text_block = text_block + "\n" + repair_note
        if obs.frame is not None and obs.frame.jpeg_b64:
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

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        return (model_name or "").startswith(("mistral-5", "mistral-small-4", "mistral-large-4", "magistral"))

    def _effective_reasoning_effort(
        self,
        eff_model: str,
        obs: AgentObservation,
        *,
        force_low: bool = False,
    ) -> Optional[str]:
        if not self._is_reasoning_model(eff_model):
            return None
        if force_low:
            if eff_model.startswith("mistral-5"):
                return "low"
            if self.reasoning_effort in ("high", "max"):
                return "low"
            return self.reasoning_effort
        if self.adaptive_effort and eff_model.startswith("mistral-5") and getattr(obs, "recovery_hint", ""):
            return "high"
        return self.reasoning_effort

    def _build_body(
        self,
        obs: AgentObservation,
        *,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        repair_note: str = "",
        force_low_effort: bool = False,
    ) -> Dict[str, object]:
        eff_model = model_override or self.model
        body: Dict[str, object] = {
            "model": eff_model,
            "messages": self._build_messages(obs, repair_note=repair_note),
            "stream": True,
            "max_tokens": int(self.max_tokens if max_tokens is None else max_tokens),
            "stop": ["»"],
            "prompt_cache_key": self.session_id,
        }
        if self._include_stream_options:
            body["stream_options"] = {"include_usage": True}
        eff_effort = self._effective_reasoning_effort(eff_model, obs, force_low=force_low_effort)
        if eff_effort is not None:
            body["reasoning_effort"] = eff_effort
        elif not eff_model.startswith("mistral-5"):
            body["temperature"] = 0
        return body

    def _probe_reasoning_effort(self, stop: threading.Event) -> Optional[str]:
        """Select lowest supported reasoning_effort without wasted probe calls on Mistral 5."""
        if self.model.startswith("mistral-5"):
            # Mistral 5 Flash/Nano support ['low', 'high', 'max'] and reject 'none'/'minimal'.
            return "low"
        if not self.model.startswith(("mistral-small-4", "mistral-large-4", "magistral")):
            return None
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        for tier in REASONING_TIERS:
            if stop.is_set() or self._closed.is_set():
                return self.reasoning_effort
            probe_body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": RIL_SYSTEM_PROMPT},
                    {"role": "user", "content": "Reply with «done»."},
                ],
                "max_tokens": 6,
                "reasoning_effort": tier,
                "prompt_cache_key": self.session_id,
            }
            with self._lock:
                conn = self._get_conn()
                with self._active_lock:
                    self._active_conn = conn
                try:
                    conn.request("POST", self.chat_path, json.dumps(probe_body).encode("utf-8"), headers)
                    resp = conn.getresponse()
                    raw_probe = b""
                    try:
                        raw_probe = resp.read()
                    except Exception:
                        self._drop_conn()
                    if hasattr(resp, "isclosed") and not resp.isclosed():
                        self._drop_conn()
                    if resp.status == 200:
                        probe_usage = None
                        try:
                            parsed_probe = json.loads(raw_probe.decode("utf-8", "replace"))
                            if isinstance(parsed_probe, dict):
                                probe_usage = parsed_probe.get("usage")
                        except Exception:
                            probe_usage = None
                        fb_in, fb_out = estimate_chat_tokens(probe_body["messages"], output_chars=8)
                        record_chat_usage(
                            self.model,
                            usage=probe_usage,
                            fallback_prompt_tokens=fb_in,
                            fallback_completion_tokens=fb_out,
                            source="cua_probe",
                        )
                        return tier
                    if resp.status in (400, 422):
                        # Tier unsupported (e.g. `none` rejected on reasoning build); try next tier.
                        continue
                    self._drop_conn()
                    if resp.status in (401, 403):
                        raise RuntimeError(f"Mistral API authentication failed (HTTP {resp.status}).")
                    return "low"
                except RuntimeError:
                    raise
                except Exception:
                    self._drop_conn()
                    return "low"
                finally:
                    with self._active_lock:
                        if self._active_conn is conn:
                            self._active_conn = None
        return None

    def prewarm_connection(self) -> None:
        """Non-fatal TCP/TLS pre-connect so Turn 1 skips handshake latency (sends 0 HTTP bytes)."""
        if self._custom_factory or self._closed.is_set():
            return
        try:
            with self._lock:
                conn = self._get_conn()
                if getattr(conn, "sock", None) is None and isinstance(conn, (http.client.HTTPSConnection, http.client.HTTPConnection)):
                    conn.connect()
        except Exception:
            self._drop_conn()

    def warm(self, stop: threading.Event) -> None:
        self._validate_key()
        if stop.is_set() or self._closed.is_set():
            return
        if not self._reasoning_probed:
            if self.probe_reasoning:
                self.reasoning_effort = self._probe_reasoning_effort(stop)
            elif self.model.startswith("mistral-5"):
                self.reasoning_effort = "low"
            self._reasoning_probed = True
        self.prewarm_connection()

    @staticmethod
    def _retry_after_s(resp, default_s: float) -> float:
        try:
            hdr = resp.getheader("Retry-After") if hasattr(resp, "getheader") else None
            if hdr:
                val = float(hdr.strip())
                return max(0.2, min(3.0, val))
        except Exception:
            pass
        return default_s

    def decide(
        self,
        obs: AgentObservation,
        stop: threading.Event,
        on_action: Optional[Callable[[AgentAction], None]] = None,
    ) -> List[AgentAction]:
        self._validate_key()
        if stop.is_set() or self._closed.is_set():
            raise RuntimeError("Cancelled")
        if not self._reasoning_probed:
            self.warm(stop)
            if stop.is_set() or self._closed.is_set():
                raise RuntimeError("Cancelled")

        req_max_tokens = self.max_tokens
        repair_note = ""
        force_low_effort = False
        started = time.perf_counter()
        first_token_at: Optional[float] = None
        usage: Optional[dict] = None
        raw_parts: List[str] = []
        total_thinking_chars = 0
        total_cost_usd = 0.0
        eff_model = self.model
        fallback_used = False
        transient_retries = 0
        ril_retried = False
        image_wh = (obs.frame.width, obs.frame.height) if obs.frame is not None else None

        with self._lock:
            for _attempt in range(5):
                if stop.is_set() or self._closed.is_set():
                    raise RuntimeError("Cancelled")
                body = self._build_body(
                    obs,
                    model_override=eff_model,
                    max_tokens=req_max_tokens,
                    repair_note=repair_note,
                    force_low_effort=force_low_effort,
                )
                payload = json.dumps(body).encode("utf-8")
                parser = StreamingRilParser()
                emitted_actions: List[AgentAction] = []
                emitted_count = 0
                raw_parts.clear()
                finish_reason = None
                attempt_usage: Optional[dict] = None
                attempt_thinking_chars = 0
                got_200 = False
                cost_recorded = False
                conn = self._get_conn()
                with self._active_lock:
                    self._active_conn = conn

                def _record_attempt_usage() -> None:
                    nonlocal cost_recorded, total_cost_usd
                    if cost_recorded or not got_200:
                        return
                    cost_recorded = True
                    out_chars = sum(len(p) for p in raw_parts)
                    fb_in, fb_out = estimate_chat_tokens(
                        body.get("messages"),
                        output_chars=out_chars,
                        thinking_chars=attempt_thinking_chars,
                        image_size=image_wh,
                    )
                    rec = record_chat_usage(
                        eff_model,
                        usage=attempt_usage,
                        fallback_prompt_tokens=fb_in,
                        fallback_completion_tokens=fb_out,
                        source="cua",
                    )
                    total_cost_usd += rec.cost_usd

                try:
                    conn.request("POST", self.chat_path, payload, self._headers())
                    resp = conn.getresponse()
                    if resp.status != 200:
                        err = resp.read(8192).decode("utf-8", "replace")
                        retry_s = self._retry_after_s(resp, 0.25 if transient_retries == 0 else 0.75)
                        self._drop_conn()
                        if (
                            resp.status in (400, 422)
                            and self._include_stream_options
                            and "stream_options" in err.lower()
                            and emitted_count == 0
                        ):
                            self._include_stream_options = False
                            continue
                        if resp.status in _TRANSIENT_HTTP_STATUS and emitted_count == 0:
                            if transient_retries < 2:
                                transient_retries += 1
                                if stop.wait(retry_s):
                                    raise RuntimeError("Cancelled")
                                continue
                            if self.fallback_model and eff_model != self.fallback_model:
                                eff_model = self.fallback_model
                                fallback_used = True
                                transient_retries = 0
                                continue
                        raise RuntimeError(f"Mistral CUA returned HTTP {resp.status}: {err[:240]}")

                    got_200 = True
                    use_early = self.early_stream and on_action is not None
                    while True:
                        if stop.is_set() or self._closed.is_set():
                            self._drop_conn()
                            raise RuntimeError("Cancelled")
                        line = resp.readline(65537)
                        if not line:
                            break
                        stripped = line.strip()
                        if not stripped or stripped.startswith(b":"):
                            continue
                        if not stripped.startswith(b"data:"):
                            continue
                        raw = stripped[5:].strip()
                        if raw == b"[DONE]":
                            self._drain_response(resp)
                            break
                        event = json.loads(raw)
                        if event.get("usage"):
                            attempt_usage = event["usage"]
                            usage = attempt_usage
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta_obj = choice.get("delta")
                        t_chars = _count_thinking_chars(delta_obj)
                        attempt_thinking_chars += t_chars
                        total_thinking_chars += t_chars
                        delta = _extract_delta_text(delta_obj)
                        if delta:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            raw_parts.append(delta)
                            if use_early and not stop.is_set():
                                for act in parser.feed(delta):
                                    emitted_actions.append(act)
                                    emitted_count += 1
                                    on_action(act)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]

                    if hasattr(resp, "isclosed") and not resp.isclosed():
                        self._drain_response(resp)

                    _record_attempt_usage()

                    joined = "".join(raw_parts)
                    try:
                        if not use_early:
                            parser.feed(joined)
                        # Only a normal stop can strip the requested closing delimiter.
                        if not parser.done and finish_reason in ("stop", "stop_sequence") and "«" in joined:
                            tail_acts = parser.feed("»")
                            if use_early:
                                for act in tail_acts:
                                    emitted_actions.append(act)
                                    emitted_count += 1
                                    if not stop.is_set():
                                        on_action(act)
                        finished_acts = parser.finish()
                        actions = list(finished_acts)
                    except ValueError as exc:
                        if use_early and emitted_count > 0:
                            # Never retry & duplicate actions that already executed!
                            actions = emitted_actions
                        elif not ril_retried:
                            ril_retried = True
                            usage = None
                            if obs.resume_context:
                                repair_note = ('Invalid response. Return ONLY a complete RIL action. '
                                               'For example: «type!"Example University"». Use the actual field value.')
                            if finish_reason == "length" or not joined.strip():
                                req_max_tokens = max(2048, self.max_tokens)
                                force_low_effort = True
                                if not joined.strip():
                                    repair_note = "Output ONLY one valid RIL command in «...» now; do not leave empty."
                            continue
                        else:
                            reason = finish_reason if finish_reason in ("length", "stop", "stop_sequence") else "other"
                            raise ValueError(
                                f"Invalid RIL after retry (finish={reason}, chars={len(joined)}). No input this step."
                            ) from exc

                    if use_early:
                        for act in actions[emitted_count:]:
                            emitted_count += 1
                            if not stop.is_set():
                                on_action(act)
                    else:
                        for act in actions:
                            emitted_count += 1
                            if on_action is not None and not stop.is_set():
                                on_action(act)
                    total_ms = round((time.perf_counter() - started) * 1000, 2)
                    ttft_ms = round((first_token_at - started) * 1000, 2) if first_token_at else total_ms
                    self.last_stats = {
                        "backend": "mistral_cua",
                        "model": eff_model,
                        "reasoning_effort": self._effective_reasoning_effort(eff_model, obs, force_low=force_low_effort),
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                        "raw_ril": joined,
                        "action_count": len(actions),
                        "streamed_count": emitted_count,
                        "thinking_chars": total_thinking_chars,
                        "usage": usage,
                        "cost_usd": total_cost_usd,
                        "prompt_cache_key": self.session_id,
                        "fallback_used": fallback_used,
                    }
                    return actions
                except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
                    self._drop_conn()
                    if emitted_count > 0 or transient_retries >= 1:
                        raise
                    transient_retries += 1
                except Exception:
                    self._drop_conn()
                    raise
                finally:
                    _record_attempt_usage()
                    with self._active_lock:
                        if self._active_conn is conn:
                            self._active_conn = None

        raise RuntimeError("Mistral CUA request failed")

    def cancel_inflight(self) -> None:
        with self._active_lock:
            conn = self._active_conn
        if conn is not None:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        self._closed.set()
        self.cancel_inflight()
        with self._lock:
            self._drop_conn()


class MistralRealtimeTTS:
    """Optional non-blocking Voxtral TTS speaker gated by `mic_gate` for half-duplex voice."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: str = TTS_MODEL,
        voice: str = "en_neutral",
        sample_rate: int = 24000,
        mic_gate: Optional[threading.Event] = None,
        connect_fn=None,
        player_fn=None,
        connection_factory=None,
    ) -> None:
        if api_key is None:
            from app.mistral_voice import configured_key
            api_key = configured_key()
        self.api_key = (api_key or "").strip()
        self.model = model
        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.mic_gate = mic_gate if mic_gate is not None else threading.Event()
        self._connect_fn = connect_fn
        self._player_fn = player_fn
        self._connection_factory = connection_factory or (
            lambda host, t: http.client.HTTPSConnection(host, timeout=t)
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def stop(self) -> None:
        self._stop_event.set()
        self.mic_gate.clear()

    def _play_pcm(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self._stop_event.is_set():
            return
        if self._player_fn is not None:
            self._player_fn(pcm_bytes, self.sample_rate)
            return
        try:
            import numpy as np
            import sounddevice as sd
            samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
            sd.play(samples, samplerate=self.sample_rate, blocking=True)
        except Exception:
            pass

    def _speak_ws(self, text: str) -> bool:
        connect_fn = self._connect_fn
        if connect_fn is None:
            from websockets.sync.client import connect as connect_fn
        url = "wss://api.mistral.ai/v1/audio/speech/realtime?model=" + self.model
        with connect_fn(
            url,
            additional_headers={"Authorization": "Bearer " + self.api_key},
            open_timeout=5,
            close_timeout=0.2,
            compression=None,
        ) as sock:
            sock.send(json.dumps({
                "type": "speech.create",
                "input": text,
                "voice": self.voice,
                "response_format": "pcm",
                "sample_rate": self.sample_rate,
            }))
            buf = bytearray()
            while not self._stop_event.is_set():
                try:
                    raw = sock.recv(timeout=3.0)
                except TimeoutError:
                    break
                if isinstance(raw, bytes):
                    buf.extend(raw)
                    continue
                event = json.loads(raw)
                etype = event.get("type")
                if etype in ("audio.delta", "speech.audio.delta") and event.get("audio"):
                    buf.extend(base64.b64decode(event["audio"]))
                elif etype in ("audio.done", "speech.done", "response.done"):
                    break
                elif etype == "error":
                    return False
            if buf:
                record_tts_usage(self.model, characters=len(text), source="tts_ws")
                if not self._stop_event.is_set():
                    self._play_pcm(bytes(buf))
                    return True
            return False

    def _speak_rest(self, text: str) -> bool:
        conn = self._connection_factory(API_HOST, 10.0)
        try:
            body = json.dumps({
                "model": self.model,
                "input": text,
                "voice": self.voice,
                "response_format": "pcm",
            }).encode("utf-8")
            conn.request("POST", "/v1/audio/speech", body, {
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            })
            resp = conn.getresponse()
            if resp.status != 200:
                return False
            data = resp.read(4_000_000)
            if data:
                record_tts_usage(self.model, characters=len(text), source="tts_rest")
                if not self._stop_event.is_set():
                    self._play_pcm(data)
                    return True
            return False
        except Exception:
            return False
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def speak(self, text: str, *, blocking: bool = False) -> None:
        """Speak short clarification/completion text while gating the mic."""
        clean = (text or "").strip()
        if not clean or not self.api_key:
            return
        self._stop_event.clear()

        def _worker() -> None:
            self.mic_gate.set()
            try:
                ok = False
                try:
                    ok = self._speak_ws(clean)
                except Exception:
                    ok = False
                if not ok and not self._stop_event.is_set():
                    self._speak_rest(clean)
            finally:
                if not self._stop_event.is_set():
                    time.sleep(0.12)
                self.mic_gate.clear()

        if blocking:
            _worker()
            return
        with self._lock:
            t = threading.Thread(target=_worker, name="mistral-tts", daemon=True)
            self._thread = t
            t.start()
