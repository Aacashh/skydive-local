"""Full Mistral Realtime CUA backend (Vision + RIL v1 SSE + Prompt Caching + Optional TTS).

Implements `cua_protocol.PolicyBackend` over a persistent keep-alive HTTPS
connection to `api.mistral.ai/v1/chat/completions`, streaming RIL v1 actions
token-by-token through `StreamingRilParser` with immediate socket abort on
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

from cua_protocol import (
    AgentAction,
    AgentObservation,
    RIL_SYSTEM_PROMPT,
    StreamingRilParser,
    format_observation_text,
)

API_HOST = "api.mistral.ai"
DEFAULT_MODEL = "mistral-5-flash"
NANO_MODEL = "mistral-5-nano"
FAST_VISION_MODEL = "mistral-small-latest"
TTS_MODEL = "voxtral-mini-tts"
TTS_WS_URL = "wss://api.mistral.ai/v1/audio/speech/realtime?model=" + TTS_MODEL
REASONING_TIERS: Tuple[str, ...] = ("none", "minimal", "low")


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


class MistralRealtimePolicy:
    """Mistral 5 multimodal streaming RIL v1 PolicyBackend with keep-alive + prefix caching."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        max_tokens: int = 256,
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
        self.session_id = session_id or ("skydive-cua-" + secrets.token_hex(8))
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.include_ui = bool(include_ui)
        self.probe_reasoning = bool(probe_reasoning)
        self.reasoning_effort: Optional[str] = reasoning_effort
        self._reasoning_probed = reasoning_effort is not None
        self._connection_factory = connection_factory or (
            lambda host, t: http.client.HTTPSConnection(host, timeout=t)
        )
        self._lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._conn: Optional[http.client.HTTPSConnection] = None
        self._active_conn: Optional[http.client.HTTPSConnection] = None
        self._closed = threading.Event()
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
            conn = self._connection_factory(API_HOST, self.timeout)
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

    def _build_messages(self, obs: AgentObservation) -> List[Dict[str, object]]:
        # Keep the system prompt byte-identical across every turn so Mistral's
        # 64-token block prefix cache hits reliably via `prompt_cache_key`.
        text_block = format_observation_text(obs, include_ui=self.include_ui)
        if obs.frame is not None and obs.frame.jpeg_b64:
            user_content: object = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + obs.frame.jpeg_b64},
                },
                {"type": "text", "text": text_block},
            ]
        else:
            user_content = text_block
        return [
            {"role": "system", "content": RIL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def _build_body(self, obs: AgentObservation) -> Dict[str, object]:
        body: Dict[str, object] = {
            "model": self.model,
            "messages": self._build_messages(obs),
            "stream": True,
            "max_tokens": self.max_tokens,
            "stop": ["»"],
            "prompt_cache_key": self.session_id,
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        elif not self.model.startswith("mistral-5"):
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
                    conn.request("POST", "/v1/chat/completions", json.dumps(probe_body).encode("utf-8"), headers)
                    resp = conn.getresponse()
                    self._drain_response(resp)
                    if resp.status == 200:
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

        payload = json.dumps(self._build_body(obs)).encode("utf-8")
        started = time.perf_counter()
        first_token_at: Optional[float] = None
        usage: Optional[dict] = None
        raw_parts: List[str] = []

        with self._lock:
            for attempt in range(2):
                if stop.is_set() or self._closed.is_set():
                    raise RuntimeError("Cancelled")
                parser = StreamingRilParser()
                emitted_count = 0
                raw_parts.clear()
                finish_reason = None
                conn = self._get_conn()
                with self._active_lock:
                    self._active_conn = conn
                try:
                    conn.request("POST", "/v1/chat/completions", payload, self._headers())
                    resp = conn.getresponse()
                    if resp.status != 200:
                        err = resp.read(8192).decode("utf-8", "replace")
                        self._drop_conn()
                        raise RuntimeError(f"Mistral CUA returned HTTP {resp.status}: {err[:240]}")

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
                            usage = event["usage"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = _extract_delta_text(choice.get("delta"))
                        if delta:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            raw_parts.append(delta)
                            newly = parser.feed(delta)
                            for act in newly:
                                emitted_count += 1
                                if on_action is not None and not stop.is_set():
                                    on_action(act)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]

                    if hasattr(resp, "isclosed") and not resp.isclosed():
                        self._drain_response(resp)

                    # Because we pass stop=["»"], Mistral trims the closing `»` from the
                    # streamed delta. Feed the closing delimiter if body opened cleanly.
                    if not parser.done and raw_parts and finish_reason in (None, "stop", "stop_sequence"):
                        joined = "".join(raw_parts)
                        if "«" in joined or "<<" in joined:
                            closing = ">>" if ("<<" in joined and "«" not in joined) else "»"
                            newly = parser.feed(closing)
                            for act in newly:
                                emitted_count += 1
                                if on_action is not None and not stop.is_set():
                                    on_action(act)

                    actions = parser.finish()
                    total_ms = round((time.perf_counter() - started) * 1000, 2)
                    ttft_ms = round((first_token_at - started) * 1000, 2) if first_token_at else total_ms
                    self.last_stats = {
                        "backend": "mistral_cua",
                        "model": self.model,
                        "reasoning_effort": self.reasoning_effort,
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                        "raw_ril": "".join(raw_parts),
                        "action_count": len(actions),
                        "streamed_count": emitted_count,
                        "usage": usage,
                        "prompt_cache_key": self.session_id,
                    }
                    return actions
                except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
                    self._drop_conn()
                    if attempt == 1 or emitted_count > 0:
                        raise
                except Exception:
                    self._drop_conn()
                    raise
                finally:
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
            if buf and not self._stop_event.is_set():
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
            if data and not self._stop_event.is_set():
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
