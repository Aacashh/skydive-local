"""Microphone streaming over Mistral's realtime speech-to-text endpoint."""
import base64
from contextlib import closing
import json
import re
import threading
import time

from app.api_cost import record_audio_usage
from app.mistral_voice import SpeechError
from app.quick_commands import pending_media_verb, quick_command

MODEL = "voxtral-mini-transcribe-realtime-3"
URL = "wss://api.mistral.ai/v1/audio/transcriptions/realtime?model=" + MODEL
RECORD_SECONDS = 20
DICTATION_RECORD_SECONDS = 60
DEFAULT_CONTEXT_BIAS = (
    "WhatsApp", "Notepad", "Calculator", "Paint", "Brave", "Chrome", "Edge",
    "YouTube", "LinkedIn", "incognito", "private window", "scroll", "copy", "paste",
)
BARGE_IN_RE = re.compile(
    r"^\s*(?:(?:please|hey|ok|okay)[,\s]+)*"
    r"(no[,\s]+stop|stop(?:\s+listening|\s+the\s+agent|\s+now)?|"
    r"pause(?:\s+listening|\s+the\s+agent|\s+agent)?|"
    r"cancel(?:\s+that)?|abort(?:\s+that)?|halt|never\s*mind|hold\s+on)\b",
    re.I,
)


class TransientVoxtralError(SpeechError):
    """Retryable/fallback-able Voxtral WebSocket timeout or disconnect error."""
    retryable = True
    code = "voxtral_transient"


def _validate_key(key):
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise SpeechError("Configure your Mistral API key to use Speak.")


def detect_barge_in(text, *, partial=False):
    """Return normalized barge-in token ('stop'|'pause'|'cancel'|'never mind') or ''."""
    if not text:
        return ""
    m = BARGE_IN_RE.match(text.strip())
    if not m:
        return ""
    token = re.sub(r"\s+", " ", m.group(1).lower())
    phrase = text.strip()[m.start(1):]
    if quick_command(phrase) or (partial and pending_media_verb(phrase)):
        return ""
    if token.startswith("never"):
        return "never mind"
    if token.startswith("pause"):
        return "pause"
    if token.startswith("hold"):
        return "pause"
    if token.startswith("no ") or token.startswith("no,") or token.startswith("stop"):
        return "stop"
    if token.startswith("cancel"):
        return "cancel"
    if token.startswith("abort"):
        return "abort"
    return token


class RealtimeSession:
    """Persistent, auto-reconnecting Voxtral Realtime 3 WebSocket session.

    Keeps a warm WebSocket authenticated and pre-configured across turns so the
    next speech utterance starts streaming with near-zero connection latency.
    Supports dynamic `context_bias` updates and immediate barge-in detection on
    `transcription.text.delta` events.
    """

    def __init__(self, key, *, model=MODEL, sample_rate=None, language="en",
                 target_streaming_delay_ms=320, context_bias=DEFAULT_CONTEXT_BIAS,
                 connect_fn=None, auto_prewarm=True):
        _validate_key(key)
        self.key = key
        self.model = model
        self.url = "wss://api.mistral.ai/v1/audio/transcriptions/realtime?model=" + model
        self._sample_rate = sample_rate
        self.language = language
        self.target_streaming_delay_ms = int(target_streaming_delay_ms)
        self._context_bias = self._sanitize_bias(context_bias)
        self._connect_fn = connect_fn
        self._auto_prewarm = auto_prewarm
        self._lock = threading.Lock()
        self._socket = None
        self._configured_bias = None
        self._closed = threading.Event()
        self._dictation_mode = threading.Event()
        self._prewarm_thread = None
        self._prewarming = False
        if self._auto_prewarm:
            self._prewarm_async()

    def set_dictation_mode(self, active: bool) -> None:
        if active:
            self._dictation_mode.set()
        else:
            self._dictation_mode.clear()

    def is_dictation_mode(self) -> bool:
        return self._dictation_mode.is_set()

    @staticmethod
    def _sanitize_bias(terms):
        if not terms:
            return ()
        out = []
        seen = set()
        for t in terms:
            if not isinstance(t, str):
                continue
            s = t.strip()
            if not s or len(s) > 48 or not s.isprintable():
                continue
            k = s.casefold()
            if k not in seen:
                seen.add(k)
                out.append(s)
            if len(out) >= 24:
                break
        return tuple(out)

    @property
    def sample_rate(self):
        if self._sample_rate is None:
            from app.pipeline import RATE
            self._sample_rate = RATE
        return self._sample_rate

    def _open_socket(self):
        connect_fn = self._connect_fn
        if connect_fn is None:
            from websockets.sync.client import connect as connect_fn
        sock = connect_fn(
            self.url,
            additional_headers={"Authorization": "Bearer " + self.key},
            open_timeout=8,
            close_timeout=0.2,
            compression=None,
        )
        try:
            event = json.loads(sock.recv(timeout=5))
            if event.get("type") != "session.created":
                raise SpeechError("Voxtral did not start a voice session.")
            bias = self._context_bias
            self._send_session_update(sock, bias)
            return sock, bias
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise

    def _send_session_update(self, sock, bias):
        session_cfg = {
            "audio_format": {"encoding": "pcm_s16le", "sample_rate": self.sample_rate},
            "language": self.language,
            "target_streaming_delay_ms": self.target_streaming_delay_ms,
        }
        if bias:
            session_cfg["context_bias"] = list(bias)
        sock.send(json.dumps({"type": "session.update", "session": session_cfg}))
        event = json.loads(sock.recv(timeout=5))
        if event.get("type") == "error":
            raise SpeechError("Voxtral rejected realtime session update.")
        if event.get("type") != "session.updated":
            raise SpeechError("Voxtral did not confirm realtime session settings.")

    def warm(self):
        """Ensure a warm, configured WebSocket is ready."""
        if self._closed.is_set():
            return
        with self._lock:
            if self._socket is not None:
                return
            sock, bias = self._open_socket()
            self._socket = sock
            self._configured_bias = bias

    def _prewarm_async(self):
        if not self._auto_prewarm or self._closed.is_set():
            return
        with self._lock:
            if self._socket is not None or self._prewarming:
                return
            self._prewarming = True

        def _bg():
            try:
                self.warm()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._prewarming = False

        t = threading.Thread(target=_bg, name="voxtral-prewarm", daemon=True)
        self._prewarm_thread = t
        t.start()

    def update_context(self, context_bias):
        """Update dynamic context_bias (e.g. active app + visible control names)."""
        clean = self._sanitize_bias(context_bias)
        with self._lock:
            self._context_bias = clean
            if self._socket is not None and clean != self._configured_bias:
                try:
                    self._send_session_update(self._socket, clean)
                    self._configured_bias = clean
                except Exception:
                    try:
                        self._socket.close()
                    except Exception:
                        pass
                    self._socket = None
                    self._configured_bias = None

    def _acquire_socket(self, context_bias=None):
        if context_bias is not None:
            clean = self._sanitize_bias(context_bias)
            with self._lock:
                self._context_bias = clean
        with self._lock:
            sock = self._socket
            bias = self._configured_bias
            desired = self._context_bias
            self._socket = None
            self._configured_bias = None
        if sock is not None:
            if desired != bias:
                try:
                    self._send_session_update(sock, desired)
                except Exception:
                    try:
                        sock.close()
                    except Exception:
                        pass
                    sock = None
        if sock is None:
            sock, _ = self._open_socket()
        return sock

    def transcribe_turn(self, blocks, stop, *, partial=None, on_barge_in=None,
                        context_bias=None, finish=None, status=None, retries=1,
                        max_seconds=None, on_error=None):
        """Stream one utterance over the warm session, auto-reconnecting once on drop."""
        import numpy as np
        last_exc = None
        buffered_pcm = bytearray()
        eff_max_seconds = float(
            max_seconds if max_seconds is not None
            else (DICTATION_RECORD_SECONDS if self.is_dictation_mode() else RECORD_SECONDS)
        )
        max_buffer_bytes = int(self.sample_rate * 2 * eff_max_seconds)
        for attempt in range(retries + 1):
            if stop.is_set() or self._closed.is_set():
                return ""
            sock = None
            sent_pcm_bytes = 0
            done_usage = None
            try:
                sock = self._acquire_socket(context_bias=context_bias)
                accum = ""
                barge_fired = False
                done_text = None

                def send(kind, **data):
                    sock.send(json.dumps({"type": kind, **data}))

                def send_audio(pcm_bytes):
                    nonlocal sent_pcm_bytes
                    if not pcm_bytes:
                        return
                    send("input_audio.append", audio=base64.b64encode(pcm_bytes).decode("ascii"))
                    sent_pcm_bytes += len(pcm_bytes)

                def handle_event(event):
                    nonlocal accum, barge_fired, done_text, done_usage
                    etype = event.get("type")
                    if etype == "error":
                        raise SpeechError("Voxtral could not continue the voice session.")
                    if etype == "transcription.text.delta" and isinstance(event.get("text"), str):
                        delta = event["text"]
                        accum += delta
                        if partial:
                            partial(delta)
                        if on_barge_in and not barge_fired:
                            hit = detect_barge_in(accum, partial=True)
                            if hit:
                                barge_fired = True
                                on_barge_in(hit)
                    elif etype == "transcription.done":
                        if isinstance(event.get("usage"), dict):
                            done_usage = event["usage"]
                        done_text = event.get("text", "").strip()
                        if on_barge_in and not barge_fired:
                            hit = detect_barge_in(done_text)
                            if hit:
                                barge_fired = True
                                on_barge_in(hit)
                    return event

                if buffered_pcm:
                    send_audio(buffered_pcm)

                pending = bytearray()
                chunk_bytes = self.sample_rate // 5  # 100 ms mono PCM s16le
                if attempt == 0:
                    for block in blocks:
                        if stop.is_set() or self._closed.is_set():
                            return ""
                        if finish is not None and finish.is_set():
                            break
                        pcm = (np.clip(block, -1, 1) * 32767).astype("<i2").tobytes()
                        pending.extend(pcm)
                        if len(buffered_pcm) < max_buffer_bytes:
                            buffered_pcm.extend(pcm)
                            if len(buffered_pcm) >= max_buffer_bytes:
                                # Flush cleanly at ceiling instead of silently dropping audio.
                                break
                        if len(pending) < chunk_bytes:
                            continue
                        send_audio(pending)
                        pending.clear()
                        while not stop.is_set():
                            try:
                                event = json.loads(sock.recv(timeout=0))
                            except TimeoutError:
                                break
                            handle_event(event)
                            if done_text is not None:
                                break
                        if done_text is not None:
                            break
                if stop.is_set() or self._closed.is_set():
                    return ""
                if done_text is not None:
                    return done_text
                if pending:
                    send_audio(pending)
                if status:
                    status("Finishing the Voxtral transcript…")
                send("input_audio.end")
                deadline = time.monotonic() + 8
                while not stop.is_set() and not self._closed.is_set() and time.monotonic() < deadline:
                    try:
                        event = json.loads(sock.recv(timeout=0.2))
                    except TimeoutError:
                        continue
                    handle_event(event)
                    if done_text is not None:
                        return done_text
                if stop.is_set() or self._closed.is_set():
                    return ""
                if on_error:
                    try:
                        on_error({"type": "voxtral_fallback", "reason": "transcript_timeout", "retryable": True})
                    except Exception:
                        pass
                raise TransientVoxtralError("Voxtral did not finish the transcript. Falling back or try Speak again.")
            except SpeechError:
                raise
            except Exception as exc:
                last_exc = exc
                if stop.is_set() or self._closed.is_set():
                    return ""
                if attempt >= retries:
                    if on_error:
                        try:
                            on_error({"type": "voxtral_fallback", "reason": "connection_failed", "retryable": True, "error": str(exc)})
                        except Exception:
                            pass
                    raise TransientVoxtralError("Voxtral connection failed. Check your network and try Speak again.") from None
            finally:
                if sent_pcm_bytes > 0 or done_usage is not None:
                    audio_secs = sent_pcm_bytes / float(max(1, self.sample_rate) * 2)
                    record_audio_usage(
                        self.model,
                        seconds=audio_secs,
                        usage=done_usage,
                        source="stt_realtime",
                    )
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                # Pre-warm a fresh socket in the background so the next turn has 0ms connect latency.
                if not stop.is_set() and not self._closed.is_set():
                    self._prewarm_async()
        raise SpeechError(f"Voxtral connection failed: {last_exc}") from None

    def close(self):
        self._closed.set()
        with self._lock:
            sock = self._socket
            self._socket = None
            self._configured_bias = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def listen(key, stop, finish, status, *, source=None, local_endpoint=False, partial=None,
           max_seconds=None, on_error=None):
    import numpy as np
    from websockets.exceptions import InvalidStatus, WebSocketException
    from websockets.sync.client import connect
    from app.pipeline import RATE, microphone

    _validate_key(key)
    source = microphone if source is None else source
    eff_seconds = float(max_seconds if max_seconds is not None else RECORD_SECONDS)
    try:
        with connect(URL, additional_headers={"Authorization": "Bearer " + key},
                     open_timeout=8, close_timeout=.1 if local_endpoint else 1, compression=None) as socket:
            def send(kind, **data):
                socket.send(json.dumps({"type": kind, **data}))

            def receive(timeout):
                event = json.loads(socket.recv(timeout=timeout))
                if event["type"] == "error":
                    raise SpeechError("Voxtral could not continue the voice session. Try Speak again.")
                if partial and event["type"]=="transcription.text.delta" and isinstance(event.get("text"),str):
                    partial(event["text"])
                return event

            if stop.is_set():
                return ""
            if receive(5)["type"] != "session.created":
                raise SpeechError("Voxtral did not start a voice session.")
            settings = {
                "turn_detection": {"min_silence_ms": 1000},
                "context_bias": ["Calculator", "Notepad", "Paint"],
            }
            if local_endpoint:
                settings = dict(language="en", target_streaming_delay_ms=480,
                                context_bias=["WhatsApp", "Notepad", "Instagram", "X.com", "Brave"])
            send("session.update", session={
                "audio_format": {"encoding": "pcm_s16le", "sample_rate": RATE}, **settings})
            event = receive(5)
            if event["type"] != "session.updated" or (not local_endpoint and not event["session"].get("turn_detection")):
                raise SpeechError("Voxtral did not enable speech detection.")
            if stop.is_set():
                return ""

            speech_started = local_endpoint
            turn_ended = False
            sent_pcm_bytes = 0
            done_usage = None
            if not local_endpoint:
                status("Listening… Speak now. Voxtral detects when you finish.")
            try:
                with closing(source(eff_seconds)) as blocks:
                    pending = bytearray()
                    for block in blocks:
                        if stop.is_set():
                            return ""
                        if finish.is_set():
                            break
                        pending.extend((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
                        if len(pending) < RATE // 5:  # 100 ms of mono PCM
                            continue
                        send("input_audio.append", audio=base64.b64encode(pending).decode("ascii"))
                        sent_pcm_bytes += len(pending)
                        pending.clear()
                        while not stop.is_set():
                            try:
                                event = receive(0)
                            except TimeoutError:
                                break
                            if event["type"] == "turn.start":
                                speech_started = True
                                status("Speech detected… Listening for the end of your command.")
                            if event["type"] == "turn.end" and not local_endpoint:
                                turn_ended = True
                                break
                        if turn_ended:
                            break
                if stop.is_set():
                    return ""
                if pending:
                    send("input_audio.append", audio=base64.b64encode(pending).decode("ascii"))
                    sent_pcm_bytes += len(pending)
                status("Finishing the Voxtral transcript…")
                send("input_audio.end")
                deadline = time.monotonic() + 8
                while not stop.is_set() and time.monotonic() < deadline:
                    try:
                        event = receive(.2)
                    except TimeoutError:
                        continue
                    if event["type"] == "turn.start":
                        speech_started = True
                    if event["type"] == "transcription.done":
                        if isinstance(event.get("usage"), dict):
                            done_usage = event["usage"]
                        return event["text"].strip() if speech_started else ""
            finally:
                if sent_pcm_bytes > 0 or done_usage is not None:
                    record_audio_usage(
                        MODEL,
                        seconds=sent_pcm_bytes / float(max(1, RATE) * 2),
                        usage=done_usage,
                        source="stt_realtime",
                    )
            if stop.is_set():
                return ""
            if on_error:
                try:
                    on_error({"type": "voxtral_fallback", "reason": "transcript_timeout", "retryable": True})
                except Exception:
                    pass
            raise TransientVoxtralError("Voxtral did not finish the transcript. Try Speak again.")
    except InvalidStatus as exc:
        raise SpeechError(f"Voxtral connection rejected (HTTP {exc.response.status_code}). Check access to realtime speech.") from None
    except (OSError, TimeoutError, WebSocketException, ValueError, KeyError, TypeError) as exc:
        if stop.is_set():
            return ""
        if on_error:
            try:
                on_error({"type": "voxtral_fallback", "reason": "connection_failed", "retryable": True, "error": str(exc)})
            except Exception:
                pass
        raise TransientVoxtralError("Voxtral connection failed. Check your network and try Speak again.") from None
