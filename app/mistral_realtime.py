"""Microphone streaming over Mistral's realtime speech-to-text endpoint."""
import base64
from contextlib import closing
import json
import re
import threading
import time

from app.mistral_voice import SpeechError

MODEL = "voxtral-mini-transcribe-realtime-3"
URL = "wss://api.mistral.ai/v1/audio/transcriptions/realtime?model=" + MODEL
RECORD_SECONDS = 20
DEFAULT_CONTEXT_BIAS = ("WhatsApp", "Notepad", "Calculator", "Paint", "Brave", "Chrome", "Edge", "YouTube")
BARGE_IN_RE = re.compile(
    r"^\s*(?:(?:please|hey|ok|okay)[,\s]+)*(stop(?:\s+listening)?|pause(?:\s+listening)?|cancel|abort|halt|never\s*mind)\b",
    re.I,
)


def _validate_key(key):
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise SpeechError("Configure your Mistral API key to use Speak.")


def detect_barge_in(text):
    """Return normalized barge-in token ('stop'|'pause'|'cancel'|'never mind') or ''."""
    if not text:
        return ""
    m = BARGE_IN_RE.match(text.strip())
    if not m:
        return ""
    token = re.sub(r"\s+", " ", m.group(1).lower())
    if token.startswith("never"):
        return "never mind"
    if token.startswith("pause"):
        return "pause"
    if token.startswith("stop"):
        return "stop"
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
        self._prewarm_thread = None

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
        def _bg():
            try:
                self.warm()
            except Exception:
                pass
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
                        context_bias=None, finish=None, status=None, retries=1):
        """Stream one utterance over the warm session, auto-reconnecting once on drop."""
        import numpy as np
        last_exc = None
        buffered_pcm = bytearray()
        for attempt in range(retries + 1):
            if stop.is_set() or self._closed.is_set():
                return ""
            sock = None
            try:
                sock = self._acquire_socket(context_bias=context_bias)
                accum = ""
                barge_fired = False
                done_text = None

                def send(kind, **data):
                    sock.send(json.dumps({"type": kind, **data}))

                def handle_event(event):
                    nonlocal accum, barge_fired, done_text
                    etype = event.get("type")
                    if etype == "error":
                        raise SpeechError("Voxtral could not continue the voice session.")
                    if etype == "transcription.text.delta" and isinstance(event.get("text"), str):
                        delta = event["text"]
                        accum += delta
                        if partial:
                            partial(delta)
                        if on_barge_in and not barge_fired:
                            hit = detect_barge_in(accum)
                            if hit:
                                barge_fired = True
                                on_barge_in(hit)
                    elif etype == "transcription.done":
                        done_text = event.get("text", "").strip()
                        if on_barge_in and not barge_fired:
                            hit = detect_barge_in(done_text)
                            if hit:
                                barge_fired = True
                                on_barge_in(hit)
                    return event

                if buffered_pcm:
                    send("input_audio.append", audio=base64.b64encode(buffered_pcm).decode("ascii"))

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
                        if len(buffered_pcm) < self.sample_rate * 2 * RECORD_SECONDS:
                            buffered_pcm.extend(pcm)
                        if len(pending) < chunk_bytes:
                            continue
                        send("input_audio.append", audio=base64.b64encode(pending).decode("ascii"))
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
                    send("input_audio.append", audio=base64.b64encode(pending).decode("ascii"))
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
                raise SpeechError("Voxtral did not finish the transcript. Try Speak again.")
            except SpeechError:
                raise
            except Exception as exc:
                last_exc = exc
                if stop.is_set() or self._closed.is_set():
                    return ""
                if attempt >= retries:
                    raise SpeechError("Voxtral connection failed. Check your network and try Speak again.") from None
            finally:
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


def listen(key, stop, finish, status, *, source=None, local_endpoint=False, partial=None):
    import numpy as np
    from websockets.exceptions import InvalidStatus, WebSocketException
    from websockets.sync.client import connect
    from app.pipeline import RATE, microphone

    _validate_key(key)
    source = microphone if source is None else source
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
            if not local_endpoint:
                status("Listening… Speak now. Voxtral detects when you finish.")
            with closing(source(RECORD_SECONDS)) as blocks:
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
                    return event["text"].strip() if speech_started else ""
            if stop.is_set():
                return ""
            raise SpeechError("Voxtral did not finish the transcript. Try Speak again.")
    except InvalidStatus as exc:
        raise SpeechError(f"Voxtral connection rejected (HTTP {exc.response.status_code}). Check access to realtime speech.") from None
    except (OSError, TimeoutError, WebSocketException, ValueError, KeyError, TypeError):
        if stop.is_set():
            return ""
        raise SpeechError("Voxtral connection failed. Check your network and try Speak again.") from None
