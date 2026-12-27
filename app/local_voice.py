"""Local speech detection with independent capture and ordered local or opt-in cloud decoding."""
from collections import deque
from queue import Queue, Empty, Full
from threading import Event, Thread
from time import monotonic
import logging
import re
import numpy as np
from app.pipeline import microphone
from app.quick_commands import pending_media_verb, quick_command
from app.vram_budget import default_cpu_threads

DICTATION_ENDPOINT_FRAMES = 48
DEFAULT_MAX_FRAMES = 625
DICTATION_MAX_FRAMES = 1875

_TIGHT_BARGE_IN_RE = re.compile(
    r"^(?:(?:please|hey|ok|okay|no)[, .…]+)*"
    r"(stop(?:\s+listening|\s+the\s+agent|\s+now)?|"
    r"pause(?:\s+listening|\s+the\s+agent|\s+agent)?|"
    r"cancel(?:\s+that)?|abort(?:\s+that)?|halt|"
    r"never\s*mind|hold\s+on)[.!?…]*$",
    re.I,
)

BASE_DESKTOP_HOTWORDS = (
    "Brave browser, WhatsApp, ChatGPT, Notepad, Chrome, Edge, LinkedIn, "
    "scroll down, scroll up, keep scrolling, stop scrolling, chats, tab, "
    "incognito, private window, copy the link, copy, paste, paste it, click, minimize, refresh, "
    "YouTube, pause the video, resume the video, next tab, go back"
)
_REPEAT_HALLUCINATION = re.compile(r"\b(.{2,60}?[ ,.!?]+)\1{3,}", re.I)
_HOTWORD_PHRASES = frozenset(
    " ".join(item.casefold().split()).rstrip(".!? ")
    for item in BASE_DESKTOP_HOTWORDS.split(",")
    if item.strip()
)
_EXTRA_MEDIA_FRAGMENTS = frozenset({
    "the video", "this video", "youtube video", "the youtube video",
    "pause video", "resume video", "play video", "stop video",
})


def _is_hotword_echo(text: str, parts) -> bool:
    """Detect Whisper echoing its hotword prompt as a comma-separated list on low-confidence audio."""
    fragments = [
        " ".join(f.casefold().split()).rstrip(".!? ")
        for f in text.split(",")
    ]
    fragments = [f for f in fragments if f]
    if len(fragments) < 3:
        return False
    avg_logprob = sum(float(getattr(s, "avg_logprob", 0.0)) for s in parts) / len(parts)
    max_nsp = max(float(getattr(s, "no_speech_prob", 0.0)) for s in parts)
    if not (avg_logprob < -0.55 or max_nsp > 0.35):
        return False

    matched = 0
    for frag in fragments:
        if frag in _HOTWORD_PHRASES or frag in _EXTRA_MEDIA_FRAGMENTS or quick_command(frag) is not None:
            matched += 1
        elif len(frag) >= 6 and any(frag in hw for hw in _HOTWORD_PHRASES):
            matched += 1
    return (matched / len(fragments)) >= 0.75


def preprocess_audio(samples, *, rate: int = 16000, pad_ms: int = 250) -> np.ndarray:
    """Remove DC offset, clamp-normalize quiet clips toward -18 dBFS, and pad edges."""
    x = np.asarray(samples, dtype=np.float32).ravel()
    if x.size:
        x = (x - np.float32(np.mean(x))).astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(x * x)))
        if rms > 1e-4:
            peak = float(np.max(np.abs(x)))
            gain = min(0.126 / rms, 0.95 / max(peak, 1e-6), 4.0)
            if gain > 1.0:
                x = (x * np.float32(gain)).astype(np.float32, copy=False)
    pad_len = int(rate * pad_ms / 1000) if pad_ms > 0 else 0
    if pad_len > 0:
        pad = np.zeros(pad_len, dtype=np.float32)
        x = np.concatenate((pad, x, pad))
    return x


def sanitize_context_terms(terms, *, max_terms: int = 16, min_len: int = 2, max_len: int = 32) -> tuple[str, ...]:
    """Filter, deduplicate, and bound dynamic screen/UIA hotword terms."""
    if not terms:
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        if not isinstance(raw, str):
            continue
        if not all(ch.isprintable() for ch in raw):
            continue
        term = re.sub(r"\s+", " ", raw).strip(" ,")
        if not (min_len <= len(term) <= max_len):
            continue
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(term)
        if len(cleaned) >= max_terms:
            break
    return tuple(cleaned)

WINDOW_COMMAND = re.compile(
    r"(?:(?:refresh|reload)(?: (?:it|this|(?:the |this |my )?(?:current |active )?(?:page|tab|browser|window)))?|"
    r"minimi[sz]e(?: [\w'’ .-]+)?)(?:[, ]+please)?[.!?]*", re.I)

COMMAND = re.compile(
    r"^(?:please[, ]+)?(?:go to|visit|navigate to|open|launch|start|switch to|click|press|type|scroll|search|play|"
    r"(?:try )?connect(?:ing)? (?:with|to)|view|watch|calculate|compute|work out|note|write|draw|paint|sketch|illustrate|close|fill|compose|draft|"
    r"make|create|add|append|new|bring up|put|list|jot down|start making)\s+\S", re.I)


def strip_lead(text):
    return re.sub(r"^(?:(?:um+|uh+|erm+|hey|okay|ok|alright|all right|well|so|please|kindly|then|also|and|"
                  r"actually|i mean|just|(?:can|could|would) you)[, .…]+)+",
                  "",text.strip(),flags=re.I)


def command(text):
    correction = re.match(r"^(?:no[, ]+)?(?:actually|instead|scratch that|i meant)[, .…]+(.+)",text.strip(),re.I)
    if correction:
        text = re.sub(r"\s+instead[.!?]*$","",correction[1],flags=re.I)
    text = strip_lead(text)
    text = re.sub(r"^go to[, ]+go to\s+", "Go to ", text, flags=re.I)
    text = re.sub(r"^((?:open|launch|start|switch to) )note pad\b", r"\1Notepad", text, flags=re.I)
    if re.fullmatch(r"never ?mind[.!?]*",text,re.I):
        return "never mind"
    if re.fullmatch(r"pause list[.!?]*",text,re.I):
        return ""
    if quick_command(text):
        return ("replace: " if correction else "")+text
    if re.match(r"^(?:no[, ]+stop|stop|pause|cancel|abort|halt|never mind|nevermind)\b", text, re.I):
        return "pause"
    if not re.match(r"^(?:type|write|note)\b",text,re.I) and re.search(
            r"\b(?:don['’]?t|do not|never|nevermind|cancel|stop|scratch that)\b",text,re.I):
        return ""
    if re.fullmatch(r"to [a-z0-9-]+(?:(?: dot |\.)[a-z0-9-]+)+[.!]?", text, re.I):
        # Keep the fragment distinct from an explicit request to visit a site.
        return text
    if not COMMAND.match(text) and not WINDOW_COMMAND.fullmatch(text):
        return ""
    return ("replace: " if correction else "")+text


class Detector:
    def __init__(self, session):
        self.session = session
        self.h = np.zeros((1,1,128), np.float32)
        self.c = self.h.copy()
        self.prev = np.zeros(64, np.float32)

    def __call__(self, frame):
        x = np.concatenate((self.prev,frame))[None,:]
        self.prev = frame[-64:]
        out,self.h,self.c = self.session.run(None, {"input":x,"h":self.h,"c":self.c})
        return out.item()


def is_tight_barge_in(text, *, partial=True):
    """Return 'never mind', 'pause', or '' for barge-in without aborting media verbs."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if quick_command(raw):
        return ""
    stripped = strip_lead(raw)
    if partial and pending_media_verb(stripped):
        return ""
    m = _TIGHT_BARGE_IN_RE.match(raw)
    if not m:
        return ""
    token = re.sub(r"\s+", " ", m.group(1).casefold())
    if token.startswith("never"):
        return "never mind"
    return "pause"


def capture(blocks, detect, target, status, stop, silence=24, stream=None, mic_gate=None,
            lead_frames=14, max_frames=DEFAULT_MAX_FRAMES, flush_on_limit=False):
    # 32 ms frames. Retain the beginning of the first word; optionally flush at ceiling.
    lead = deque(maxlen=lead_frames)
    tail = np.empty(0,np.float32)
    active = False
    loud = quiet = 0
    for block in blocks:
        if stop.is_set():
            return None
        if mic_gate is not None and mic_gate.is_set():
            # Half-duplex gate (e.g. while TTS speaks): suppress VAD capture.
            if not active:
                lead.clear()
                tail = np.empty(0, np.float32)
                loud = 0
                continue
        tail = np.concatenate((tail,block))
        while len(tail)>=512:
            frame,tail = tail[:512],tail[512:]
            prob = detect(frame)
            eff_silence = silence() if callable(silence) else silence
            eff_max_frames = max_frames() if callable(max_frames) else max_frames
            if not active:
                lead.append(frame)
                loud = loud+1 if prob>.55 else 0
                if loud<3:
                    continue
                bound = target()
                frames = list(lead)
                if stream:
                    stream.push(np.concatenate(frames))
                active = True
                status("Speech detected…")
            else:
                quiet = quiet+1 if prob<.35 else 0
                frames.append(frame)
                if stream:
                    stream.push(frame)
                if len(frames) > eff_max_frames:
                    if flush_on_limit:
                        return np.concatenate(frames), bound
                    # Legacy caller contract: drain remainder so a fragment cannot start a turn.
                    for more in blocks:
                        if stop.is_set():
                            break
                        tail = np.concatenate((tail,more))
                        while len(tail)>=512:
                            frame,tail = tail[:512],tail[512:]
                            quiet = quiet+1 if detect(frame)<.35 else 0
                            if quiet>=eff_silence:
                                return None
                    return None
                if quiet>=eff_silence:
                    return np.concatenate(frames),bound
    return None


_DEFAULT_CAPTURE = capture


class LocalVoice:
    def __init__(self, *, desktop=False, device="auto", cpu_threads=None, compute_type=None, beam_size=None):
        req_device = (device or "auto").strip().lower()
        if req_device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Invalid LocalVoice device: {device!r}")
        self.hotwords = BASE_DESKTOP_HOTWORDS if desktop else None
        self._dynamic_terms: tuple[str, ...] = ()
        self._dictation_event = Event()
        threads = int(cpu_threads) if cpu_threads is not None else default_cpu_threads()
        if req_device != "cpu":
            import os
            from pathlib import Path
            lib = Path.home()/"anaconda3/Lib/site-packages/torch/lib"
            if (lib/"cublas64_12.dll").is_file():
                os.environ["PATH"] = str(lib)+os.pathsep+os.environ["PATH"]
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        if req_device == "cpu":
            self.model = WhisperModel(
                "small", device="cpu", compute_type=compute_type or "int8",
                cpu_threads=threads, local_files_only=True,
            )
            self.device = "CPU"
            self.beam_size = beam_size if beam_size is not None else 3
        else:
            try:
                self.model = WhisperModel(
                    "small", device="cuda", compute_type=compute_type or "int8_float16",
                    local_files_only=True,
                )
                self.device = "GPU"
                self.beam_size = beam_size if beam_size is not None else 3
                self.decode(np.zeros(16000, np.float32))
            except (RuntimeError, ValueError):
                self.model = WhisperModel(
                    "small", device="cpu", compute_type=compute_type or "int8",
                    cpu_threads=threads, local_files_only=True,
                )
                self.device = "CPU"
                self.beam_size = beam_size if beam_size is not None else 3

    def set_dictation_mode(self, active: bool) -> None:
        ev = getattr(self, "_dictation_event", None)
        if ev is None:
            ev = Event()
            self._dictation_event = ev
        if active:
            ev.set()
        else:
            ev.clear()

    def is_dictation_mode(self) -> bool:
        ev = getattr(self, "_dictation_event", None)
        return bool(ev is not None and ev.is_set())

    def update_context(self, terms):
        """Update dynamic visible-screen/UIA terms merged into Whisper hotwords."""
        self._dynamic_terms = sanitize_context_terms(terms)

    def _effective_hotwords(self):
        base = getattr(self, "hotwords", None)
        dynamic = getattr(self, "_dynamic_terms", ())
        if not base and not dynamic:
            return None
        if not dynamic:
            return base
        merged: list[str] = []
        seen: set[str] = set()
        if base:
            for item in base.split(","):
                term = item.strip()
                if term and term.casefold() not in seen:
                    seen.add(term.casefold())
                    merged.append(term)
        for term in dynamic:
            if term.casefold() not in seen:
                seen.add(term.casefold())
                merged.append(term)
        return ", ".join(merged) if merged else None

    def decode(self, samples, *, report=None):
        raw = np.asarray(samples, dtype=np.float32).ravel()
        pre_norm_rms = float(np.sqrt(np.mean((raw - np.float32(np.mean(raw))) ** 2))) if raw.size else 0.0
        audio = preprocess_audio(samples)
        hotwords = self._effective_hotwords()
        beam_size = getattr(self, "beam_size", 3)
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=beam_size, hotwords=hotwords,
            condition_on_previous_text=False, temperature=(0.0, 0.2), max_new_tokens=128,
        )
        parts = list(segments)
        joined = "".join(s.text for s in parts)
        if any(getattr(s, "compression_ratio", 0.0) > 2.4 for s in parts) or _REPEAT_HALLUCINATION.search(joined):
            if report:
                report("", "Repetitive speech. Repeat one command.")
            return ""
        if parts and joined.strip() and ((0.0 < pre_norm_rms < 0.008) or _is_hotword_echo(joined, parts)):
            if report:
                report("", "Background noise ignored")
            return ""
        if parts and all(
            s.no_speech_prob > 0.85 or (s.no_speech_prob > 0.65 and s.avg_logprob < -1.15)
            for s in parts
        ):
            if report:
                report("", "Low confidence or silence")
            return ""
        return transcript(joined, report)


class StreamingTurn:
    """One bounded VAD clip. Upload concurrently, consume results in capture order."""
    def __init__(self, engine, post=None):
        from concurrent.futures import Future
        self.post = post
        self.partial = ""
        self.engine = engine
        self.frames = Queue(maxsize=DICTATION_MAX_FRAMES + 64)
        self.result = Future()
        self.started = False
        self.started_at = self.first_delta = self.finished_at = None
        self._barge_sent = False

    def push(self, frame):
        self.frames.put_nowait(frame)
        if not self.started:
            self.started = True
            self.started_at = monotonic()
            Thread(target=self.run, daemon=True).start()

    def blocks(self, seconds):
        while not self.engine.stop.is_set():
            try:
                block = self.frames.get(timeout=.1)
            except Empty:
                continue
            if block is None:
                return
            yield block

    def run(self):
        try:
            def preview(delta):
                if self.first_delta is None:
                    self.first_delta = monotonic()
                if self.post and not self.engine.stop.is_set():
                    self.partial = (delta if getattr(type(self.engine),"streaming",False) else self.partial+delta)[-150:]
                    self.post("partial",self.partial)
                    if not self._barge_sent:
                        hit = is_tight_barge_in(self.partial)
                        if not hit:
                            cand = command(self.partial)
                            if cand == "pause" and pending_media_verb(strip_lead(self.partial)):
                                return
                            if cand in ("pause", "never mind"):
                                hit = cand
                        if hit in ("pause", "never mind"):
                            self._barge_sent = True
                            self.post("emergency_pause" if hit == "pause" else "barge_in", self.partial or hit)
            if getattr(type(self.engine),"streaming",False):
                text = self.engine.stream(self.blocks(None),preview)
            elif getattr(self.engine, "realtime_session", None) is not None:
                text = self.engine.realtime_session.transcribe_turn(
                    self.blocks(None), self.engine.stop, partial=preview,
                    on_barge_in=lambda hit: (
                        self.post("emergency_pause" if hit in ("pause", "stop") else "barge_in", self.partial or hit)
                        if self.post and not self.engine.stop.is_set() else None
                    ),
                )
            else:
                from app.mistral_realtime import listen
                from threading import Event
                text = listen(self.engine.key, self.engine.stop, Event(), lambda _: None,
                              source=self.blocks, local_endpoint=True, partial=preview)
            self.finished_at = monotonic()
            if self.post and command(text)=="pause":
                self.post("emergency_pause", text)
            self.result.set_result(text)
        except Exception as exc:
            self.result.set_exception(exc)


class VoxtralVoice:
    device = "Mistral Voxtral Realtime 3 · streams detected speech"
    async_context = True

    def __init__(self, stop, *, persistent=True):
        from faster_whisper.vad import get_vad_model
        from app.mistral_voice import configured_key
        from threading import Lock
        self.session = get_vad_model().session
        self.key = configured_key()
        if not self.key:
            raise ValueError("Configure a Mistral key for Voxtral.")
        self.stop = stop
        self._dictation_event = Event()
        self._ctx_lock = Lock()
        self._pending_ctx = None
        self._ctx_running = False
        self.realtime_session = None
        if persistent:
            try:
                from app.mistral_realtime import RealtimeSession
                self.realtime_session = RealtimeSession(self.key)
            except Exception:
                self.realtime_session = None

    def set_dictation_mode(self, active: bool) -> None:
        ev = getattr(self, "_dictation_event", None)
        if ev is None:
            ev = Event()
            self._dictation_event = ev
        if active:
            ev.set()
        else:
            ev.clear()
        rs = getattr(self, "realtime_session", None)
        if rs is not None and hasattr(rs, "set_dictation_mode"):
            rs.set_dictation_mode(active)

    def is_dictation_mode(self) -> bool:
        ev = getattr(self, "_dictation_event", None)
        return bool(ev is not None and ev.is_set())

    def update_context(self, terms):
        if self.realtime_session is not None:
            self.realtime_session.update_context(terms)

    def update_context_async(self, terms):
        """Coalescing non-blocking context_bias update so CUA worker never blocks on WS recv."""
        if self.realtime_session is None:
            return
        from threading import Thread
        with self._ctx_lock:
            self._pending_ctx = tuple(terms)
            if self._ctx_running:
                return
            self._ctx_running = True

        def _push():
            while True:
                with self._ctx_lock:
                    next_terms = self._pending_ctx
                    self._pending_ctx = None
                    if next_terms is None or self.stop.is_set():
                        self._ctx_running = False
                        return
                try:
                    self.update_context(next_terms)
                except Exception:
                    pass

        Thread(target=_push, name="voxtral-ctx", daemon=True).start()

    def decode(self, samples, *, report=None):
        return transcript(samples.result.result(timeout=15), report)

    def close(self):
        if self.realtime_session is not None:
            self.realtime_session.close()


def transcript(raw, report, *, raw_mode=False):
    clean = raw.strip()
    if raw_mode:
        from app.scroll_context import is_mic_pause_command
        if is_mic_pause_command(clean):
            if report:
                report(clean, "")
            return "pause"
        if command(clean) == "never mind":
            if report:
                report(clean, "")
            return "never mind"
        if report:
            report(clean, "" if clean else "Empty final transcript")
        return clean
    parsed = command(raw)
    if report:
        report(clean, "" if parsed else "No supported command")
    return parsed


def listen(engine, stop, target, post, *, trace=None, report=None, endpoint_frames: int = 16,
           conversational=False, raw_mode=False, mic_gate=None):
    """Keep the audio stream open during decoding, planning and execution.

    When `trace` (a turn_trace.Trace) is provided, each captured clip begins a
    turn carrying a synthetic turn ID and the clip's source timestamp, and the
    capture and decode (ASR) spans are recorded.  The default None is a no-op and
    leaves existing call sites and tests unchanged.

    `endpoint_frames` is the rollback flag for the end-of-speech endpoint
    experiment (docs/strategy/06-refactor.md section 6): the number of quiet
    32 ms frames before the clip is committed. The default 16 matches the
    current behavior exactly (capture's own default is 24); only an explicit
    value changes endpointing.
    """
    if isinstance(endpoint_frames, bool) or not isinstance(endpoint_frames, int) \
            or endpoint_frames < 1:
        raise ValueError("endpoint_frames must be a positive int")
    clips = Queue(maxsize=4)

    def decode():
        try:
            while not stop.is_set():
                try:
                    samples,bound,end,turn = clips.get(timeout=.1)
                except Empty:
                    continue
                if monotonic()-end>15:
                    raise RuntimeError("Speech queue expired. Repeat your request.")
                def recognize():
                    if conversational or raw_mode:
                        # Both engines report the final transcript before command filtering.
                        # Low confidence audio reports an empty string and stays rejected.
                        heard = []
                        def final(raw, why):
                            if raw:
                                heard.append(raw)
                            if report:
                                report(raw, "" if raw else ("Empty final transcript" if why=="No supported command" else why), turn)
                        engine.decode(samples, report=final)
                        raw_text = heard[-1] if heard else ""
                        if raw_mode and raw_text:
                            from app.scroll_context import is_mic_pause_command
                            if is_mic_pause_command(raw_text):
                                return raw_text
                            if command(raw_text) == "never mind":
                                return "never mind"
                        return raw_text
                    if report is None:
                        return engine.decode(samples)
                    return engine.decode(samples, report=lambda raw, why: report(raw, why, turn))
                decode_start = monotonic()
                if turn is not None:
                    turn.begin("scheduling", start=end)
                    turn.end("scheduling")
                    with turn.span("asr"):
                        if isinstance(engine, VoxtralVoice):
                            with turn.span("provider"):
                                text = recognize()
                        else:
                            text = recognize()
                else:
                    text = recognize()
                if conversational:
                    released = monotonic()
                    result_at = released
                    detail = f"decode {1000*(released-decode_start):.0f} ms"
                    if isinstance(samples,StreamingTurn) and samples.finished_at:
                        result_at = samples.finished_at
                        delta = (f"{1000*(samples.first_delta-samples.started_at):.0f} ms"
                                 if samples.first_delta else "n/a")
                        detail = f"first partial {delta} · stream {1000*(result_at-samples.started_at):.0f} ms"
                    post("stream_timing",(turn,f"{engine.device} · {detail} · endpoint to final "
                        f"{1000*(result_at-end):.0f} ms · endpoint to release {1000*(released-end):.0f} ms"))
                if text and not stop.is_set():
                    if conversational:
                        window, speech = bound
                        post("heard",(text,window,end,turn,speech))
                    else:
                        post("heard",(text,bound,end,turn) if turn is not None else (text,bound,end))
                    if raw_mode:
                        from app.scroll_context import is_mic_pause_command
                        if is_mic_pause_command(text):
                            return
                    elif (command(text) if conversational else text)=="pause":
                        return
        except Exception as exc:
            if getattr(exc, "retryable", False):
                post("voice_fallback", str(exc))
            else:
                post("mic_error", str(exc))

    def _is_dictation():
        checker = getattr(engine, "is_dictation_mode", None)
        return callable(checker) and checker() is True

    def _silence_frames():
        return max(endpoint_frames, DICTATION_ENDPOINT_FRAMES) if _is_dictation() else endpoint_frames

    def _max_frames():
        return DICTATION_MAX_FRAMES if _is_dictation() else DEFAULT_MAX_FRAMES

    def _open_mic():
        try:
            return microphone(3600, raise_on_overflow=False)
        except TypeError:
            return microphone(3600)

    log = logging.getLogger(__name__)
    Thread(target=decode,daemon=True).start()
    label = engine.device if not isinstance(engine,LocalVoice) else "Whisper Small on "+engine.device
    while not stop.is_set():
        blocks = _open_mic()
        try:
            while not stop.is_set():
                post("voice_status","Listening · "+label+" · F8 pauses · Ctrl+E exits")
                turn = trace.begin_turn() if trace is not None else None
                if turn is not None:
                    turn.begin("capture")
                stream = StreamingTurn(engine,post if conversational else None) if isinstance(engine,VoxtralVoice) or getattr(type(engine),"streaming",False) else None
                try:
                    capture_kwargs = (
                        {"silence": _silence_frames, "max_frames": _max_frames, "flush_on_limit": True}
                        if capture is _DEFAULT_CAPTURE
                        else {"silence": _silence_frames()}
                    )
                    if stream:
                        capture_kwargs["stream"] = stream
                    if mic_gate is not None:
                        capture_kwargs["mic_gate"] = mic_gate
                    result = capture(iter(blocks),Detector(engine.session),target,
                                     lambda msg:post("voice_status",msg),stop,**capture_kwargs)
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if "overran" in msg or "overflow" in msg:
                        log.warning("Recovering microphone stream after overflow: %s", exc)
                        post("voice_status", "Microphone busy — recovering…")
                        if turn is not None:
                            turn.end("capture", outcome="overflow_recovered")
                        break
                    raise
                finally:
                    if stream and stream.started:
                        stream.frames.put_nowait(None)
                if result is None:
                    if turn is not None:
                        turn.end("capture",outcome="empty")
                    break
                end = monotonic()
                if stream:
                    result = stream, result[1]
                if turn is not None:
                    turn.source = end
                    turn.end("capture",outcome="ok")
                try:
                    clips.put_nowait((*result,end,turn))
                except Full:
                    raise RuntimeError("Too many pending speech turns. Pausing.") from None
        finally:
            blocks.close()
