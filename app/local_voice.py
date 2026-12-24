"""Local speech detection with independent capture and ordered local or opt-in cloud decoding."""
from collections import deque
from queue import Queue, Empty, Full
from threading import Thread
from time import monotonic
import re
import numpy as np
from app.pipeline import microphone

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
    if re.match(r"^(?:stop|pause|cancel|abort|halt|never mind|nevermind)\b", text, re.I):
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


def capture(blocks, detect, target, status, stop, silence=24, stream=None, mic_gate=None):
    # 32 ms frames. Retain the beginning of the first word and drop overlong turns.
    lead = deque(maxlen=14)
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
                if len(frames)>625:
                    # Drain the remainder so a trailing fragment cannot become a new command.
                    for more in blocks:
                        if stop.is_set():
                            break
                        tail = np.concatenate((tail,more))
                        while len(tail)>=512:
                            frame,tail = tail[:512],tail[512:]
                            quiet = quiet+1 if detect(frame)<.35 else 0
                            if quiet>=silence:
                                return None
                    return None
                if quiet>=silence:
                    return np.concatenate(frames),bound
    return None


class LocalVoice:
    def __init__(self, *, desktop=False):
        self.hotwords = ("Brave browser, WhatsApp, ChatGPT, Notepad, Chrome, Edge, "
                         "scroll down, scroll up, chats, tab, click, minimize, refresh"
                         if desktop else None)
        import os
        from pathlib import Path
        lib = Path.home()/"anaconda3/Lib/site-packages/torch/lib"
        if (lib/"cublas64_12.dll").is_file():
            os.environ["PATH"] = str(lib)+os.pathsep+os.environ["PATH"]
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        try:
            self.model = WhisperModel("small",device="cuda",compute_type="int8_float16",
                                      local_files_only=True)
            self.decode(np.zeros(16000,np.float32))
            self.device = "GPU"
        except (RuntimeError,ValueError):
            self.model = WhisperModel("small",device="cpu",compute_type="int8",
                                      cpu_threads=4,local_files_only=True)
            self.device = "CPU"

    def decode(self, samples, *, report=None):
        segments,_ = self.model.transcribe(samples, language="en", beam_size=3, hotwords=self.hotwords,
            condition_on_previous_text=False, temperature=0, max_new_tokens=128)
        parts = list(segments)
        if self.hotwords and re.search(r"\b(.{2,60}?[ ,.!?]+)\1{3,}",
                                       "".join(s.text for s in parts), re.I):
            if report:
                report("", "Repetitive speech. Repeat one command.")
            return ""
        if any(s.avg_logprob < -1 or s.no_speech_prob > .65 for s in parts):
            if report:
                report("", "Low confidence or silence")
            return ""
        return transcript("".join(s.text for s in parts), report)


class StreamingTurn:
    """One bounded VAD clip. Upload concurrently, consume results in capture order."""
    def __init__(self, engine, post=None):
        from concurrent.futures import Future
        self.post = post
        self.partial = ""
        self.engine = engine
        self.frames = Queue(maxsize=630)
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
                        hit = command(self.partial)
                        if hit in ("pause", "never mind"):
                            self._barge_sent = True
                            self.post("emergency_pause" if hit == "pause" else "barge_in", hit)
            if getattr(type(self.engine),"streaming",False):
                text = self.engine.stream(self.blocks(None),preview)
            elif getattr(self.engine, "realtime_session", None) is not None:
                text = self.engine.realtime_session.transcribe_turn(
                    self.blocks(None), self.engine.stop, partial=preview,
                    on_barge_in=lambda hit: (
                        self.post("emergency_pause" if hit in ("pause", "stop") else "barge_in", hit)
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
                self.post("emergency_pause",None)
            self.result.set_result(text)
        except Exception as exc:
            self.result.set_exception(exc)


class VoxtralVoice:
    device = "Mistral Voxtral Realtime 3 · streams detected speech"

    def __init__(self, stop, *, persistent=True):
        from faster_whisper.vad import get_vad_model
        from app.mistral_voice import configured_key
        self.session = get_vad_model().session
        self.key = configured_key()
        if not self.key:
            raise ValueError("Configure a Mistral key for Voxtral.")
        self.stop = stop
        self.realtime_session = None
        if persistent:
            try:
                from app.mistral_realtime import RealtimeSession
                self.realtime_session = RealtimeSession(self.key)
            except Exception:
                self.realtime_session = None

    def update_context(self, terms):
        if self.realtime_session is not None:
            self.realtime_session.update_context(terms)

    def decode(self, samples, *, report=None):
        return transcript(samples.result.result(timeout=15), report)

    def close(self):
        if self.realtime_session is not None:
            self.realtime_session.close()


def transcript(raw, report, *, raw_mode=False):
    clean = raw.strip()
    if raw_mode:
        emergency = command(clean)
        if emergency in ("pause", "never mind"):
            if report:
                report(clean, "")
            return emergency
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
                            emergency = command(raw_text)
                            if emergency in ("pause", "never mind"):
                                return emergency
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
                    if (command(text) if conversational else text)=="pause":
                        return
        except Exception as exc:
            post("mic_error",str(exc))

    Thread(target=decode,daemon=True).start()
    label = engine.device if not isinstance(engine,LocalVoice) else "Whisper Small on "+engine.device
    while not stop.is_set():
        blocks = microphone(3600)
        try:
            while not stop.is_set():
                post("voice_status","Listening · "+label+" · F8 pauses · Ctrl+E exits")
                turn = trace.begin_turn() if trace is not None else None
                if turn is not None:
                    turn.begin("capture")
                stream = StreamingTurn(engine,post if conversational else None) if isinstance(engine,VoxtralVoice) or getattr(type(engine),"streaming",False) else None
                try:
                    result = capture(iter(blocks),Detector(engine.session),target,
                                     lambda msg:post("voice_status",msg),stop,silence=endpoint_frames,
                                     **({"stream":stream} if stream else {}),
                                     **({"mic_gate":mic_gate} if mic_gate is not None else {}))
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
