"""One microphone turn over Mistral's realtime speech-to-text endpoint."""
import base64
from contextlib import closing
import json
import time

from mistral_voice import SpeechError

MODEL = "voxtral-mini-transcribe-realtime-3"
URL = "wss://api.mistral.ai/v1/audio/transcriptions/realtime?model=" + MODEL
RECORD_SECONDS = 20


def listen(key, stop, finish, status, *, source=None):
    import numpy as np
    from websockets.exceptions import InvalidStatus, WebSocketException
    from websockets.sync.client import connect
    from pipeline import RATE, microphone

    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise SpeechError("Configure your Mistral API key to use Speak.")
    source = microphone if source is None else source
    try:
        with connect(URL, additional_headers={"Authorization": "Bearer " + key},
                     open_timeout=8, close_timeout=1, compression=None) as socket:
            def send(kind, **data):
                socket.send(json.dumps({"type": kind, **data}))

            def receive(timeout):
                event = json.loads(socket.recv(timeout=timeout))
                if event["type"] == "error":
                    raise SpeechError("Voxtral could not continue the voice session. Try Speak again.")
                return event

            if stop.is_set():
                return ""
            if receive(5)["type"] != "session.created":
                raise SpeechError("Voxtral did not start a voice session.")
            send("session.update", session={
                "audio_format": {"encoding": "pcm_s16le", "sample_rate": RATE},
                "turn_detection": {"min_silence_ms": 1000},
                "context_bias": ["Calculator", "Notepad", "Paint"],
            })
            event = receive(5)
            if event["type"] != "session.updated" or not event["session"].get("turn_detection"):
                raise SpeechError("Voxtral did not enable speech detection.")
            if stop.is_set():
                return ""

            speech_started = False
            turn_ended = False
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
                        if event["type"] == "turn.end":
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
