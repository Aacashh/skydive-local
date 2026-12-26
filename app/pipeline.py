"""Local speech, single-window capture and Qwen vision on Windows."""
import base64
from collections import deque
from contextlib import AbstractContextManager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from threading import Condition, Event, Thread
from time import perf_counter, sleep
import wave

import numpy as np
from PIL import Image, ImageGrab
import psutil
from app.windows_guard import InferenceJob

ROOT = Path(__file__).resolve().parent.parent
RATE = 16_000
PACKET = 320
MODEL = "qwen3.5:4b"
CREATE_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CLOCK = perf_counter


def ms(seconds):
    return round(seconds * 1000, 3)


def settings():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    for name in ("IsWindow", "IsWindowVisible", "IsIconic"):
        function = getattr(user32, name)
        function.argtypes = (wintypes.HWND,)
        function.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.SetProcessDpiAwarenessContext.argtypes = (wintypes.HANDLE,)
    user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # Per-monitor v2
    return user32


def window_pid(user32, hwnd):
    pid = wintypes.DWORD()
    if not user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
        raise RuntimeError("The selected window has closed.")
    return pid.value


def window_title(user32, hwnd):
    buffer = ctypes.create_unicode_buffer(user32.GetWindowTextLengthW(hwnd) + 1)
    user32.GetWindowTextW(hwnd, buffer, len(buffer))
    return buffer.value


def find_window(user32, title, owner_pid=None):
    matches = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user32.EnumWindows.restype = wintypes.BOOL

    @callback_type
    def check(hwnd, _):
        if user32.IsWindowVisible(hwnd) and window_title(user32, hwnd) == title:
            pid = wintypes.DWORD()
            if user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) and (
                    owner_pid is None or pid.value == owner_pid):
                matches.append(hwnd)
        return True

    user32.EnumWindows(check, 0)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one visible window with the exact title {title!r}; found {len(matches)}.")
    return matches[0]


@dataclass(frozen=True)
class Frame:
    image: Image.Image
    started: float
    finished: float
    number: int


class WindowCapture(AbstractContextManager):
    """One latest frame, published from a dedicated capture loop."""

    def __init__(self, user32, hwnd, hz=10, title=None):
        self.user32 = user32
        self.hwnd = hwnd
        self.pid = window_pid(user32, hwnd)
        self.title = title
        self.process_started = psutil.Process(self.pid).create_time()
        self.period = 1 / hz
        self.changed = Condition()
        self.stop = Event()
        self.thread = Thread(target=self._capture, name="window-capture", daemon=True)
        self.latest = None
        self.failure = None
        self.timings = deque(maxlen=24_000)

    def validate(self):
        if (self.stop.is_set() or self.failure or not self.user32.IsWindow(self.hwnd)
                or not self.user32.IsWindowVisible(self.hwnd) or self.user32.IsIconic(self.hwnd)
                or window_pid(self.user32, self.hwnd) != self.pid
                or psutil.Process(self.pid).create_time() != self.process_started
                or (self.title and window_title(self.user32, self.hwnd) != self.title)):
            raise RuntimeError("The selected window is unavailable or has changed identity.")

    def _capture(self):
        number = 0
        try:
            while not self.stop.is_set():
                started = CLOCK()
                self.validate()
                image = ImageGrab.grab(window=self.hwnd)
                self.validate()
                finished = CLOCK()
                if image.getbbox() is None:
                    raise RuntimeError("The selected window returned a black frame.")
                number += 1
                with self.changed:
                    self.latest = Frame(image, started, finished, number)
                    self.timings.append((started, finished))
                    self.changed.notify_all()
                self.stop.wait(max(0, self.period - (CLOCK() - started)))
        except Exception as exc:
            with self.changed:
                self.failure = exc
                self.changed.notify_all()

    def frame_after(self, timestamp, timeout=3):
        with self.changed:
            ready = self.changed.wait_for(
                lambda: self.failure or self.stop.is_set()
                or (self.latest and self.latest.started >= timestamp), timeout,
            )
            if self.failure:
                raise RuntimeError(f"Window capture failed: {self.failure}") from self.failure
            if not ready or self.stop.is_set():
                raise TimeoutError("A fresh frame did not arrive.")
            return self.latest

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        with self.changed:
            self.changed.notify_all()
        self.thread.join(timeout=2)
        with self.changed:
            self.latest = None


def encode_image(image, max_edge, crop=None):
    started = CLOCK()
    resized = image.crop(crop) if crop is not None else image.copy()
    resized.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    resized.save(output, "PNG", compress_level=1)
    png = output.getvalue()
    return base64.b64encode(png).decode("ascii"), resized.size, len(png), ms(CLOCK() - started)


class Speech:
    def __init__(self, assets=ROOT / "assets", *, beam=False):
        import sherpa_onnx
        required = ("tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx")
        if any(not (assets / file).is_file() for file in required):
            raise RuntimeError("Missing speech assets. Run prepare_assets.py before starting.")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(assets / "tokens.txt"),
            encoder=str(assets / "encoder.onnx"),
            decoder=str(assets / "decoder.onnx"),
            joiner=str(assets / "joiner.onnx"),
            provider="cpu", num_threads=2, sample_rate=RATE,
            decoding_method="modified_beam_search" if beam else "greedy_search",
        )

    def decode(self, blocks, on_partial=None):
        stream = self.recognizer.create_stream()
        first_partial = None
        previous = ""
        decode_spans = []

        def drain():
            while self.recognizer.is_ready(stream):
                started = CLOCK()
                self.recognizer.decode_stream(stream)
                decode_spans.append((started, CLOCK()))

        started = CLOCK()
        for block in blocks:
            stream.accept_waveform(RATE, block)
            drain()
            partial = self.recognizer.get_result(stream)
            if partial and partial != previous:
                first_partial = first_partial or CLOCK()
                if on_partial:
                    on_partial(partial)
                previous = partial
        input_ended = CLOCK()
        stream.accept_waveform(RATE, np.zeros(8000, dtype=np.float32))
        stream.input_finished()
        drain()
        final = self.recognizer.get_result(stream)
        return final, {
            "start": started, "input_end": input_ended, "final_at": CLOCK(),
            "first_partial_at": first_partial, "decode_spans": decode_spans,
        }


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("Replay requires a mono 16-bit PCM WAV.")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        rate = source.getframerate()
    return resample(samples.astype(np.float32) / 32768, rate)


MAX_CONSECUTIVE_OVERFLOWS = 5


def _resample_sinc(samples, source_rate, target_rate):
    ratio = target_rate / source_rate
    out_len = round(len(samples) * ratio)
    if out_len <= 0:
        return np.empty(0, dtype=np.float32)
    filtered = samples.astype(np.float64, copy=False)
    if ratio < 1.0:
        cutoff = 0.45 * ratio  # normalized to source sample rate
        half = max(8, int(round(4.0 / cutoff)))
        idx = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.sinc(2.0 * cutoff * idx) * np.blackman(len(idx))
        kernel /= np.sum(kernel)
        filtered = np.convolve(filtered, kernel, mode="same")
    pos = np.arange(out_len, dtype=np.float64) * (source_rate / target_rate)
    return np.interp(pos, np.arange(len(filtered), dtype=np.float64), filtered).astype(np.float32)


def resample(samples, source_rate):
    arr = np.asarray(samples, dtype=np.float32).ravel()
    if source_rate == RATE or arr.size == 0:
        return arr
    try:
        import av
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        frame = av.AudioFrame.from_ndarray(arr[None, :], format="flt", layout="mono")
        frame.sample_rate = int(source_rate)
        chunks = [f.to_ndarray().ravel() for f in resampler.resample(frame)]
        chunks.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
        if chunks:
            return np.concatenate(chunks).astype(np.float32, copy=False)
    except Exception:
        pass
    return _resample_sinc(arr, source_rate, RATE)


def replay(samples, cancel=None):
    """Release PCM in real time without including decode compute in sleep time."""
    started = CLOCK()
    for offset in range(0, len(samples), PACKET):
        end = min(offset + PACKET, len(samples))
        delay = max(0, started + end / RATE - CLOCK())
        if cancel is not None:
            if cancel.wait(delay):
                return
        else:
            sleep(delay)
        yield samples[offset:end]


class _StreamingResampler:
    """Persistent anti-aliased mono resampler for contiguous microphone blocks."""

    def __init__(self, source_rate, target_rate=RATE):
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        self._av = None
        self._resampler = None
        if self.source_rate != self.target_rate:
            try:
                import av
                self._av = av
                self._resampler = av.AudioResampler(format="flt", layout="mono", rate=self.target_rate)
            except Exception:
                self._av = None
                self._resampler = None

    def process(self, block):
        arr = np.asarray(block, dtype=np.float32).ravel()
        if self.source_rate == self.target_rate or arr.size == 0:
            return arr
        if self._resampler is not None and self._av is not None:
            frame = self._av.AudioFrame.from_ndarray(arr[None, :], format="flt", layout="mono")
            frame.sample_rate = self.source_rate
            chunks = [f.to_ndarray().ravel() for f in self._resampler.resample(frame)]
            if chunks:
                return np.concatenate(chunks).astype(np.float32, copy=False)
            return np.empty(0, dtype=np.float32)
        return resample(arr, self.source_rate)


def microphone(seconds, device=None, *, raise_on_overflow: bool = True):
    import logging
    import sounddevice as sd
    log = logging.getLogger(__name__)
    sample_rate = RATE
    try:
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=RATE)
    except sd.PortAudioError:
        sample_rate = int(sd.query_devices(device, "input")["default_samplerate"])
    resampler = _StreamingResampler(sample_rate, RATE) if sample_rate != RATE else None
    consecutive_overflows = 0
    with sd.InputStream(device=device, samplerate=sample_rate, channels=1, dtype="float32",
                        latency="high", blocksize=round(sample_rate / 50)) as stream:
        for _ in range(round(seconds * 50)):
            samples, overflow = stream.read(round(sample_rate / 50))
            if overflow:
                consecutive_overflows += 1
                if consecutive_overflows <= MAX_CONSECUTIVE_OVERFLOWS or consecutive_overflows % 50 == 0:
                    log.warning(
                        "Microphone capture overflow (%d consecutive); skipping block and recovering",
                        consecutive_overflows,
                    )
                if raise_on_overflow and consecutive_overflows >= MAX_CONSECUTIVE_OVERFLOWS:
                    raise RuntimeError("Microphone capture overran. Repeat the utterance.")
                continue
            consecutive_overflows = 0
            out = resampler.process(samples[:, 0]) if resampler is not None else np.asarray(samples[:, 0], dtype=np.float32)
            if out.size:
                yield out


class LocalQwen(AbstractContextManager):
    """Own a private, cloud-disabled Ollama process and stream response timings."""

    def __init__(self, log_path, context=2048, timeout=300):
        self.context = context
        self.timeout = timeout
        self.log_path = log_path
        self.process = None
        self.log_file = None
        self.log_reader = None
        self.port = None
        self.version = None
        self.manifest_digest = None
        self.ready_ms = None
        self.job = None
        self.cancelled = Event()
        self.request_pending = Event()

    def cancel(self):
        self.cancelled.set()
        if self.job:
            self.job.close()

    def _request(self, path, body=None, timeout=3):
        if self.cancelled.is_set() or self.process.poll() is not None:
            raise RuntimeError("The local model worker has stopped.")
        connection = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        payload = None if body is None else json.dumps(body).encode("utf-8")
        try:
            connection.request("GET" if payload is None else "POST", "/api/" + path,
                               body=payload, headers={"Content-Type": "application/json"})
            if path == "chat":
                self.request_pending.set()
            response = connection.getresponse()
            if response.status != 200:
                error = response.read(4096).decode("utf-8", "replace")
                raise RuntimeError(f"Ollama HTTP {response.status}: {error}")
            yield response
        finally:
            if path == "chat":
                self.request_pending.clear()
            connection.close()

    def get(self, path):
        request = self._request(path)
        try:
            return json.load(next(request))
        finally:
            request.close()

    def __enter__(self):
        server = shutil.which("ollama")
        if not server:
            raise RuntimeError("Ollama was not found on PATH.")
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{self.port}", OLLAMA_NO_CLOUD="1",
                   OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1",
                   OLLAMA_CONTEXT_LENGTH=str(self.context), OLLAMA_KEEP_ALIVE="10m",
                   OLLAMA_DEBUG="0", LLAMA_ARG_CACHE_RAM="0", LLAMA_ARG_CTX_CHECKPOINTS="0")
        started = CLOCK()
        self.log_file = self.log_path.open("wb")
        try:
            if self.cancelled.is_set():
                raise RuntimeError("Model startup cancelled.")
            self.process = subprocess.Popen(
                [server, "serve"], env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=CREATE_HIDDEN,
            )
            self.job = InferenceJob(self.process)
            if self.cancelled.is_set():
                raise RuntimeError("Model startup cancelled.")
            self.log_reader = Thread(target=self._copy_log, name="ollama-log", daemon=True)
            self.log_reader.start()
            while CLOCK() - started < 55:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Ollama exited. See {self.log_path}")
                try:
                    self.version = self.get("version")["version"]
                    break
                except OSError:
                    sleep(0.15)
            else:
                raise RuntimeError(f"Ollama startup timed out. See {self.log_path}")
            # Establish the listening process owns this private port before sending assets.
            listeners = psutil.Process(self.process.pid).net_connections(kind="tcp")
            if not any(item.laddr.port == self.port and item.status == psutil.CONN_LISTEN
                       for item in listeners):
                raise RuntimeError("The private Ollama port belongs to another process.")
            match = next((item for item in self.get("tags")["models"] if item["name"] == MODEL), None)
            if match is None:
                raise RuntimeError(f"Install {MODEL} explicitly in Ollama before running this project.")
            self.manifest_digest = match["digest"]
            self.ready_ms = ms(CLOCK() - started)
            return self
        except BaseException:
            self.__exit__()
            raise

    def _copy_log(self):
        with self.process.stdout as pipe:
            for line in pipe:
                if b'server config' not in line:
                    self.log_file.write(line)
                    self.log_file.flush()

    def infer(self, text, image=None, schema=None, max_tokens=64):
        message = {"role": "user", "content": text}
        if image is not None:
            message["images"] = [image]
        body = {"model": MODEL, "messages": [message], "stream": True, "think": False,
                "keep_alive": "10m", "options": {"num_ctx": self.context, "temperature": 0,
                                                 "seed": 42, "num_predict": max_tokens}}
        if schema is not None:
            body["format"] = schema
        started = CLOCK()
        fragments = []
        first = None
        last = None
        request = self._request("chat", body, timeout=self.timeout)
        try:
            for line in next(request):
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(f"Ollama stream failed: {event['error']}")
                content = event.get("message", {}).get("content")
                if content:
                    first = first or CLOCK()
                    fragments.append(content)
                if event.get("done"):
                    last = event
                    break
        finally:
            request.close()
        finished = CLOCK()
        if not fragments or last is None:
            raise RuntimeError("Inference ended without a complete model response.")
        if self.cancelled.is_set() or (schema is not None and last.get("done_reason") != "stop"):
            raise RuntimeError("The action was cancelled or the model output was truncated.")
        output = "".join(fragments)
        return output, {
            "request_start": started, "request_end": finished,
            "first_content_ms": ms(first - started), "vision_request_ms": ms(finished - started),
            "ollama_load_ms": last.get("load_duration", 0) / 1e6,
            "ollama_prompt_ms": last.get("prompt_eval_duration", 0) / 1e6,
            "ollama_decode_ms": last.get("eval_duration", 0) / 1e6,
            "prompt_tokens": last.get("prompt_eval_count"), "output_tokens": last.get("eval_count"),
            "done_reason": last.get("done_reason"),
        }

    def __exit__(self, *exc):
        try:
            self.cancel()
            if self.process:
                if not self.job and self.process.poll() is None:
                    self.process.terminate()
                self.process.wait(timeout=5)
        finally:
            if self.log_reader:
                self.log_reader.join(timeout=2)
            if self.log_file:
                self.log_file.close()
