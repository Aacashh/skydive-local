"""Speech model selection. Import heavyweight runtimes only for the active voice."""
from multiprocessing import get_context
from pathlib import Path
from threading import Lock

from app.local_voice import (
    LocalVoice,
    VoxtralVoice,
    preprocess_audio,
    sanitize_context_terms,
    transcript,
)
from app.vram_budget import default_cpu_threads, query_vram_mib

MOON = {"Moonshine Small · CPU": "small", "Moonshine Medium · CPU": "medium",
        "Moonshine Tiny · CPU": "tiny"}
WHISPER = "Whisper Small · local GPU"
DESKTOP = "Whisper Small · desktop vocabulary"
DESKTOP_CPU = "Whisper Small · desktop (CPU · 0 VRAM)"
PARAKEET = "Parakeet TDT 0.6B · CPU (0 VRAM)"
REALTIME = "Mistral Voxtral Realtime 3 · cloud"
BATCH = "Mistral Voxtral Mini latest · cloud"
COHERE = "Cohere Transcribe 2.0 Nano · local"
COHERE_ID = "CohereLabs/cohere-transcribe-2.0-nano"
QWEN = {f"Qwen3 ASR {size} · local": f"Qwen/Qwen3-ASR-{size}-hf"
        for size in ("0.6B", "1.7B")}
HF_MODELS = {COHERE: COHERE_ID, **QWEN}
CHOICES = (*MOON, WHISPER, DESKTOP, DESKTOP_CPU, PARAKEET, *HF_MODELS, REALTIME, BATCH)
PARAKEET_DIR = Path(__file__).resolve().parent.parent / "assets" / "parakeet-tdt-0.6b-v2-int8"
PARAKEET_REQUIRED_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
TRANSFORMERS_CUDA_MIN_FREE_MIB = 2500


def _parakeet_ready(assets_dir=PARAKEET_DIR) -> bool:
    assets_path = Path(assets_dir)
    return all((assets_path / name).is_file() for name in PARAKEET_REQUIRED_FILES)


def is_backend_available(
    name: str,
    *,
    parakeet_dir=None,
    check_api_key: bool = False,
) -> bool:
    """Return True if local weights/dependencies for `name` are present."""
    if name == PARAKEET:
        return _parakeet_ready(PARAKEET_DIR if parakeet_dir is None else parakeet_dir)
    if name in MOON:
        size = MOON[name]
        root = Path(__file__).resolve().parent.parent / "assets/moonshine/download.moonshine.ai/model"
        return (root / (size + "-streaming-en") / "quantized_26_11_02" / "tokenizer.bin").is_file()
    if name in HF_MODELS:
        import importlib.util
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )
    if name in (REALTIME, BATCH):
        if not check_api_key:
            return True
        from app.mistral_voice import configured_key
        return bool(configured_key())
    return name in (WHISPER, DESKTOP, DESKTOP_CPU)


def available_voice_models(*, parakeet_dir=None, check_api_key: bool = False) -> tuple[str, ...]:
    """Return the subset of `CHOICES` whose local weights/dependencies are installed."""
    return tuple(
        name for name in CHOICES
        if is_backend_available(name, parakeet_dir=parakeet_dir, check_api_key=check_api_key)
    )


def vad():
    from faster_whisper.vad import get_vad_model
    return get_vad_model().session


class Moonshine:
    streaming = True

    def __init__(self, name, stop):
        from moonshine_voice import ModelArch, Transcriber
        self.session = vad()
        self.stop = stop
        self.device = name
        self.lock = Lock()
        size = MOON[name]
        root = Path(__file__).resolve().parent.parent/"assets/moonshine/download.moonshine.ai/model"
        path = root / (size+"-streaming-en") / "quantized_26_11_02"
        if not (path/"tokenizer.bin").exists():
            raise RuntimeError("Install Moonshine "+size+" streaming weights first.")
        self.model = Transcriber(path, getattr(ModelArch,size.upper()+"_STREAMING"),
                                 update_interval=.32)

    def stream(self, blocks, preview):
        # Serialize native calls across adjacent VAD clips and close.
        with self.lock:
            if self.stop.is_set() or self.model is None:
                return ""
            with self.model.create_stream() as stream:
                def changed(event):
                    line = getattr(event,"line",None)
                    if line and line.text and line.has_text_changed:
                        preview(line.text)
                stream.add_listener(changed)
                stream.start()
                for block in blocks:
                    if self.stop.is_set():
                        return ""
                    stream.add_audio(block.tolist(),16000)
                result = stream.stop()
                return " ".join(line.text for line in result.lines).strip() if result else ""

    def decode(self, samples, *, report=None):
        return transcript(samples.result.result(timeout=15), report)

    def close(self):
        with self.lock:
            if self.model is not None:
                self.model.close()
                self.model = None


class BatchVoice:
    device = BATCH
    def __init__(self, stop):
        from app.mistral_voice import configured_key
        self.key = configured_key()
        if not self.key:
            raise ValueError("Configure a Mistral key or select local speech.")
        self.stop = stop
        self.session = vad()

    def decode(self, samples, *, report=None):
        from app.mistral_voice import transcribe
        return transcript(transcribe(samples, self.key, self.stop), report)


class ParakeetVoice:
    """Optional zero-VRAM CPU NeMo transducer via already-installed sherpa-onnx."""

    def __init__(self, assets_dir=PARAKEET_DIR):
        assets_path = Path(assets_dir)
        if not _parakeet_ready(assets_path):
            raise RuntimeError(
                f"Parakeet TDT 0.6B weights not found in {assets_path}. "
                "Download sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 into "
                "assets/parakeet-tdt-0.6b-v2-int8/ (tokens.txt, encoder.int8.onnx, "
                "decoder.int8.onnx, joiner.int8.onnx)."
            )
        import sherpa_onnx
        self.session = vad()
        self.device = PARAKEET
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=str(assets_path / "tokens.txt"),
            encoder=str(assets_path / "encoder.int8.onnx"),
            decoder=str(assets_path / "decoder.int8.onnx"),
            joiner=str(assets_path / "joiner.int8.onnx"),
            model_type="nemo_transducer",
            provider="cpu",
            num_threads=default_cpu_threads(),
        )

    def decode(self, samples, *, report=None):
        audio = preprocess_audio(samples, rate=16000, pad_ms=100)
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        self.recognizer.decode_stream(stream)
        raw = getattr(stream.result, "text", "").strip()
        return transcript(raw, report)

    def close(self):
        pass


class TransformersVoice:
    def __init__(self, name, *, device="auto"):
        self.name = name
        model_id = HF_MODELS[name]
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install requirements-cohere.txt for local Transformers speech") from exc
        req = (device or "auto").strip().lower()
        target_device = "cpu"
        if req != "cpu" and torch.cuda.is_available():
            vram = query_vram_mib()
            free = vram[2] if vram is not None else None
            if req == "cuda":
                if free is None or free >= 1800:
                    target_device = "cuda"
            elif free is not None and free >= TRANSFORMERS_CUDA_MIN_FREE_MIB:
                target_device = "cuda"
        self.processor = AutoProcessor.from_pretrained(model_id)
        if target_device == "cuda":
            try:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch.float16)
            except TypeError:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch.float16)
        else:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id)
        self.model = model.to(target_device).eval()
        self.device = name.removesuffix("local") + target_device.upper()

    def decode(self, samples, *, report=None):
        if self.name in QWEN:
            inputs = self.processor.apply_transcription_request(
                samples, language="en", return_tensors="pt"
            ).to(self.model.device, dtype=self.model.dtype)
            outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
            generated = outputs[:, inputs["input_ids"].shape[1]:]
            raw = self.processor.decode(generated, skip_special_tokens=True,
                                        return_format="transcription_only")[0]
            return transcript(raw, report)

        inputs = self.processor.apply_transcription_request(samples, language="en").to(
            self.model.device, dtype=self.model.dtype)
        outputs = self.model.generate(**inputs)
        raw = self.processor.decode(outputs, skip_special_tokens=True,
                                    audio_chunk_index=inputs["audio_chunk_index"])[0]
        return transcript(raw, report)


def _local_worker(pipe, name, device="auto"):
    # Process lifetime bounds CUDA context and allocator lifetime on Windows.
    try:
        if name in HF_MODELS:
            model = TransformersVoice(name, device=device)
            pipe.send(model.device)
        elif name == PARAKEET:
            model = ParakeetVoice()
            pipe.send(model.device)
        else:
            resolved_device = "cpu" if name == DESKTOP_CPU else device
            is_desktop = name in (DESKTOP, DESKTOP_CPU)
            model = LocalVoice(desktop=is_desktop, device=resolved_device)
            label = "Whisper Small desktop" if is_desktop else "Whisper Small"
            pipe.send(f"{label} · {model.device}")
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            if isinstance(msg, tuple) and len(msg) == 2:
                tag, payload = msg
                if tag == "context":
                    if hasattr(model, "update_context"):
                        model.update_context(payload)
                    continue
                if tag == "decode":
                    data = payload
                else:
                    continue
            else:
                data = msg
            heard = []
            model.decode(data, report=lambda raw, why: heard.append((raw, why)))
            pipe.send(heard[-1] if heard else ("", "No speech"))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send(RuntimeError(f"{name} failed: {exc}"))
        except (OSError, BrokenPipeError, ValueError):
            pass
    finally:
        pipe.close()


class LocalWorker:
    def _receive(self):
        result = self.pipe.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def __init__(self, stop, name, *, device="auto"):
        self.name = name
        resolved_device = "cpu" if name in (DESKTOP_CPU, PARAKEET) else (device or "auto").strip().lower()
        self.requested_device = resolved_device
        self._send_lock = Lock()
        self._last_context = None
        self.session = vad()
        ctx = get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_local_worker, args=(child, name, resolved_device), daemon=True)
        self.process.start()
        child.close()
        try:
            for _ in range(9000 if name in HF_MODELS else 600):
                if stop.is_set():
                    raise RuntimeError("Stopped")
                if self.pipe.poll(.1):
                    self.device = self._receive()
                    break
            else:
                raise TimeoutError(f"{name} startup timed out")
        except Exception:
            self.close()
            raise
        self.is_cpu = ("CPU" in str(self.device)) or resolved_device == "cpu"

    def _pipe_lock(self):
        lock = getattr(self, "_send_lock", None)
        if lock is None:
            lock = Lock()
            self._send_lock = lock
        return lock

    def update_context(self, terms):
        """Non-blocking, thread-safe, deduplicated push of visible-screen UIA terms."""
        cleaned = sanitize_context_terms(terms)
        with self._pipe_lock():
            if cleaned == getattr(self, "_last_context", None):
                return
            if self.process.is_alive() and not self.pipe.closed:
                try:
                    self.pipe.send(("context", cleaned))
                    self._last_context = cleaned
                except (OSError, BrokenPipeError, ValueError):
                    pass

    def decode(self, samples, *, report=None):
        with self._pipe_lock():
            self.pipe.send(("decode", samples))
        timeout = 60 if self.name in QWEN else (25 if self.is_cpu else 15)
        if not self.pipe.poll(timeout):
            raise TimeoutError(f"{self.name} timed out")
        raw, why = self._receive()
        if not raw and report:
            report("", why)
            return ""
        return transcript(raw, report)

    def close(self):
        with self._pipe_lock():
            if self.process.is_alive() and not self.pipe.closed:
                try:
                    self.pipe.send(None)
                except (OSError, BrokenPipeError, ValueError):
                    pass
            self.pipe.close()
        self.process.join(.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()


def load_voice(name, stop, *, device="auto"):
    if name in MOON:
        return Moonshine(name, stop)
    if name in (WHISPER, DESKTOP, DESKTOP_CPU, PARAKEET) or name in HF_MODELS:
        resolved = "cpu" if name in (DESKTOP_CPU, PARAKEET) else device
        return LocalWorker(stop, name, device=resolved)
    return {BATCH: BatchVoice, REALTIME: VoxtralVoice}[name](stop)
