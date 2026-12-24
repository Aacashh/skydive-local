"""Speech model selection. Import heavyweight runtimes only for the active voice."""
from multiprocessing import get_context
from pathlib import Path
from threading import Lock

from app.local_voice import LocalVoice, VoxtralVoice, transcript

MOON = {"Moonshine Small · CPU": "small", "Moonshine Medium · CPU": "medium",
        "Moonshine Tiny · CPU": "tiny"}
WHISPER = "Whisper Small · local GPU"
DESKTOP = "Whisper Small · desktop vocabulary"
REALTIME = "Mistral Voxtral Realtime 3 · cloud"
BATCH = "Mistral Voxtral Mini latest · cloud"
COHERE = "Cohere Transcribe 2.0 Nano · local"
COHERE_ID = "CohereLabs/cohere-transcribe-2.0-nano"
QWEN = {f"Qwen3 ASR {size} · local": f"Qwen/Qwen3-ASR-{size}-hf"
        for size in ("0.6B", "1.7B")}
HF_MODELS = {COHERE: COHERE_ID, **QWEN}
CHOICES = (*MOON, WHISPER, DESKTOP, *HF_MODELS, REALTIME, BATCH)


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


class TransformersVoice:
    def __init__(self, name):
        self.name = name
        model_id = HF_MODELS[name]
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install requirements-cohere.txt for local Transformers speech") from exc
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id).to(device).eval()
        self.device = name.removesuffix("local") + device.upper()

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


def _local_worker(pipe, name):
    # Process lifetime bounds CUDA context and allocator lifetime on Windows.
    try:
        model = TransformersVoice(name) if name in HF_MODELS else LocalVoice(desktop=name == DESKTOP)
        label = "Whisper Small desktop" if name == DESKTOP else "Whisper Small"
        pipe.send(model.device if name in HF_MODELS else f"{label} · {model.device}")
        while True:
            data = pipe.recv()
            if data is None:
                break
            heard = []
            model.decode(data, report=lambda raw,why: heard.append((raw,why)))
            pipe.send(heard[-1] if heard else ("","No speech"))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(RuntimeError(f"{name} failed: {exc}"))
    finally:
        pipe.close()


class LocalWorker:
    def _receive(self):
        result = self.pipe.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def __init__(self, stop, name):
        self.name = name
        self.session = vad()
        ctx = get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_local_worker,args=(child,name),daemon=True)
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

    def decode(self, samples, *, report=None):
        self.pipe.send(samples)
        if not self.pipe.poll(60 if self.name in QWEN else 15):
            raise TimeoutError(f"{self.name} timed out")
        raw,why = self._receive()
        if not raw and report:
            report("",why)
            return ""
        return transcript(raw, report)

    def close(self):
        self.pipe.close()
        self.process.join(.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()


def load_voice(name, stop):
    if name in MOON:
        return Moonshine(name,stop)
    if name in (WHISPER, DESKTOP) or name in HF_MODELS:
        return LocalWorker(stop, name)
    return {BATCH:BatchVoice, REALTIME:VoxtralVoice}[name](stop)
