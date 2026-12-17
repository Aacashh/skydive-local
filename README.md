# Skydive local inference for Windows

Use a microphone, WAV file or typed question to inspect one selected Windows window with the local Qwen3.5 4B model. The prototype runs CPU Zipformer streaming recognition, polls a window capture on a dedicated thread, and streams responses from a private Ollama worker on the RTX 2060. The interaction ends with a text answer in the terminal. See [the measured benchmark](BENCHMARK.md) and [the broader implementation plan](docs/plan/README.md).

## Run on this laptop

The Python environment, speech assets and synthetic benchmark clips are already provisioned here. Run the commands from this directory using PowerShell on your interactive desktop. Replace the example title with the exact title of the open window you want the model to inspect. With no text or WAV argument, press Enter to record a four-second question. Press Ctrl+C to exit.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B live.py --window 'Exact window title'
.\.venv\Scripts\python.exe -X utf8 -B live.py --window 'Exact window title' --text 'What is selected?'
.\.venv\Scripts\python.exe -X utf8 -B benchmark.py --trials 12
```

Use `--size 384` or `--crop LEFT TOP RIGHT BOTTOM` to reduce what goes to the model. The default is the complete selected window downscaled to at most 640 px on its long edge. A minimized, ambiguous or unusable window produces an error. Hardware-accelerated, protected or remotely rendered content can fail with this Win32 capture backend. Test those applications before relying on it. [Pillow window capture](https://pillow.readthedocs.io/en/stable/reference/ImageGrab.html)

### Install on a second Windows machine

Use 64-bit Python 3.13 with Tk, uv, a CUDA-capable Ollama install and a recent NVIDIA driver. Install the local multimodal `qwen3.5:4b` tag separately with `ollama pull qwen3.5:4b`. Downloading dependencies is a one-time setup step. The runtime reuses installed assets.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -B prepare_assets.py
.\make_fixtures.ps1
```

The fixture generator uses the installed Microsoft Zira Desktop voice. It generates eight local WAVs for repeatable tests. The benchmark also needs `nvidia-smi` on PATH. The model and projector digests in [assets.lock.json](assets.lock.json) identify the installed files on the tested laptop. Ollama tags can move. The benchmark records the actual manifest digest each time.

## Runtime behavior

- The default microphone uses 16 kHz mono if available. A device with another native rate is resampled in the prototype. Recognition advances in real time and exposes partials. Qwen receives the finalized text and a fresh frame. PNG bytes and audio stay in memory during live use.
- Ollama uses a private IPv4 loopback port, one inference slot and 2,048 context tokens, with cloud features disabled. This client starts and stops its own model process. Its host prompt cache and context checkpoints are disabled to fit current system RAM. [Ollama local-only mode](https://docs.ollama.com/faq), [llama.cpp memory settings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- The benchmark opens a synthetic window, checks a visual marker on its capture, replays words at recorded speed, and verifies Qwen's answer against an independent fixture answer. It measures continuous capture and overlaps real ASR decoding of a separate clip with vision inference. The benchmark writes only synthetic inputs, outcomes, sample counters and diagnostics under `runs/`.
- There are no input-actuation tools. The process can read pixels from the one selected window and listen only during a requested recording turn. Tool use remains a later milestone.

The source is [Apache 2.0](LICENSE). Keep the upstream license terms with Ollama, Python packages, and the Qwen and Zipformer model artifacts. [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Zipformer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26)
