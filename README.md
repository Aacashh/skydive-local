# Skydive local for Windows

Inspect a selected Windows window or test a restricted form-filling loop with local Qwen3.5 4B. The prototype runs Zipformer speech recognition on the CPU, captures one window on a dedicated thread and streams replies from a private Ollama worker on the RTX 2060. Live inspection is read-only. The draft test can write only to an in-memory form it creates.

[Implementation review and measured results](docs/STATUS.md) · [Speech and vision benchmark](BENCHMARK.md) · [Training scripts and data](training/README.md) · [Research and implementation plan](docs/plan/README.md)

## Run the isolated draft test

Use an interactive Windows desktop. The three checks below use prewritten text, open their own test window and exit automatically. No microphone is opened. Run them in order.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -v
.\.venv\Scripts\python.exe -X utf8 -B form_demo.py safety
.\.venv\Scripts\python.exe -X utf8 -B form_demo.py interrupt
.\.venv\Scripts\python.exe -X utf8 -B form_demo.py draft --cases 4
```

**Stop with Ctrl+Alt+F10**, the red Stop button, Escape in the form or window close. A stopped test must be restarted. The safety check sends a message to its own registered hotkey thread and attempts a stale write. The interrupt check invokes Stop while Qwen has an outstanding request. The draft check asks Qwen to locate each row, moves the fields after the first edit, corrects the delivery address and verifies the final values. Submit stays disabled. Check the per-run JSON in `runs/form-*/result.json`. A deliberately interrupted draft exits unsuccessfully.

The form uses fixed synthetic instructions and approved values. There is no pointer, keyboard injection, browser automation, clipboard or external submission tool. Isolation is enforced by the application. This test runs on the Windows host. For optional local audio replay, add `--synthetic-wav` to the draft command after generating the clips.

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

The PowerShell 7 fixture generator uses the installed Microsoft Zira Desktop voice. It generates eight benchmark clips and four form commands. The GPU checks need `nvidia-smi` on PATH. The model and projector digests in [assets.lock.json](assets.lock.json) identify the installed files on the tested laptop. Ollama tags can move. The benchmark records the actual manifest digest each time.

## Runtime behavior

- The default microphone uses 16 kHz mono if available. A device with another native rate is resampled in the prototype. Recognition advances in real time and exposes partials. Qwen receives the finalized text and a fresh frame. PNG bytes and audio stay in memory during live use.
- Ollama uses a private IPv4 loopback port, one inference slot and 2,048 context tokens, with cloud features disabled. This client starts and stops its own model process. Its host prompt cache and context checkpoints are disabled to fit current system RAM. [Ollama local-only mode](https://docs.ollama.com/faq), [llama.cpp memory settings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- The benchmark opens a synthetic window, checks a visual marker on its capture, replays words at recorded speed, and verifies Qwen's answer against an independent fixture answer. It measures continuous capture and overlaps real ASR decoding of a separate clip with vision inference. The benchmark writes only synthetic inputs, outcomes, sample counters and diagnostics under `runs/`.
- The live inspector has no write tools. Its microphone path records only during a requested turn. The separate draft harness changes only its own synthetic fields. A Windows Job Object limits model shutdown to the private worker and its children.

The source is [Apache 2.0](LICENSE). Keep the upstream license terms with Ollama, Python packages, and the Qwen and Zipformer model artifacts. [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Zipformer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26)
