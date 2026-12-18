# AakashDive for Windows

## Windows experiment

Double-click **Start AakashDive Windows.cmd**. Choose **Preview**, review the full task list and artwork, then **Run on Windows** within 90 seconds. **Ctrl+Alt+F10** stops execution. Use **Stop** to discard a pending plan. An in-flight cloud request may still finish. Stopping leaves existing changes in place.

Click **Speak (Voxtral)** or press **F8** in the panel to dictate a command. The app streams the selected Windows microphone to Mistral for speech detection and transcription until the end of your turn, up to 20 seconds. **Done** ends the recording early. Review or edit the transcript, then preview and approve the task as usual. Try saying “Calculate 42 times 7, then write the result in Notepad, then draw a house in Paint.”

Try `Calculate 42 * 7 then note Total = {result} then draw a house and a tree in Paint`. Use English Windows 11 with standard Calculator, modern Notepad and Paint. Run as a normal user on an unlocked desktop. Keep the active app focused and avoid typing during execution.

* **Separate Dive cursor** indicates the target while UI Automation invokes Calculator controls and focuses a fresh Notepad editor. Notepad uses verified keyboard input. Drawing runs in a separate 640 × 400 window, writes a new PNG under `runs/windows`, checks the saved pixels and opens it in Paint. This mode does not require physical mouse motion. Uncheck the option for physical clicks and freehand Paint strokes. In physical mode pointer movement during input stops execution.
* **Auto** starts enabled when a Mistral key is configured. Short supported commands stay local. For complex tasks, Preview can send the full typed request to `mistral-5-flash`, including any note text in that request. Custom art can require a separate drawing request. Calls can cost credits. No screenshots, app observations or earlier task history are included. Uncheck Auto for local-only use.
* **GUI-Owl v3** optionally checks candidate button crops on the local GPU. It uses the reward adapter in `training/output/aakash-l4-12a21918f9` and the pinned base in `training/output/owl-base`. A disagreement stops the task. Independent drawing bypasses native Paint buttons. The first run can take around two minutes to load the model. Loaded weights are reused for up to three minutes between runs, and visual decisions are cleared after each run.
* Each task has at most six steps. Calculator supports two whole numbers with +, - or *. A one-line draft can reference the latest verified calculation in **this run** using `{result}`. Preview changes, expiry and terminal events clear the plan. The panel clears the request on success. Windows applications, starter documents and PNGs can retain data after the task ends. Use Save in Notepad to keep edits.

[Workflow results and inference checks](docs/results/windows/workflows-v3.md) · [Training recipe](docs/results/windows/dataset-v2.md) · [Physical Paint example](docs/results/windows/paint.png)

## Browser workspace

Double-click **Start AakashDive.cmd** to open a dedicated Chrome or Edge window. Type a request or click **Speak**, check the transcript, then choose **Preview plan**. Review the list and canvas thumbnail. **Run plan** approves the displayed steps for this workspace. Try these in order.

1. Draw a house then add a tree and draw a sun
2. Make the roof blue then move the left window right 10 pixels
3. Set shipping city to Pune then set its PIN to 411001
4. Do the same for billing then add task Verify the parcel then note Call tomorrow

The teal pointer follows the browser mouse. Drawing uses mouse-down, sampled movement and release. Address, task and note changes click the owned field before the operator updates it and checks the result. This launcher stays inside its own browser workspace. [Mouse demo](docs/results/operator/mouse-demo.gif) · [Training and evaluation](docs/results/operator/README.md)

**Watch progress.** Toggle **Task sheet** to show or hide a compact summary by workspace. Try “Set city to Pune” to see the [clarification bubble](docs/results/operator/clarification.png). Pick an address and check the new preview. If a target moves, AakashDive checks for a completed edit before retrying up to twice. An unexpected draft change stops the session.

**Streaming.** With cloud planning, completed steps can appear as they arrive. **Run first step only** is available for a validated first text edit. It changes only that item. Review and approve the remaining plan separately. If the service fails or you cancel, completed changes remain. Canvas previews wait for complete geometry. See the [routing and recovery report](docs/results/operator/recovery.md) and [short research note](docs/recovery-notes.md).

**Interruption.** Pause preserves completed steps and discards any unfinished stroke. Resume retries the unfinished step. Cancel drops the remaining queue. Moving the pointer over the page during execution, switching windows or pressing a key can pause movement. Escape, Stop and Ctrl+Alt+F10 end the session. Reopen to restart. New or resumed plans require approval within 90 seconds of preview. Undo last step requires a new confirmation and works within the current session.

**Memory.** Follow-ups use verified steps. By default memory disappears on close. Enabling Remember on this computer stores the current drafts, named canvas paths and 12 recent step summaries in plain text under `runs/aakashdive/memory.json`. Uncheck to remove that file. There is no automatic execution on restore. Save SVG creates a separate editable drawing in the same directory. These files can contain personal information.

**Routing.** Local plan handles supported commands without an API call. Auto tries local parsing for up to three short commands and uses Mistral for longer or unrecognized requests. Mistral plan always uses `mistral-small-latest`. For custom art try “Draw a sailboat on water with two sails, a red hull and a flag”. Each plan accepts at most 12 actions and 24 expanded steps. The browser validates pointer samples before committing a stroke. Complex drawings may have incorrect proportions. Check the preview.

**Cloud privacy.** Mistral planning sends the request, last target, up to six recent summaries and canvas geometry to Mistral. Summaries may include prior names, postal codes and note text. Mistral voice separately uploads a recorded clip for transcription. Both settings start local. Set an optional key under Speech and planning or configure a private `.env`. Requests may cost API credits. Cancelling cannot recall data already sent.

**Setup.** Use 64-bit Python 3.13 with Tk, uv and an installed Chrome or Edge browser. From this directory run the following once. Preparing speech assets is optional for typing.

```powershell
uv venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -B prepare_assets.py
```

## Compact address-only fallback

Run `python -B skydive.py` for the compact Tk app. The draft opens with sample addresses. Choose **Edit** on a field, type over the selected value and press Enter. Check the preview before confirming. **Undo last edit** previews one reversal and also needs confirmation.

**Speech is experimental.** Local speech recognized 6 of 22 valid edits on a broader clean synthetic replay and proposed three wrong values. Check names and digits closely. [Product review, evidence and release gaps](docs/results/voice-dev/README.md) · [New training data and reward experiment](docs/results/contrast-v1/README.md)

Local speech is the default. Mistral is optional. Neither path needs a GPU or Ollama. For typing alone in the compact app, Python 3.13 with Tk is enough.

1. Select **Local** for offline recognition or **Mistral** for cloud transcription. Type anytime without using a speech service.
2. Click **Speak**, wait for **Listening**, and say “Please change my shipping city to New Delhi.” First use may take several seconds to load. Click **Done** or wait for the ten-second limit. Local partials are display-only. Correct a misheard value with **Edit** or change the transcript and press Enter.
3. Check both values and click **Confirm edit** within ten seconds. Try “Set billing PIN code to 110001” or “Replace New Delhi with York in the shipping city.” Use one field per turn. The English grammar accepts city names up to four parts and five or six postal digits. You can say “oh” for zero or “double” or “triple” before a single digit. It checks format only.

**Mistral setup.** Select Mistral and click **API key…** to enter your own masked session key. Blank restores the configured default. For reuse, set MISTRAL_API_KEY or MISTRAL_KEY in the process environment or a private .env file beside skydive.py. A parent-folder .env is also supported. The app checks process, project, then parent. Restart after file changes. Never commit or share keys.

In Mistral mode, Speak sends the recorded clip to api.mistral.ai over HTTPS after recording finishes. API charges may apply. The request includes the English language setting and voxtral-mini-latest. Draft fields and typed text stay local. The application keeps audio in memory. Cancel before recording ends to discard the clip. After transmission starts, Cancel ignores the result and cannot recall the upload. Service failures leave the draft unchanged. Select Local manually to switch back.

Changing text or leaving the window cancels a pending preview. Escape, Stop or Ctrl+Alt+F10 ends the session. Close and relaunch to start over. The app has no save, submit or external edit action.

[Phase 3 checks and limitations](docs/PHASE3.md)

## Earlier research tools

Inspect a selected Windows window or test a restricted form-filling loop with local Qwen3.5 4B. The prototype runs Zipformer speech recognition on the CPU, captures one window on a dedicated thread and streams replies from a private Ollama worker on the RTX 2060. Live inspection is read-only. The draft test can write only to an in-memory form it creates.

[Implementation review and measured results](docs/STATUS.md) · [Speech and vision benchmark](BENCHMARK.md) · [Training scripts and data](training/README.md) · [Research and implementation plan](docs/plan/README.md)

[Phase 2 results and replay commands](docs/results/grounding-02/README.md) cover 24 fresh address forms, including duplicates, missing fields and requests that should be declined.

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
