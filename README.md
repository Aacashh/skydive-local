# AakashDive for Windows

## Launch the desktop agent

Run **Start AakashDive Mistral Realtime.cmd** for the Mistral API or use
`.\.venv\Scripts\python.exe -X utf8 -m app.desktop_operator --debug --local-cua`
for local 9B inference. The cyan pointer sits beside the Windows cursor.
Clicks still use the physical mouse. Press **Ctrl+E** to exit.

For [9B training and the stopping evaluation](training/README.md#9b-computer-use-training),
run **Run AakashDive 9B A100.cmd**. It prepares the dataset and asks before requesting an A100.

Desktop code lives in `app/`, model clients in `backends/`, and offline utilities in
`tools/`. Run modules from the repository root, for example
`python -m tools.navigation_eval`. Run desktop tests with
`python -m unittest discover -s tests -t .`. Shared protocol, policy and vision files
stay at the root because the training launchers also package them for remote workers.

## Test your voice and navigation

With your own recordings in `huma_eval_audio/`, double-click **Run AakashDive Voice Eval.cmd** to compare local voices. Open [the local report](runs/human-eval/review.html) to hear a clip and compare transcripts. Pause Live with F8 before playing audio. For real clicks, open [Voice practice](voice_practice.html) in your browser and follow the six prompts. [Scoring, voice selection and custom recordings](VOICE_EVAL.md)

## Windows experiment

**Trained navigation.** Launch **Start AakashDive Live Trained.cmd** or select **Panel → Local → Trained** while paused and resume with F8. This loads the local Qwen3.5-4B wayfinding adapter. Wait for “suggestions ready” before testing model suggestions. The standard Live launcher still uses the base 9B model.

Direct voice commands work during loading. With a browser focused try “Refresh”, “Search YouTube for Drake” or “Go to YouTube and open a Drake’s video”. The last command opens the first matching visible watch link. Search requires one accessible YouTube search field and verifies the results URL. In WhatsApp try “Open chat with Rio”, “Open the first chat” or “Minimize WhatsApp”. “Open a chat” needs a single visible conversation. See the [replay and training notes](docs/strategy/18-live-command-replay.md).

**Multi-turn workflows.** Try “Use Profile for this form”, then “Fill city in Shipping” with both named sections visible. Live can also ask local 9B for a short original draft or a drawing plan. See [Phases 4 and 5](docs/strategy/16-workflow-training.md) for supported fields, safety limits, offline evaluation and the Windows and WSL Colab training commands.

**Live now warms Qwen3.5-9B in the background for [local navigation suggestions](docs/strategy/14-live-suggestions.md).** Direct commands and exact accessibility matches keep working while it loads. Try “Show my saved websites”, then name the suggested control with “Show Bookmarks”. Model suggestions do not click. The regular Windows launcher keeps its deterministic voice route. See [live navigation](docs/strategy/12-live-navigation.md) for other examples.

**Live debugger.** Double-click **Start AakashDive Live.cmd** for real voice control with a floating activity window. Wait for Listening. **Ctrl+E exits globally** and **F8 pauses or resumes**. The Windows controller executes recognized commands immediately. Live defaults to Moonshine Small on CPU. Press F8, open Panel, pick a Voice and a Local policy, then press F8 again. Mistral voices upload detected audio. [Model choices and latency](docs/strategy/15-voice-switching.md). Planning starts local in this launcher. To opt into cloud planning, pause, open Panel, enable Auto and resume. Complex requests can then go to Mistral. The learned navigation policies stay offline.

**Navigation training.** Run **Run AakashDive Navigation.cmd** from this folder to train locally and test in isolated, offline Chrome pages. See the [failure analysis, recipe and measured limits](docs/strategy/09-navigation.md). No Colab runtime or API access is used for training.

Scroll up to inspect earlier turns. Latest returns to live output. Clear removes the visible history. The latest 500 entries are visible. Full session logs, including transcripts and potentially private text, are saved under runs/live-logs. Clear does not delete them. Closing the activity window hides it while control continues. Restore it with Activity in the main panel. The exit button and Ctrl+E stop the app but cannot reverse dispatched input.

Double-click **Start AakashDive Windows.cmd**. The panel starts listening immediately. **Ctrl+E** globally stops and exits. **F8** pauses or resumes, including when another window has focus. Stop pauses too. The panel requires both global keys. Input already dispatched and cloud requests already sent cannot be recalled.

**Voice runs automatically without approval or a wake word.** Nearby voices or playback can trigger real edits or close a window. Capture continues while commands are decoded and executed. Pause with F8 when you are not giving commands. Say “stop listening” to pause by voice. A turn ends after about 510 ms of quiet. Four pending transcripts can wait for the current action. Turns expire after 15 seconds in the queue. After a failure, stale commands are skipped and list fragments can remain in memory. “Actually, open Brave instead” cancels outstanding steps when recognized. Completed edits remain.

**Conversational lists in Live and Windows voice mode.** Focus a blank native multiline Edit or RichEdit control that exposes UI Automation text ranges. Say “Start a list of ingredients for me, starting with wheat, flour.” Wait for the activity window to show the verified count. Then try “Sugar”, “Actually, brown sugar”, “Another brown sugar” and “Done”. A numbered list works too. Commas and “and” separate items. Check the proposed split in Activity. Short phrases can be taken as items while a list is active, including nearby speech.

Say “Pause list” to keep listening for other commands. “Resume list” checks the original editor and draft. A new task, focus change during a follow-up, or a gap over 45 seconds before the next item can suspend collection. If setup found no editor, focus a blank one and explicitly resume. After an uncertain write, check the text before resuming. One resume reconciles the pending operation and a second may be needed for later draft items. “Never mind” withdraws pending list changes and leaves completed edits in place. “Done” ends the active list and releases any unverified draft. Up to eight paused lists live in memory until the panel exits. Browser fields, spreadsheet cells, typed previews and combined launch-and-list commands do not start conversational collection.

**Speech provider.** Both Windows launchers use local voice detection. With MISTRAL_API_KEY or MISTRAL_KEY configured they stream detected speech, including nearby voices and a short lead-in, to Voxtral Mini Transcribe Realtime 3 as you speak. This can cost credits even for interrupted turns. Only final transcripts can trigger commands. Without a key the default is Whisper Small. Pause with F8, uncheck **Voxtral Realtime 3** and resume for local transcription. The Auto option controls planning separately. To type a task, pause first and use Preview and Run on Windows.

* Try “Go to x.com” for an HTTPS hostname in the default browser. A launch alone is logged as unknown. Use “Open link Help”, “Open item Budget”, “Open tab Projects” or “Open Mira’s chat” in focused WhatsApp. These need a unique visible accessible control. Arbitrary contacts cannot be recovered from garbled speech.
* “Never mind” during an utterance suppresses non-dictation commands. As a separate follow-up within 12 seconds it can restore a verified single selection if the UI Automation provider supports it and the window, focus and last input are unchanged. During an active command it stops work. Restoring a selection does not guarantee the app closed a detail pane. A hard stop never dispatches an undo.
* Try “Draw me a picture of a flower.” “Draw me something” defaults to a flower. Auto can provide custom geometry.

* Try “Um, open Notepad, then open a new tab and make a list of bread, apples and tea.” Follow with “Add milk to that list.” The controller checks the focused process, tab count and Notepad text. Fresh lists need a blank editor. Appending moves to the end. If an edit cannot be verified, inspect the result before trying again.
* “Open my browser” uses the single recognized browser shortcut pinned in the Windows taskbar folder. Name the browser if multiple pins match. “Close the window” requests a normal close on the captured foreground window. The panel skips itself. Save prompts are left to you.
* Try “Switch to Notepad then type hello”, “Press Control plus A”, “Click File” or “Scroll down”. Dictation after “type” is literal through the end of the turn. Click uses a unique visible accessible name with up to two rechecks. Click and scroll move the real pointer. Generic input dispatch cannot prove app-specific outcomes. Typing requires a non-password editor. Use a unique title to switch windows.
* Direct workflows support up to 12 operations. Auto can ask Flash to normalize unfamiliar Notepad, tab and browser requests. Window titles, controls and screenshots stay local. See [the desktop practice recipe](training/DESK.md) for training, evaluation and deployment limits.
* Setup on another PC requires a cached Systran faster-whisper-small model. Run `.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"` once with network access. Runtime uses local files only and tries CUDA before CPU.

* For a verified workflow try “Calculate 42 times 7, then write the result in Notepad, then draw a house in Paint.”

Try `Calculate 42 * 7 then note Total = {result} then draw a house and a tree in Paint`. Use English Windows 11 with standard Calculator, modern Notepad and Paint. Run as a normal user on an unlocked desktop. Keep the active app focused and avoid typing during execution.

* Cyan brackets and a **DIVE** badge mark the Windows pointer during direct actions and physical mouse control. The marker is click-through and leaves your system cursor settings intact.
* **Separate Dive cursor** indicates the target while UI Automation invokes Calculator controls and focuses a fresh Notepad editor. Notepad uses verified keyboard input. Drawing runs in a separate 640 × 400 window, writes a new PNG under `runs/windows`, checks the saved pixels and opens it in Paint. This mode does not require physical mouse motion. Uncheck the option for physical clicks and freehand Paint strokes. In physical mode pointer movement during input stops execution.
* **Auto** starts enabled when a Mistral key is configured. Short supported commands stay local. For complex tasks, planning can send the full typed request to `mistral-5-flash`, including any note text in that request. Custom art can require a separate drawing request. Calls can cost credits. No screenshots, app observations or earlier task history are included. Uncheck Auto for local-only use.
* **GUI-Owl v3** optionally checks candidate button crops on the local GPU. It uses the reward adapter in `training/output/aakash-l4-12a21918f9` and the pinned base in `training/output/owl-base`. A disagreement stops the task. Independent drawing bypasses native Paint buttons. The first run can take around two minutes to load the model. Loaded weights are reused for up to three minutes between runs, and visual decisions are cleared after each run.
* Calculator, note and Paint workflows have at most six steps. Calculator supports two whole numbers with +, - or *. A one-line draft can reference the latest verified calculation in **this run** using `{result}`. Preview changes, expiry and terminal events clear the plan. The panel clears the request on success. Windows applications, starter documents and PNGs can retain data after the task ends. Use Save in Notepad to keep edits.

[Workflow results and inference checks](docs/results/windows/workflows-v3.md) · [Training recipe](docs/results/windows/dataset-v2.md) · [Physical Paint example](docs/results/windows/paint.png)

## Browser workspace

Double-click **Start AakashDive.cmd** to open a dedicated Chrome or Edge window. Type a request or click **Speak**, check the transcript, then choose **Preview plan**. Review the list and canvas thumbnail. **Run plan** approves the displayed steps for this workspace. Try these in order.

1. Draw a house then add a tree and draw a sun
2. Make the roof blue then move the left window right 10 pixels
3. Set shipping city to Pune then set its PIN to 411001
4. Do the same for billing then add task Verify the parcel then note Call tomorrow

The cyan arrow and DIVE badge follow the browser mouse during execution. Drawing uses mouse-down, sampled movement and release. Address, task and note changes click the owned field before the operator updates it and checks the result. This launcher stays inside its own browser workspace. [Mouse demo](docs/results/operator/mouse-demo.gif) · [Training and evaluation](docs/results/operator/README.md)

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
.\.venv\Scripts\python.exe -B -m tools.prepare_assets
```

## Compact address-only fallback

Run `python -B -m app.skydive` for the compact Tk app. The draft opens with sample addresses. Choose **Edit** on a field, type over the selected value and press Enter. Check the preview before confirming. **Undo last edit** previews one reversal and also needs confirmation.

**Speech is experimental.** Local speech recognized 6 of 22 valid edits on a broader clean synthetic replay and proposed three wrong values. Check names and digits closely. [Product review, evidence and release gaps](docs/results/voice-dev/README.md) · [New training data and reward experiment](docs/results/contrast-v1/README.md)

Local speech is the default. Mistral is optional. Neither path needs a GPU or Ollama. For typing alone in the compact app, Python 3.13 with Tk is enough.

1. Select **Local** for offline recognition or **Mistral** for cloud transcription. Type anytime without using a speech service.
2. Click **Speak**, wait for **Listening**, and say “Please change my shipping city to New Delhi.” First use may take several seconds to load. Click **Done** or wait for the ten-second limit. Local partials are display-only. Correct a misheard value with **Edit** or change the transcript and press Enter.
3. Check both values and click **Confirm edit** within ten seconds. Try “Set billing PIN code to 110001” or “Replace New Delhi with York in the shipping city.” Use one field per turn. The English grammar accepts city names up to four parts and five or six postal digits. You can say “oh” for zero or “double” or “triple” before a single digit. It checks format only.

**Mistral setup.** Select Mistral and click **API key…** to enter your own masked session key. Blank restores the configured default. For reuse, set MISTRAL_API_KEY or MISTRAL_KEY in the process environment or a private .env file in the repository root. A parent-folder .env is also supported. The app checks process, project, then parent. Restart after file changes. Never commit or share keys.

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
.\.venv\Scripts\python.exe -X utf8 -B -m tools.form_demo safety
.\.venv\Scripts\python.exe -X utf8 -B -m tools.form_demo interrupt
.\.venv\Scripts\python.exe -X utf8 -B -m tools.form_demo draft --cases 4
```

**Stop with Ctrl+Alt+F10**, the red Stop button, Escape in the form or window close. A stopped test must be restarted. The safety check sends a message to its own registered hotkey thread and attempts a stale write. The interrupt check invokes Stop while Qwen has an outstanding request. The draft check asks Qwen to locate each row, moves the fields after the first edit, corrects the delivery address and verifies the final values. Submit stays disabled. Check the per-run JSON in `runs/form-*/result.json`. A deliberately interrupted draft exits unsuccessfully.

The form uses fixed synthetic instructions and approved values. There is no pointer, keyboard injection, browser automation, clipboard or external submission tool. Isolation is enforced by the application. This test runs on the Windows host. For optional local audio replay, add `--synthetic-wav` to the draft command after generating the clips.

## Run on this laptop

The Python environment, speech assets and synthetic benchmark clips are already provisioned here. Run the commands from this directory using PowerShell on your interactive desktop. Replace the example title with the exact title of the open window you want the model to inspect. With no text or WAV argument, press Enter to record a four-second question. Press Ctrl+C to exit.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m app.live --window 'Exact window title'
.\.venv\Scripts\python.exe -X utf8 -B -m app.live --window 'Exact window title' --text 'What is selected?'
.\.venv\Scripts\python.exe -X utf8 -B -m tools.benchmark --trials 12
```

Use `--size 384` or `--crop LEFT TOP RIGHT BOTTOM` to reduce what goes to the model. The default is the complete selected window downscaled to at most 640 px on its long edge. A minimized, ambiguous or unusable window produces an error. Hardware-accelerated, protected or remotely rendered content can fail with this Win32 capture backend. Test those applications before relying on it. [Pillow window capture](https://pillow.readthedocs.io/en/stable/reference/ImageGrab.html)

### Install on a second Windows machine

Use 64-bit Python 3.13 with Tk, uv, a CUDA-capable Ollama install and a recent NVIDIA driver. Install the local multimodal `qwen3.5:4b` tag separately with `ollama pull qwen3.5:4b`. Downloading dependencies is a one-time setup step. The runtime reuses installed assets.

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -B -m tools.prepare_assets
.\make_fixtures.ps1
```

The PowerShell 7 fixture generator uses the installed Microsoft Zira Desktop voice. It generates eight benchmark clips and four form commands. The GPU checks need `nvidia-smi` on PATH. The model and projector digests in [assets.lock.json](assets.lock.json) identify the installed files on the tested laptop. Ollama tags can move. The benchmark records the actual manifest digest each time.

## Runtime behavior

- The default microphone uses 16 kHz mono if available. A device with another native rate is resampled in the prototype. Recognition advances in real time and exposes partials. Qwen receives the finalized text and a fresh frame. PNG bytes and audio stay in memory during live use.
- Ollama uses a private IPv4 loopback port, one inference slot and 2,048 context tokens, with cloud features disabled. This client starts and stops its own model process. Its host prompt cache and context checkpoints are disabled to fit current system RAM. [Ollama local-only mode](https://docs.ollama.com/faq), [llama.cpp memory settings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- The benchmark opens a synthetic window, checks a visual marker on its capture, replays words at recorded speed, and verifies Qwen's answer against an independent fixture answer. It measures continuous capture and overlaps real ASR decoding of a separate clip with vision inference. The benchmark writes only synthetic inputs, outcomes, sample counters and diagnostics under `runs/`.
- The live inspector has no write tools. Its microphone path records only during a requested turn. The separate draft harness changes only its own synthetic fields. A Windows Job Object limits model shutdown to the private worker and its children.

The source is [Apache 2.0](LICENSE). Keep the upstream license terms with Ollama, Python packages, and the Qwen and Zipformer model artifacts. [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Zipformer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26)
