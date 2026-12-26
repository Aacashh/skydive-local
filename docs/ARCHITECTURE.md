# AakashDive — System Architecture & Technical Reference

> **Scope:** Complete architectural documentation of the current AakashDive real-time Windows desktop computer-use agent (`d:\LLMs and stuff\skydive-local`), structured progressively from **High-Level Overview** → **Intermediate Technical Design** → **Deep-Dive Core Internals**.

---

## 1. Executive Overview & Master System Architecture

**AakashDive** is a real-time, voice- and text-driven Windows desktop Computer-Use Agent (CUA) engineered to run reliably on consumer **6 GB VRAM laptops** (RTX 2060 class) as well as cloud-accelerated endpoints. It combines:

- **Live voice & HUD text ingress** with immediate user-command priority preemption (never locking out the user during execution).
- **Tier-0 deterministic fast-paths** that execute common OS/browser/media commands with zero LLM latency.
- **Multi-turn Composition Continuity** for emails, messages, notes, and long dictation, backed by single-request high-intelligence drafting API calls and mandatory send confirmation.
- **Four swappable operating modes** (**Mistral Realtime CUA**, **Local 9B CUA**, **DeskForge 4B Grounder**, and **Rules Legacy**) plus a **Zero-VRAM-Reload Cloud Escalation Router** that delegates creative, complex, or stuck local turns to cloud reasoning without unloading local GPU weights.
- **DPI-aware perception & zero-GPU persistent memory** (SQLite WAL + FTS5) driving a **layered safety-gated Win32 actuator**.

![AakashDive Master System Architecture](diagrams/system-architecture.svg)

### End-to-End Request Lifecycle

Every spoken or typed command follows one unified, epoch-guarded pipeline orchestrated by `Panel` in [`app/desktop_operator.py`](../app/desktop_operator.py):

1. **Ingress & Preemption Gate:** Voice input (`app/local_voice.py`, `app/mistral_realtime.py`) or live HUD text (`controls(True, keep_input=True)`) enters `Panel`. If a previous turn is still running, `PreemptionController` (`app/preemption.py`) either stops immediately (`is_stop_only_command()`) or preempts the active epoch with a `PriorityCommand`, triggering `CancellationToken` abort hooks across sockets, inference servers, and TTS.
2. **Clarifier & Tier-0 Fast-Paths:** Before waking any VLM, the worker checks deterministic `run_window_command()` (`app/windows_direct.py` + `app/quick_commands.py`) for instant browser/window/media control, handles explicit memory commands (`Remember ...` / `Forget ...`), and checks `assess_command()` (`app/clarifier.py`) to disambiguate genuinely underspecified requests.
3. **Composition Continuity Gate:** `CompositionSession` (`app/composition.py`) intercepts multi-turn drafting, dictation continuations, rewrites, undo, read-back, and send requests (always gating `send` behind an interactive confirmation banner) while cleanly escaping on explicit desktop commands or app switches.
4. **Escalation Router & Mode Backend:** If not handled by Tier-0 or composition, `classify_escalation()` (`app/escalation.py`) decides whether to stay on the active primary backend or route to the lazy 0-VRAM cloud runner (`_ensure_escalated_runner()`). Local modes (`DeskForge 4B`, `Local 9B`) can also trigger a one-shot reactive `stuck_fallback` if they finish with `stuck` or `error` (never on user `stopped`).
5. **Closed-Loop CUA Execution:** `CuaRunner` (`app/cua_loop.py`) runs `observe → decide → guard → act → verify` with O(1) visual context (current screenshot + rolling 8-step ring buffer), streamed sub-action dispatch, `LoopDetector`, zero-LLM DoneGate, and optional dual-frame VLM completion verification.
6. **Guardrails, Win32 Actuation & Always-On Telemetry:** Every action passes `is_risky_action()` (`cua_protocol.py`), `window_cloak.py` HUD/Debug protection, foreground-drift validation, and `cursor_tolerance_px=5` user-takeover detection before touching Win32 `SendInput` or native UIA patterns. Every turn is logged by an always-on `SessionLog` (`app/live_history.py`) and monotonic `Trace` (`app/turn_trace.py`).

---

## 2. Operating Modes & How Each Works

![Operating Modes, Zero-VRAM Escalation and Composition Continuity](diagrams/modes-and-escalation.svg)

### 2.1 Side-by-Side Capability Matrix

| Capability | Mistral Realtime CUA | Local 9B CUA | DeskForge 4B Grounder | Rules Legacy |
| :--- | :--- | :--- | :--- | :--- |
| **CLI Flag / Constant** | `--mistral-realtime` (`MODE_MISTRAL`) | `--local-cua` (`MODE_LOCAL_CUA`) | `--deskforge` (`MODE_DESKFORGE`) | Default (`MODE_LEGACY`) |
| **Primary Model** | `mistral-5-flash` (env `MISTRAL_CUA_MODEL`) | `Qwen3.5-9B-UD-IQ3_XXS.gguf` (+ optional LoRA) | `DeskForge-Qwen3.5-4B-Q4_K_M.gguf` | Deterministic rules (`native_plan.py`) + optional 4B/9B/Trained |
| **Backend Module** | [`backends/mistral_cua.py`](../backends/mistral_cua.py) | [`backends/local_9b_cua.py`](../backends/local_9b_cua.py) | [`backends/deskforge.py`](../backends/deskforge.py) | [`app/native_plan.py`](../app/native_plan.py), [`app/windows_apps.py`](../app/windows_apps.py) |
| **Est. GPU VRAM Reserve** | **0 MiB** | **~5,300 MiB** | **~4,200 MiB** | **0 – 4,400 MiB** (by policy choice) |
| **Wire / Output Protocol** | RIL v1 (`«...»`, ≤3 chained ops, SSE) | RIL v1 (`«...»`, dynamic `RIL_GBNF`, 0% syntax err) | Single-step `pyautogui.*` / `computer.*` (AST data decode) | Structured `Goal` plan list |
| **Vision Profile** | `MISTRAL_VISION_PROFILE` (1288×728, factor 28) | `LOCAL_9B_VISION_PROFILE` (1024×576, factor 32) | `DESKFORGE_VISION_PROFILE` (1536×864 GPU / 1024×576 CPU-ViT) | Optional `GUI-Owl` visual veto |
| **UIA Anchors** | Yes (up to **48** nodes) | Yes (up to **24** nodes) | **Skipped** (`include_ui=False`, 0 ms scan) | Targeted UIA (`windows_direct.py` / `live_forms.py`) |
| **Adaptive JPEG Quality** | **On** (Q76 4:2:0 rich UIA / Q88 4:4:4 thin or retry) | Static Q88 4:4:4 | Static Q88 4:4:4 | N/A |
| **Completion Verification** | Tier-0B Zero-LLM DoneGate + model `«done»` | Model `«done»` + Tier-0B title/refresh checks | Tier-0B DoneGate + **Tier-1 dual-frame `verify_done()`** | Deterministic app/form checks + optional `GUI-Owl` |
| **Default Voice STT / TTS** | Voxtral Realtime 3 WS / Optional Voxtral TTS | Whisper Small Desktop (auto CPU) / None | Whisper Small Desktop (VRAM-planned) / None | Voxtral (if key) else Whisper Desktop |
| **Personal Memory Hints** | Redacted (`allow_personal_memory=False`) | Allowed (`allow_personal_memory=True`) | Allowed (`allow_personal_memory=True`) | Allowed via `live_forms` / `MemoryRetriever` |
| **Cloud Escalation** | Enriches `self_intro` / `paint_art` / `complex_cua` | Proactive + 1-shot `stuck_fallback` | Proactive + 1-shot `stuck_fallback` | Uses `self.cloud` for `planner.py` / `native_plan.py` |

### 2.2 Exact Execution Loop per Mode

#### 1. Mistral Realtime Cloud CUA (`backends/mistral_cua.py`)
1. **Warm & Pre-connect:** `warm()` skips redundant probe calls on Mistral 5 (selecting `reasoning_effort="low"`) and pre-connects the TLS socket (`prewarm_connection()`).
2. **Observe:** `DesktopPerception` captures the active monitor at 1288×728 (factor 28) and overlaps or reuses a 48-node `BoundedUiaScanner` pass; adaptive quality drops to JPEG Q76 4:2:0 when ≥6 UI nodes are present.
3. **Streamed Decide:** Sends a byte-identical `RIL_SYSTEM_PROMPT` with `prompt_cache_key=session_id`, `max_tokens=1536` (retry `2048` with `force_low_effort=True` on truncation or empty output), and `stop=["»"]`. `StreamingRilParser` emits each sub-action as `>` or `»` arrives.
4. **Act & Verify:** `CuaRunner` dispatches streamed sub-actions immediately (`early_stream=True`), runs multi-signal settle verification (`verify_settle_delta()`), applies Tier-0B DoneGate, and optionally speaks completion/ask text via `MistralRealtimeTTS` (`voxtral-mini-tts`) while setting `mic_gate` for half-duplex audio safety.

#### 2. Local 9B Qwen3.5 CUA (`backends/local_9b_cua.py`)
1. **Managed Server Spawn:** Launches a private loopback `llama-server.exe` via `app/local_llama.py` attached to a Win32 `InferenceJob` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), with `--reasoning off`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `--cache-ram 256`, optional `--lora`, and automatic `--no-mmproj-offload` if free VRAM is below `required_vram_for_gpu_mmproj_mib()`.
2. **Dynamic Grammar Construction:** Before every turn, `build_ril_gbnf([node.id for node in obs.nodes])` compiles a step-specific GBNF grammar that permits **only** currently visible `@id` anchors (or coordinates when no nodes exist), enforcing a 0% syntax error rate.
3. **Local Inference & Recovery:** Streams with `cache_prompt=True`, `max_tokens=48`, `temperature=0`, `seed=42`. On transient Windows socket resets (`WinError 10053/10054/10057/10058`), drops the dead keep-alive socket and retries once cleanly.
4. **Act & Settle:** Validates anchor membership, executes via `DesktopActuator`, and hands off to `stuck_fallback` if cloud escalation is enabled and the local loop gets stuck or errors.

#### 3. DeskForge 4B Grounder (`backends/deskforge.py`)
1. **Zero-UIA Vision Capture:** Runs with `include_ui=False` (eliminating UIA latency) using `DESKFORGE_VISION_PROFILE` (1536×864, 1,296 visual tokens on GPU; automatically downshifts to `DESKFORGE_CPU_VIT_PROFILE` 1024×576 if `no_mmproj_offload=True`).
2. **AST Data Decoding (Never `eval`):** Prompts `DeskForge-Qwen3.5-4B` (`assets/deskforge-system.txt`, `enable_thinking=False`, `max_tokens=512` with `1024` retry on truncation) to emit one `pyautogui.*` or `computer.*` call, plus receipt-annotated history (`# no effect`, `# blocked`, `# failed`). `decode()` parses the call via `ast.parse(..., mode="eval")` and `ast.literal_eval()` into a typed `AgentAction` with high-precision float fractions (`fx`, `fy`) — never executing model-generated Python.
3. **Dual-Frame VLM Completion Verifier (`verify_done()`):** Because grounding-tuned 4B models can under-emit `computer.terminate("success")`, `CuaRunner` invokes `DeskForgePolicy.verify_done(obs_before, obs_after, ...)` after meaningful visual changes (gated by `_should_verify_done()`, which waits for ≥4 `drag` strokes in drawing tasks and skips pre-typing search clicks). It sends downscaled before/after frames (768×448 GPU / 512×288 CPU-ViT) constrained by `_YES_NO_GBNF` (`root ::= "YES" | "NO"`). If `"NO"`, `after_obs` is reused directly as Step N+1's `prefetched_obs`.

#### 4. Rules Legacy Mode (`app/native_plan.py`, `app/windows_apps.py`, `app/live_forms.py`)
- Plans structured multi-app goals (Calculator, Notepad, vector MS Paint, verified form fills) into a human-reviewable step list and Paint canvas preview (`Panel.render()`).
- Typed requests require explicit Run approval; voice requests auto-approve unless confirmation is needed.
- Supports `Session` conversational drafts (`app/conversation.py`) and optional `GUI-Owl v3` visual verification (`windows_vision.py`).

### 2.3 Cloud Re-Routing Toggle & Zero-VRAM-Reload Escalation

Controlled by the Options drawer checkbox (`self.cloud`, thread-safely mirrored to `self._cloud_enabled_cached`) and CLI flags (`--cloud-escalate` / `--no-cloud-escalate`), [`app/escalation.py`](../app/escalation.py) is strictly gated by `cloud_enabled and has_api_key`:

- **Proactive Escalation (`classify_escalation`):**
  - `self_intro`: Matches self-introduction queries (`"introduce yourself"`, `"who are you"`, `"what can you do"`), injects an identity-grounded Notepad prompt (`max_steps=15`, `reasoning_effort="low"`), and enables `speak_summary=True` for TTS.
  - `paint_art`: Matches creative drawing/painting/sketching intents while explicitly excluding app-launch/management phrases (`"Open Paint"`, `"Close MS Paint"`, `"Switch to Paint"`) via `_PAINT_APP_PHRASE_RE` → runs with Paint canvas instructions, `max_steps=20`, and `reasoning_effort="high"`.
  - `complex_cua`: Multi-clause (`then`, `;`) or open-ended research/summarize/plan/draft requests → `max_steps=20`, `reasoning_effort="low"`.
- **Reactive Stuck Fallback (`build_stuck_fallback_decision`):**
  - When `mode in (MODE_DESKFORGE, MODE_LOCAL_CUA)` finishes with `status in ("stuck", "error")` — **never** `"stopped"` or preempted — hands off once to cloud CUA with the last 3 local step summaries (`reasoning_effort="high"`, `max_steps=15`).
- **Zero-VRAM-Reload Handoff (`Panel._ensure_escalated_runner`):**
  - The local `llama-server.exe` stays resident in GPU VRAM. A secondary `_escalated_backend` (`MistralRealtimePolicy`, 0 MiB VRAM) + `_escalated_perception` (`MISTRAL_VISION_PROFILE`) + `_escalated_tts` is lazily constructed and run with `include_ui=True`, `enable_done_gate=True`, `adaptive_quality=True`, and `allow_personal_memory=False`. Returning to a simple local command resumes immediately with zero model reload latency.

### 2.4 Dictation, Composition Continuity & Single-Request API Drafting

[`app/composition.py`](../app/composition.py) adds stateful multi-turn writing across all CUA modes without entering expensive multi-step vision loops for every edit:

- **Start Detection (`detect_composition_start`):** Recognizes email/message/reply/note/document drafting, explicit `"start dictating"`, and long/multi-clause verbatim typing (≥8 words). Starts a `CompositionSession` (`ttl_s=180.0`, undo stack up to 20 versions, automatic `is_chat_app` detection for WhatsApp, Slack, Discord, Teams, Telegram, Signal, Messenger) and toggles active voice engines into dictation mode (`set_dictation_mode(True)`).
- **Single-Request High-Intelligence Drafting (`generate_composed_text`):** For turns with `needs_high_intelligence=True` (initial drafts or follow-up edits like `"make it more formal"`, `"shorten it"`, `"fix grammar"`, `"add a closing paragraph"`), sends **one stateless HTTPS POST** to `api.mistral.ai/v1/chat/completions` using `MISTRAL_DRAFT_MODEL` → `MISTRAL_ESCALATE_MODEL` → `mistral-large-latest`, with automatic one-shot fallback to `mistral-5-flash` on HTTP `400/404/429/5xx`. Supports `CancellationToken` socket abort and strips accidental markdown fences or assistant preambles (`strip_model_preamble()`).
- **Follow-Up Routing (`classify_followup`):** Classifies subsequent turns into `escape` (explicit desktop command or unrelated app switch so the user is never trapped), `finish`, `cancel`, `read_back`, `undo_edit`, `append_verbatim` (including `"new paragraph"` / `"new line"`), `rewrite_or_edit`, or `send`.
- **Mandatory Send Gate & Safe Delivery:** `send` always produces a `Clarification(reason="confirm_send_draft")` banner and **never** auto-sends. Text is delivered directly through `Win32InputDriver` (`Ctrl+A` replace on rewrite/undo; `Shift+Enter` for newlines in chat apps) when an editor is focused, or handed to the CUA loop with explicit instructions not to send.

---

## 3. Tools, Protocols & Perception/Actuation Stack

### 3.1 RIL v1 Protocol & DeskForge PyAutoGUI Bridge

- **RIL v1 Grammar ([`cua_protocol.py`](../cua_protocol.py)):** OS-free contract shared by Mistral Cloud, Local 9B, runtime, and training. Supports 16 ops (`click`, `double`, `right`, `middle`, `triple`, `move`, `drag`, `scroll`, `hscroll`, `type`, `key`, `open`, `url`, `wait`, `ask`, `done`), normalized `[0..1000]` coordinates or `@id` UIA anchors, and chains of up to **3 sub-actions** separated by `>` inside `«...»` (or ASCII `<<...>>`).
  - `StreamingRilParser` parses token-by-token while respecting quoted strings and escapes.
  - `_recover_type_ril()` provides tolerant recovery for `type!"..."` blocks containing unescaped inner quotes, raw newlines, or truncated closing `»`, without weakening strict validation on non-`type` ops or empty `type!""`.
  - `RIL_GBNF` and `build_ril_gbnf(node_ids)` constrain local llama.cpp sampling to valid syntax and currently visible `@id`s.
- **DeskForge Bridge ([`backends/deskforge.py`](../backends/deskforge.py)):** Safe AST parser mapping `pyautogui.click/doubleClick/rightClick/middleClick/tripleClick/moveTo/dragTo/write/scroll/hscroll/press/hotkey` and `computer.wait/terminate/tripleClick` directly into `AgentAction` dataclasses.

### 3.2 Tier-0 Windows Direct & Quick Command Fast-Paths

- **[`app/quick_commands.py`](../app/quick_commands.py):** Exact single-utterance command grammar covering browser navigation (`back`, `forward`, `next/previous/first/last tab`, `tab 1..8`, `new tab`, `incognito / private window`, `close tab`, `refresh`, `address bar`, `find on page`, `downloads`, `history`), app editing (`select all`, `undo`, `redo`, `copy`, `paste`, `cut`, `save`, `snap left/right`, `maximize/restore`), and media playback (`pause/resume/mute/unmute/next/previous/fullscreen`). Also exports `pending_media_verb()` so partial `"pause ..."` / `"stop ..."` media commands are not falsely aborted as barge-in.
- **[`app/windows_direct.py`](../app/windows_direct.py):** Executes Tier-0 `run_window_command()` (and Legacy `run_direct()` / `run_routed()`) directly via Win32/UIA without invoking an LLM, including deterministic browser-aware incognito/private window opening (`Ctrl+Shift+N` on Chromium browsers, `Ctrl+Shift+P` on Firefox, `Alt+Shift+N` for Brave Tor, with optional site navigation) and HUD-safe section-targeted scroll bursts. Transient UIA COM faults (`-2147220991`, checked via `_is_uia_com_error()`) cleanly return `None` in `run_window_command()` so the command falls through gracefully to the visual CUA loop.
- **[`app/scroll_context.py`](../app/scroll_context.py) & [`app/scroll_profiles.py`](../app/scroll_profiles.py):** Stateful context-aware and continuous scrolling engine (`ScrollSession`, 60 s TTL) that maps natural phrases to exact window panes (chat list vs active chat messages, YouTube comments vs right recommendations, X/Twitter feed vs trending, IDE explorer vs editor vs terminal, cursor-local `"scroll here"`), avoids the floating HUD, infers direction/section for repeated follow-ups (`"down down down"`, `"down down down keep going"`, `"keep scrolling"`, `"more"`, `"faster"`, `"slower"`, `"other way"`) without asking clarifying questions, and halts continuous scrolling immediately on any stop-related word (`"stop"`, `"hold on"`, `"wait"`, `"right there"`, `"enough"`, `"that's good"`, `"freeze"`, `"halt"`, etc.) while keeping the microphone active.
- **[`app/api_cost.py`](../app/api_cost.py):** Thread-safe Mistral API session cost tracker accounting for every Mistral endpoint — Chat/Vision/Reasoning completions (with cached vs uncached input token rates and per-attempt retry/cancellation accounting across `mistral_cua.py`, `composition.py`, `native_plan.py`, `planner.py`), Voxtral Realtime & Batch STT (audio minutes), and Voxtral TTS (input characters) — pushed live to the HUD cost badge (`API $0.0000`), Options drawer breakdown, and Debug Activity window.

### 3.3 Screen & UIA Perception Stack

- **DPI & Screen Capture ([`app/desktop_perception.py`](../app/desktop_perception.py)):** Calls `enable_dpi_awareness()` (Per-Monitor v2 DPI) at startup so Win32, UIA, screen capture, and `SendInput` share one physical pixel coordinate space. `ScreenCapturer` uses thread-local `mss` (fallback `PIL.ImageGrab`), `smart_resize()` aspect-preserving patch alignment with zero letterboxing, Lanczos resampling, 128×72 luma delta + 16×9 tile grid + 64-bit dHash, optional Set-of-Marks (`annotate_som`), and missed-click red crosshair overlays (`annotate_retry_marker`).
- **Bounded UIA Scanner (`BoundedUiaScanner`):** Runs on a dedicated persistent COM STA thread (`cua-uia-sta`) with a **250 ms split BFS budget** (~32% shallow chrome pass, ~68% focused/document subtree, max 450 visited elements) returning ranked top-K (24 local / 48 Mistral) visible enabled `UiNode`s with monotonic turn-stable `@id`s, control states (`focused`, `selected`, `checked`, `expanded`, `password`), and password value redaction. Also caches live COM elements (`_sta_elements`) for 0 ms native UIA pattern invocation (`Invoke`, `Toggle`, `Select`, `ExpandCollapse`, `ScrollItem`).
- **Focus & Cloaking ([`app/windows_focus.py`](../app/windows_focus.py), [`app/window_cloak.py`](../app/window_cloak.py)):** Handles empty-title Windows shell classes (`WorkerW`, `Progman`, `Shell_TrayWnd`), app aliases (`"windows paint"`, `"ms paint"`, `"whatsapp"`, `"brave browser"`), Foreground Lock bypass (`SW_RESTORE` + `AttachThreadInput` + `AllowSetForegroundWindow` + benign `Alt`-tap), and `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` so the floating HUD, `AgentCursor`, and Debug window stay visible to the user while remaining completely invisible to screenshots.

### 3.4 Voice STT & TTS Stack

- **Local & Cloud STT ([`app/local_voice.py`](../app/local_voice.py), [`app/voice_models.py`](../app/voice_models.py), [`app/mistral_realtime.py`](../app/mistral_realtime.py)):**
  - Supports **Whisper Small** (GPU / Desktop Vocabulary / CPU 0-VRAM), **Moonshine Streaming** (Tiny/Small/Medium CPU), **Parakeet TDT 0.6B** (ONNX CPU, 0 VRAM), **Cohere Transcribe 2.0 Nano / Qwen3-ASR** (local Transformers), **Mistral Voxtral Realtime 3** (`wss://api.mistral.ai/v1/audio/transcriptions/realtime`), and **Voxtral Mini** batch.
  - `available_voice_models()` filters the UI dropdown to backends whose weights/dependencies are actually installed.
  - `LocalWorker` isolates heavy local STT runtimes in a `spawn` subprocess to bound CUDA allocator lifetimes on Windows, with non-blocking deduplicated UIA hotword context pushes (`update_context()`).
  - Silero VAD (`Detector`) operates on 32 ms frames with dynamic endpointing (`16–24` frames normal; `48` frames / 1.54 s silence and `1875` frames / 60 s ceiling in dictation mode), audio DC/RMS normalization (`preprocess_audio`), and Whisper hotword-echo hallucination rejection (`_is_hotword_echo`).
  - Transient Voxtral WebSocket errors (`TransientVoxtralError`) trigger automatic fallback to local Whisper Desktop (`("voice_fallback", msg)`).
- **Half-Duplex TTS (`MistralRealtimeTTS` in `backends/mistral_cua.py`):** Speaks short clarifications/summaries over `voxtral-mini-tts` WebSocket (with REST fallback) while asserting `mic_gate` + 120 ms tail guard so the agent never transcribes its own voice.

### 3.5 Guarded Win32 Actuator (`app/desktop_actuator.py`, `app/windows_mouse.py`)

- **`DesktopActuator` & `Win32InputDriver`:** Executes grounded `@id` (preferring native UIA pattern invoke where safe, falling back to physical click) and normalized coordinates via Win32 `SendInput`.
- **Fast Safe Typing:** Strings >24 characters use Win32 clipboard paste (`_try_clipboard_paste`, supporting `allow_multiline=True` with `\r\n` normalization for editors, preserving text-only clipboard contents and safely skipping save/restore on non-text clipboards). In chat apps (`chat_safe_newlines=True`), newlines are emitted as `Shift+Return` (`Mouse.type_text`) so Enter never prematurely sends an unfinished message.
- **Smooth Scrolling & Verification:** Uses app-aware eased wheel profiles (`app/scroll_profiles.py`), scales typing timeout budgets dynamically (`max(10.0, min(90.0, 10.0 + len(text) * 0.05))`), and verifies every action via `verify_settle_delta()` combining global pixel delta (≥1.2%), 160×160 ROI delta excluding a 28×28 cursor mask (≥4.5%), 64-bit dHash Hamming distance, HWND/title/iconic changes, and `GetGUIThreadInfo` focus/caret changes.

---

## 4. Safety & Reliability Guardrails

AakashDive enforces **four concentric defense layers** so the user always retains instant physical and logical control:

| Layer | Mechanism | Exact Behavior & Enforcement Point |
| :--- | :--- | :--- |
| **1. User-Command Priority Fail-Safe** | OS Hotkeys, Live HUD Input, Tight Barge-In, `PreemptionController` | `EmergencyKey` (`app/windows_guard.py`) reserves global **`Ctrl+E`** (hard kill) and **`F8`** (toggle mic). HUD textbox remains live (`keep_input=True`) while running. Speaking `"stop"`, `"cancel"`, `"abort"`, `"never mind"`, `"hold on"` (`is_tight_barge_in` / `detect_barge_in`) or typing a new command immediately cancels `CancellationToken`, shuts down active HTTP/WS sockets, stops TTS, discards stale `epoch_event`s, and dispatches the newer command. |
| **2. Protocol & Risky-Action Gate** | `is_risky_action()`, `confirm_risky`, `confirm_send_draft` | [`cua_protocol.py`](../cua_protocol.py) blocks reserved/dangerous chords (`Ctrl+E`, `F8`, `Ctrl+Alt+F10`, `Ctrl+Alt+Del`, `Alt+F4`, `Win+R`, `Shift+Delete`), admin shells (`powershell`, `cmd`, `wt`, `regedit`, `wsl`, `bash`), non-HTTPS URLs, password fields, and controls matching `RISKY_KEYWORDS` (`send`, `submit`, `pay`, `buy`, `checkout`, `transfer`, `delete`, `format`, `uninstall`, `sign out`, `shutdown`, etc.). Blocked risky actions surface a non-blocking interactive `Clarification(reason="confirm_risky")` banner (one-shot approval on Yes). Draft sends **always** require `confirm_send_draft`. |
| **3. Execution & Loop Guardrails** | Takeover Yield, Foreground Drift, Cloak, `LoopDetector`, DoneGate | `Mouse` (`app/windows_mouse.py`) aborts immediately if the physical cursor moves >`5 px` (`cursor_tolerance_px=5`) away from expected position (user takeover). Keyboard driver rejects unexpected foreground window switches unless inside an explicit focus-transition chain (`click → type`). `window_cloak.py` raises `ProtectedUiError` before touching the HUD and minimizes (never closes) debug windows. `LoopDetector` (`app/cua_loop.py`) blocks duplicate `refresh`/`minimize`, identical `type` on unchanged screens, repeat clicks within 12–32 norm px, and A-B-A-B cycles — while switching to `drawing_mode=True` on Paint/draw tasks so canvas `drag` strokes can close shapes. |
| **4. Privacy, Process & Memory Hygiene** | Secret/Luhn Denylist, Recipe Gating, Hard Forget, Job Objects | `check_secret()` (`app/memory_store.py`) rejects API keys (`sk-`, `ghp_`, `AKIA`, `AIza`, `xox`), JWTs, private keys, SSNs, OTPs, passwords, and Luhn-valid credit cards at write time; FTS5 excludes raw personal values; cloud modes redact personal memories (`allow_personal_memory=False`). Recipe induction rejects garbled ASR and requires ≥2 runs for coordinate-only trajectories. `forget_all(hard_delete=True)` runs FTS5 `optimize` + `rebuild` + `VACUUM` + `wal_checkpoint(TRUNCATE)`. Local `llama-server.exe` runs inside a Win32 `InferenceJob` (`KILL_ON_JOB_CLOSE`) to prevent orphaned GPU processes. |

---

## 5. Key Optimizations Made

### Latency & Throughput
- **Persistent Keep-Alive HTTPS/SSE & TLS Pre-Warm:** Both `MistralRealtimePolicy` and `LocalLlamaClient` reuse persistent HTTP/1.1 sockets with clean chunked-response draining (`_drain_response()`), TLS pre-connect (`prewarm_connection()`), and automatic single-retry recovery on transient Windows socket aborts (`WinError 10053/10054/10057/10058`).
- **Streamed Speculative RIL Dispatch:** `early_stream=True` + `StreamingRilParser` dispatches each chained sub-action as soon as its `>` or `»` delimiter streams in, overlapping actuation with model generation and refreshing `obs.hwnd` across focus-changing sub-actions (45 ms micro-settle between `click/open` and `type/key`).
- **Zero-UIA Bypass in DeskForge & Parallel UIA/Capture:** DeskForge runs with `include_ui=False` (saving up to 250 ms/step). Mistral and Local 9B overlap `BoundedUiaScanner` with `ScreenCapturer` or consume a 250 ms speculative `prewarm_uia()` cache warmed during partial speech.
- **Zero-LLM DoneGate (Tier-0B):** Simple settled goals (single click, scroll, key press, app open, refresh, search+Enter, title-confirmed navigation) terminate in **0 ms** without burning a redundant `«done»` VLM round-trip.

### Token, Bandwidth & Reasoning Budget
- **Reasoning Token Budget Tuning:** Raised Mistral reasoning model `max_tokens` from `768 → 1536` (retry `2048` with `force_low_effort=True` and explicit repair note) so hidden thinking tokens no longer starve `«...»` output; raised DeskForge `max_tokens` from `128 → 512` (retry `1024`, graceful `ask` fallback without polluting `self.history`).
- **Adaptive JPEG Quality & Patch-Aligned `smart_resize`:** Every `VisionProfile` aligns dimensions to the exact ViT patch stride (`28` for Mistral, `32` for Qwen3.5) with zero letterboxing. On Mistral turns with ≥6 UIA nodes, adaptive encoding drops to JPEG Q76 4:2:0 (~3× smaller payload), automatically escalating back to crisp Q88 4:4:4 on retries or thin-UIA screens.
- **Zero-VRAM-Reload Escalation:** Escalating from DeskForge/Local-9B to cloud Mistral or single-request `mistral-large-latest` drafting leaves the local `llama-server.exe` loaded in VRAM, avoiding multi-second cold reloads between turns.

### Voice & Demo Reliability
- **Dynamic Dictation Endpointing & Flush-on-Limit:** Launch scripts pass `--endpoint-frames 24` (768 ms normal silence vs legacy 512 ms) and `CompositionSession` switches voice capture to `DICTATION_ENDPOINT_FRAMES=48` (1.54 s pause tolerance) and `DICTATION_MAX_FRAMES=1875` (60 s ceiling; `DICTATION_RECORD_SECONDS=60` in Voxtral) with `flush_on_limit=True` instead of silently dropping audio at 20 s.
- **Mic Overflow Recovery & Voxtral Auto-Fallback:** `listen()` passes `raise_on_overflow=False` and reopens the microphone cleanly on transient buffer overruns; Voxtral WS timeouts automatically fall back to local Whisper Desktop.
- **Always-On Session Logging & Monotonic Turn IDs:** `Panel.__init__` always instantiates `SessionLog()` (`runs/live-logs/live-YYYYMMDD-HHMMSS-*.log`) and a shared monotonic `Trace` counter (feeding `turn_id_override=f"turn-{n}"` to `CuaRunner`), completely decoupled from whether the optional `Activity` debug window (`app/activity_window.py`) is open.

---

## 6. Deep-Dive: Core Functional Concepts

![Deep-Dive: Caching, VRAM Budgeting, Preemption and Persistent Memory](diagrams/cache-and-memory-pipeline.svg)

### 6.1 Cache Handling (Multi-Tier Architecture)

AakashDive coordinates **four distinct cache layers** to minimize TTFT, visual encoding overhead, and model-switch latency:

1. **LLM KV-Cache & Prefix Stability:**
   - **O(1) Visual Context Window:** `CuaRunner` never appends prior screenshots into multi-turn chat history. Every step sends **only** the immutable `RIL_SYSTEM_PROMPT` + the single current `ScreenFrame` + a bounded ring buffer of the last 8 compact `StepSummary` lines (`DEFAULT_MAX_HISTORY = 8`).
   - **Mistral Cloud Prefix Cache:** `MistralRealtimePolicy` keeps `RIL_SYSTEM_PROMPT` byte-identical across every turn and sends `prompt_cache_key = self.session_id` so Mistral's 64-token prefix cache hits reliably.
   - **Local `llama-server.exe` KV Cache:** `Local9BPolicy` runs with `cache_prompt=True`, quantized `-ctk q8_0 -ctv q8_0` KV cache, Flash Attention (`-fa on`), and `--cache-ram 256` (pre-warmed once during `_warm_client()`). `DeskForgePolicy` allocates `--cache-ram 512`, gates `cache_prompt` behind `DESKFORGE_CACHE_PROMPT=1`, and explicitly passes `cache_prompt=False` on `verify_done()` so dual-frame verification calls never evict the main action-prompt prefix cache.
2. **Perceptual Change Gating & Frame Reuse:**
   - `ScreenCapturer.capture_raw_thumb()` produces a zero-encode `QuickProbe` (128×72 grayscale thumbnail, 16×9 tile grid, 64-bit dHash) during `verify_settle_delta()`. When the screen settles, it caches `_last_settled_pil` with its monitor rect and monotonic timestamp.
   - The subsequent `ScreenCapturer.capture()` reuses `_last_settled_pil` directly when `age <= 0.15 s` (`reuse_settled_max_s=0.15`) and the monitor rect matches, eliminating a redundant OS screen grab.
   - Similarly, when `DeskForgePolicy.verify_done()` captures `after_obs` and returns `NO`, `CuaRunner` stores `after_obs` in `prefetched_obs` and reuses it directly as Step N+1's observation.
3. **UIA Prewarm, Live COM Cache & Bypass:**
   - During live partial speech, `DesktopPerception.prewarm_uia()` speculatively scans the foreground HWND on a daemon thread and stores `(ts, hwnd, title, nodes)`. `capture()` consumes this cache if `age <= 0.25 s` and `(hwnd, title)` still match.
   - `BoundedUiaScanner` caches live COM element pointers (`_sta_elements`) keyed by stable `@id` + `RuntimeId` on the STA thread so `try_invoke_node()` executes native patterns with 0 ms tree re-traversal.
   - DeskForge bypasses UIA completely (`include_ui=False`).
4. **Warm Backend & Voice Pools:**
   - `Panel` caches `_cua_backend`, `_cua_perception`, `_escalated_backend` (0 VRAM), `_escalated_perception`, and `_warm_voice` across turns, guarded by `_cua_generation` so mode switches cleanly invalidate in-flight background warms without leaking processes.

### 6.2 VRAM Budgeting & 6 GB GPU/CPU Co-Residency

[`app/vram_budget.py`](../app/vram_budget.py) provides deterministic, OOM-free placement of STT engines alongside local VLMs on 6 GB laptops:

- **Probing:** `query_vram_mib()` queries `nvidia-smi --query-gpu=memory.total,memory.used,memory.free` (`CREATE_NO_WINDOW`, 3 s timeout) and caches the `(total, used, free)` tuple for **0.5 s** (`CACHE_TTL_SECONDS`).
- **Peak Reserve Table (`VLM_RESERVE_MIB`):**
  - `Rules only` / `Mistral Realtime CUA`: `0 MiB`
  - `4B`: `3400 MiB` | `Trained` / `GUI-Owl`: `4000 MiB`
  - `DeskForge-Qwen3.5-4B`: `4200 MiB` (headroom `DESKFORGE_SAFETY_HEADROOM_MIB = 600 MiB`)
  - `9B`: `4400 MiB` | `Local 9B CUA`: `5300 MiB` (headroom `SAFETY_HEADROOM_MIB = 768 MiB`)
  - Whisper Small GPU footprint: `WHISPER_SMALL_GPU_MIB = 500 MiB`
- **Placement Formula (`plan_stt_device`):**
  - When `vlm_loaded=False` (cold start): Whisper runs on `"cuda"` iff `free_mib >= VLM_RESERVE_MIB[mode] + 500 + headroom`. Otherwise it deterministically falls back to `"cpu"` (`0 MiB VRAM`, `default_cpu_threads()` = `clamp(cpu_count // 2, 4, 8)`).
  - When `vlm_loaded=True`: `VLM_RESERVE_MIB` is **not double-counted** because the loaded VLM is already reflected in `free_mib`; CUDA is allowed iff `free_mib >= 500 + headroom`.
  - Explicit `requested="cuda"` is still guarded by `EXPLICIT_CUDA_MIN_FREE_MIB = 700 MiB`.
  - Mode switches in `Panel._on_mode_selected()` proactively call `_release_warm_voice()` to free GPU Whisper VRAM before warming a tighter local VLM.
- **Vision Projector Auto-Offload (`backends/local_9b_cua.py` & `backends/deskforge.py`):**
  - `required_vram_for_gpu_mmproj_mib()` computes `max(3600, round(model_mib + mmproj_mib + 900))` (falling back to `MIN_VRAM_FOR_GPU_MMPROJ_MIB = 5100` for small/stub files).
  - If `free_vram_mib() < required`, `llama-server.exe` launches with `--no-mmproj-offload` (CPU-ViT fallback) and DeskForge downshifts its batch/image budget (`1024/512`, `image_max_tokens=640`, `DESKFORGE_CPU_VIT_PROFILE` 1024×576) to stay safely inside 6 GB VRAM.

### 6.3 Preemption, Concurrency & Thread/COM Boundaries

AakashDive separates UI rendering, OS hotkeys, audio capture, CUA execution, and UIA COM automation across strict thread boundaries:

- **Epoch-Scoped `PreemptionController` & `CancellationToken` ([`app/preemption.py`](../app/preemption.py)):**
  - Every `prepare()` increments `PreemptionController._epoch` via `begin_execution()`, cancelling any prior uncancelled token (`"superseded"`) and issuing a fresh `CancellationToken(epoch)`.
  - `token.register_abort(fn)` attaches abort callbacks (`Panel._cancel_cua()`, composition HTTPS socket shutdown). If the token is already cancelled when a late callback registers, `register_abort()` invokes `fn()` immediately.
  - `token.cancel(reason)` is idempotent, thread-safe, sets `token.event`, and drains all hooks inside exception-safe wrappers — immediately closing in-flight `http.client` sockets via `sock.shutdown(socket.SHUT_RDWR)` + `sock.close()`, halting `MistralRealtimeTTS`, and interrupting `CuaRunner`.
  - `preempt(PriorityCommand)` cancels the active token and overwrites `_pending` (**latest-command-wins**); `cancel_only("user_stop")` cancels and drops any pending command.
- **Epoch-Tagged UI Reconciliation:**
  - Worker threads post completion events wrapped as `("epoch_event", (epoch, inner_kind, inner_data))` onto `Panel.events`.
  - `Panel.poll()` (running on the Tk main thread at 25 ms / 40 ms / 100 ms cadence) checks `self._preempt.is_current(ev_epoch)`. Any stale completion from a preempted/cancelled epoch is **silently discarded** so old results never overwrite UI state or fire follow-up actions, and `self._preempt.pop_next()` immediately dispatches the waiting `PriorityCommand` regardless of `hands_free` mode.
- **Tk & COM STA Thread Safety:**
  - Tk variables are never read directly from background threads; `self.cloud` and `self.memory_enabled` sync to plain booleans (`_cloud_enabled_cached`, `_memory_enabled_cached`) via `.trace_add("write", ...)`.
  - Windows UI Automation requires Single-Threaded Apartment (STA) initialization. `BoundedUiaScanner` owns a dedicated `cua-uia-sta` thread wrapped in `u.UIAutomationInitializerInThread()`, communicating via request/reply `queue.Queue`s; `cua_worker` also enters `UIAutomationInitializerInThread()` for Tier-0 direct calls.

### 6.4 Episodic/Semantic Memory & Composition State Machine

#### Zero-GPU SQLite WAL + FTS5 Memory (`app/memory_store.py`, `app/memory_retriever.py`, `app/memory_consolidator.py`)
- **Database Schema (`runs/memory/aakashdive_memory.db`, `PRAGMA journal_mode=WAL`, `foreign_keys=ON`):**
  - `memory_items`: Stores 5 typed kinds (`profile_field`, `preference`, `app_quirk`, `workflow_recipe`, `correction`) with sensitivity (`public`, `personal`, `restricted`), confirmation policy (`auto_hint`, `confirm_before_fill`, `never_autofill`), source authority (`explicit_user=4`, `correction=3`, `verified_form=2`, `verified_cua=1`, `imported=1`), usage/success/reject counters, and bi-temporal soft superseding (`status`, `superseded_by`). A partial unique index (`WHERE status = 'active'`) guarantees at most one active value per `(kind, scope, slot_key)`. Lower-authority writes cannot overwrite higher-authority facts (`conflict_ignored`); 3 rejections auto-retract an item.
  - `memory_fts`: FTS5 virtual table (`porter unicode61 remove_diacritics 2`) indexing `slot_key`, `summary`, `tags`, and `scope` — **never** raw values of `personal`/`restricted` rows.
  - `memory_links`: Weighted associative graph (`alias`, `co_used`, `supersedes`, `prereq`) with cascade delete.
  - `memory_events`: Bounded 500-row rolling audit trail.
- **3-Stage Hybrid CPU Retriever (<3 ms p95 on 500 items, 0 GPU):**
  1. *Structured Scope/Slot Lookup* (`app:<exe>`, `site:<host>`, `section:<name>`, `global`, canonical `live_forms` fields) + 1-hop `memory_links` boost (`0.70`).
  2. *FTS5 BM25 Lexical Search* over sanitized prefix tokens.
  3. *Versioned In-Memory Inverted Char-3gram Jaccard* for ASR typo tolerance (e.g. `"brew"` → `"brave"`), plus optional CPU `Embedder` fused via RRF (`k=60`).
  - Final composite score: `(0.45·lex + 0.25·scope + 0.15·confidence + 0.15·recency_freq) × reject_penalty`, with kind-specific half-lives (30–180 days), packed into a `≤160 token` `Mem:` prompt block.
- **Consolidator Quality Gates & Hard Purge:**
  - Single daemon thread (`memory-consolidator`, queue size 256) processes explicit commands, corrections, verified form fills (linking co-used fields), and CUA outcomes without blocking the hot path.
  - Parameterizes RIL literals into `{query}`, `{target}`, `{url}` (AWM-style `workflow_recipe`) and learns recovery `app_quirk`s within a 120 s window after `stuck`/`blocked`.
  - `_is_coherent_recipe_goal()` blocks garbled ASR/corrections (`"nuno i meant"`, `"don't save"`, dangling clauses); coordinate-only trajectories lacking `@id`/`type`/`key`/`open`/`url` (`_has_structured_action()`) require **≥2 distinct successful runs** before persistence.
  - `forget_all(hard_delete=True)` clears pending consolidator state, deletes all rows, executes `INSERT INTO memory_fts(memory_fts) VALUES('optimize')` and `'rebuild'` inside the transaction, and then runs `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` outside the transaction so zero residual PII/FTS tokens remain on disk.

#### `CompositionSession` State Machine (`app/composition.py`)
```
                  detect_composition_start()
  [ INACTIVE ] ──────────────────────────────────► [ ACTIVE (TTL = 180s) ]
       ▲                                              │  │  │  │  │
       │  • TTL expired (>180s)                       │  │  │  │  ├─► append_verbatim   (direct type / Shift+Enter)
       │  • classify_followup() == "escape"           │  │  │  ├───► rewrite_or_edit   (1-shot API → Ctrl+A replace)
       │    (desktop cmd OR unrelated app switch)     │  │  ├──────► undo_edit         (pop history[≤20] → replace)
       │  • "finish" (keep text) / "cancel" (discard) │  ├─────────► read_back         (show/speak draft)
       │  • Confirmed "send" executed                 └────────────► send ──► [ CONFIRM_SEND_DRAFT BANNER ]
       └───────────────────────────────────────────────────────────────────────── (Cancel keeps draft; Yes sends)
```
Every transition into or out of `ACTIVE` calls `Panel._sync_dictation_mode()`, dynamically adjusting voice silence endpointing (`48` frames) and capture ceilings (`60 s`).

---

## 7. Configuration Reference (CLI Flags, Launchers & Environment Variables)

### Launchers & CLI Flags (`app/desktop_operator.py`)

| Launcher / Flag | Effect |
| :--- | :--- |
| [`Start AakashDive Mistral Realtime.cmd`](../Start%20AakashDive%20Mistral%20Realtime.cmd) | Launches `--mistral-realtime --endpoint-frames 24` |
| [`Start AakashDive DeskForge 4B.cmd`](../Start%20AakashDive%20DeskForge%204B.cmd) | Launches `--deskforge --endpoint-frames 24` |
| [`Start AakashDive Local 9B.cmd`](../Start%20AakashDive%20Local%209B.cmd) | Launches `--local-cua --endpoint-frames 24` |
| `--mistral-realtime` / `--deskforge` / `--local-cua` | Selects active CUA operating mode (omitting all three starts in `Rules Legacy`) |
| `--cloud-escalate` / `--no-cloud-escalate` | Overrides initial `self.cloud` escalation toggle |
| `--endpoint-frames <N>` | Overrides VAD quiet-frame endpointing (`Flags.endpoint_frames`, default `16` = 512 ms; launchers pass `24` = 768 ms) |
| `--debug` (or `AAKASHDIVE_DEBUG=1`) | Enables debug mode / defaults |
| `--trained` | Selects the trained 4B adapter policy in Legacy mode |
| `--no-bubble` | Disables the floating `AgentCursor` status bubble |

### Environment Variables

| Variable | Default | Used By | Purpose |
| :--- | :--- | :--- | :--- |
| `MISTRAL_API_KEY` / `MISTRAL_KEY` | *(none; read from env or `.env`)* | `app/mistral_voice.py`, cloud backends, `composition.py`, `escalation.py` | Authenticates Mistral CUA, Voxtral STT/TTS, Escalation, and Drafting |
| `MISTRAL_CUA_MODEL` | `mistral-5-flash` | `backends/mistral_cua.py`, `app/escalation.py` | Primary cloud CUA model |
| `MISTRAL_CUA_FALLBACK_MODEL` | *(none)* | `backends/mistral_cua.py` | Optional fallback model after transient HTTP `429/5xx` retries |
| `MISTRAL_CUA_BASE_URL` | `https://api.mistral.ai` | `backends/mistral_cua.py`, `app/composition.py` | Custom OpenAI-compatible endpoint (`https://`, or `http://` for localhost) |
| `MISTRAL_CUA_EARLY_STREAM` | `false` (`True` when wired by `Panel`) | `backends/mistral_cua.py` | Enables speculative sub-action dispatch on streamed `>` / `»` |
| `MISTRAL_ESCALATE_MODEL` | `MISTRAL_CUA_MODEL` → `mistral-5-flash` | `app/escalation.py`, `app/composition.py` | Target cloud model for proactive/reactive escalation |
| `MISTRAL_DRAFT_MODEL` | `MISTRAL_ESCALATE_MODEL` → `mistral-large-latest` | `app/composition.py` | High-intelligence model for single-request drafting (auto-falls back to `mistral-5-flash`) |
| `LOCAL_9B_MODEL` | `assets/cua-9b-UD-IQ3_XXS.gguf` or `Qwen3.5-9B-UD-IQ3_XXS.gguf` | `backends/local_9b_cua.py` | Local 9B GGUF weights override |
| `LOCAL_9B_MMPROJ` | `assets/cua-9b-mmproj-f16.gguf` or `Qwen3.5-9B-mmproj-f16.gguf` | `backends/local_9b_cua.py` | Local 9B vision projector override |
| `LOCAL_9B_LORA` | *(none)* | `backends/local_9b_cua.py` | Optional LoRA adapter path |
| `DESKFORGE_MAX_TOKENS` | `512` | `backends/deskforge.py` | Token ceiling for DeskForge 4B actions (retry bumps up to `1024`) |
| `DESKFORGE_CACHE_PROMPT` | `0` (`1` to enable) | `backends/deskforge.py` | Opt-in `cache_prompt=True` for DeskForge `llama-server` calls |
| `AAKASHDIVE_DEBUG` | `0` | `app/desktop_operator.py` | Enables debug mode when set to `1/true/yes/on` |
