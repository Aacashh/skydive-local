# 03 · Windows runtime and decision loop

[Plan index](README.md) · [Action contract](04-actions-and-workflows.md) · [Safety rules](07-safety-and-stop.md)

## One foreground app, three independent rates

Design around three clocks. The pointer must stay interruptible in milliseconds. Speech and screen changes arrive over tens to hundreds of milliseconds. The model may need seconds for a complex edit. Never block the first two on the third.

```mermaid
flowchart LR
    A[Microphone or typed text] --> S[CPU recognizer and intent revisions]
    B[Selected app] --> V[Capture + UI Automation + crop OCR]
    S --> C[Session coordinator]
    V --> C
    C --> D[Rules or one local Qwen worker]
    D --> E[Complete proposals]
    E --> P[Preview overlay]
    E --> G[Policy and fresh target check]
    G --> H[Input broker]
    H --> B
    B --> R[Verify focused field or changed region]
    R --> C
    K[Independent Stop and takeover] --> H
    K --> C
```

### Process boundaries

Proposed stack for a Windows-first open-source client. Use C# and [.NET 10](https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core) x64 with WPF for the tray, click-through overlay and accessibility interop. Pin an SDK in `global.json` and check `dotnet --list-sdks`. This host exposed a runtime but no SDK at inspection. Keep Python in training and reproducible probes. Compare the stripped upstream Electron client before porting its features. Preserve upstream notices if using code.

| Component | Owns | Initial scheduling rule |
| --- | --- | --- |
| Session host | Consent, window binding, exact slots, goal history, preview, intent revisions | One coordinator serializes state transitions. No model callbacks on the UI thread. |
| Speech worker | [WASAPI](https://learn.microsoft.com/en-us/windows/win32/coreaudio/wasapi) input, mono 16 kHz float PCM, local streaming ASR, partial and final text | Supply 20 ms packets, two CPU threads, keep an in-memory rolling buffer. The recognizer can accumulate multiple packets per update. |
| Observer | Selected window frames, UIA cache, DPI transforms, crop OCR, snapshot sequence | Start at 15 Hz while changing, 2 Hz idle, refresh on UI events and before dispatch. Drop superseded frames. |
| Inference worker | One local model, grammar, token counters, cancellable jobs | One active request and one latest pending request. Final text and recovery outrank speculation. |
| Safety supervisor and broker | Stop hotkey, takeover, leases, permissions and the only path to actual input | Dedicated message loop and independent watchdog. No inference, OCR, network calls or unbounded provider waits on this loop. |
| Evaluator | Hidden task oracle, resets, score and timing | Fixture or VM only. Never feed oracle state to a model. |

Separate local processes with current-user-only [named pipes](https://learn.microsoft.com/en-us/windows/win32/ipc/named-pipe-security-and-access-rights), explicit ACLs, a per-launch capability, length limits and versioned messages. For the lab, use the local Ollama API or a loopback-only [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) with no tools. Prefer an embedded llama.cpp worker behind a pipe for distribution. Shut down network listeners in the release path. The model worker receives no input handles or credentials.

## Observe while acting

1. Use a window selector with explicit consent. Bind the approved HWND, process creation time, executable identity, active document where available and display transform. [Windows Graphics Capture](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) supplies frames. If the picker cannot reliably associate a captured item with the approved HWND, [create capture for the verified HWND](https://learn.microsoft.com/en-us/windows/win32/api/windows.graphics.capture.interop/nf-windows-graphics-capture-interop-igraphicscaptureiteminterop-createforwindow) after consent or stay in Guide. Reject display-wide input in v1.
2. Collect name, role, bounds, enabled, offscreen, supported patterns and password flag with [cached UIA requests](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-cachingforclients) on a [dedicated MTA thread](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-threading). Keep provider calls in a replaceable worker. Time out reads after 150 ms on the fast path. Do not dereference obsolete UIA objects across workers. Query editable values only for the permitted field after sensitivity checks.
3. Exclude the overlay and cursor where possible. Compare 32-pixel tiles of the current and previous frames, plus UIA structure, focus and bounds. Coalesce repaints. Mark changed regions and all intersecting targets dirty. Ignore a blinking caret only for scheduling, never as evidence that a write succeeded. Separate frame sequence from meaningful state changes.
4. Rank up to 12 candidates using visible role, label match, spatial relation and focus. Retain plausible duplicates. Pass terse rows with opaque IDs. Run [Tesseract](https://github.com/tesseract-ocr/tesseract) with local language data only on changed label crops if names are absent. Use a single 384–512 px crop with context margins for icons and canvas content. Escalate to a wider view on demand, then ask if the target remains ambiguous. A visual estimate by itself permits a preview.
5. Use a per-monitor DPI-aware process. Keep [physical coordinates](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-screenscaling) across UIA and input. Store original crop bounds, padding and resize. Map image point `(u,v)` back via `x = left + (u − padX) / scaleX` and the analogous y formula. Reject padding, out-of-bounds predictions and stale transforms. Test negative monitor origins. For [absolute virtual-desktop input](https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-mouseinput), normalize against virtual bounds, then verify the actual cursor at the intended point before clicking.

## Speech and interruption

Start English-only with the [streaming Zipformer transducer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/tree/672fbf1b30579d6585301139bb363f42a0ad4a24) through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/tree/master/dotnet-examples). Use the matching int8 encoder, decoder and joiner, chunk 16, left 128, plus `tokens.txt`. Warm it before arming. Offer press-to-talk first. On release, flush and finalize. For hands-free tests, compare 250/450/700 ms silence endpoints on real speech. On new speech onset **pause the current action stream immediately**. A lightweight voice activity detector can flag speech before partial text. Measure and log false pauses. Echo cancellation and noise tests come before hands-free autoplay. A new voice command can revise the goal. Only a physical gesture rearms a latched Stop.

Every transcript revision invalidates dispatch authorization. A partial clause may start a read or move the overlay. Allow a prepared proposal to survive only as a hint. Rebuild its bindings against final text and a fresh snapshot. Exact values from speech appear in an editable review strip. Confirm uncertain spelling through the strip, especially proper names, negations and numbers. Treat a typed slot or explicitly selected local value as the source of truth. Test Whisper on CPU as a separate final-pass comparison if dictated names dominate failures. Avoid running two recognizers continuously.

## Decide, verify, then continue

Keep a bounded state record per goal. Reserve about 300 tokens for rules and examples, 150 for goal and slot references, 450 for visible candidates, 180 for recent verified effects, 320 for an optional crop and 96 for the answer. That leaves 552 tokens of headroom in a 2,048 context for template and processor variation. Enforce the actual token count at admission. Prune history and irrelevant candidates before cropping critical controls. Preserve original constraints and outstanding tasks. Never truncate an image placeholder or output mid-action.

```text
on new speech, manual takeover, window loss or Stop:
    revoke input lease immediately, invalidate old generation, clear pending actions
on changed UI or partial transcript:
    update observations, prepare candidate bindings, show revocable preview
on confirmed command or verified effect:
    snapshot = newest coherent window + intent + target set
    proposal = deterministic match or constrained model choice
    if stale, ambiguous or missing a required fact -> refresh, ask or pause
    bind proposal to snapshot and session permissions
    for each bounded edit in proposal:
        require fresh broker authorization and fresh target identity
        dispatch one checked edit, then await its own postcondition
        on unexpected effect -> discard suffix and reobserve
        on uncertain delivery -> pause and reconcile before retrying
    if all required facts verified -> show summary and release lease
```

A unique literal label can skip Qwen for Guide. A relational instruction such as “use the cheaper option with free cancellation” needs evidence and a decision. Ask Qwen for a complete compact selection or a short plan. CPU code can compare prices, compute geometry and verify constraints. The model may request `inspect`, `zoom`, `ask` or `wait` between edits. For unstructured tasks, use one bounded extra planning call with no input privileges. Store the result as goals, evidence IDs and unresolved constraints.

**Tool use while thinking** becomes interleaved, complete decisions with observations between them. Never route a partial token stream or private reasoning into a mouse driver. While one verified segment is being drawn, precompute the next segment or inspect the destination. A model can be late without leaving a button held. Finish or release at the current bounded segment and wait.

See [04](04-actions-and-workflows.md) for the proposed experiment that learns which preparation is worth doing before speech ends.
