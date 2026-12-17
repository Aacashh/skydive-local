# Windows draft test and implementation review

17 December 2026 · RTX 2060 with 6,144 MiB VRAM · Ryzen 9 4900H · Windows 11

## What worked

The unmodified local Qwen3.5 4B completed **eight drafts** across two repetitions of four fixed layouts. Each draft contains four prewritten commands. The first pair sets London and 12345. The next pair corrects them to Paris and 75001. The form moves the controls after the first edit. Billing must stay Rome and 00100. All 32 edits passed independent field readback. No form was submitted.

| Measurement | Result |
| --- | ---: |
| First screenshot choice correct | 28 / 32 |
| Wrong screenshot choices blocked before editing | 4 |
| Successful label-only retries | 4 / 4 |
| Verified edit latency, p50 / p95 | 775 / 1,067 ms |
| Initial model request, p50 / p95 | 532 / 775 ms |
| Initial prompt / generated tokens | 356–362 / 3 |
| Four-edit draft, median | 3.30 s |
| GPU memory in use, peak across all processes | 4,109 MiB |
| Python and Ollama summed working set, sampled peak | 1,296 MiB |
| Available host RAM, sampled minimum | 1,076 MiB |

[Run 1](results/draft.json) · [Run 2](results/draft-repeat.json) · [Final form screenshot](results/verified-form.png)

The edit clock starts when the text command is ready and ends after a fresh captured frame and widget readback. It includes retries. Startup and model loading precede the timed loop. The first image request in each process is included. The draft clock spans all four edits after initial fixture capture. Median uses the midpoint for even samples. P95 uses nearest rank. Telemetry samples roughly every 100 ms. Working sets may count shared memory twice. The microphone and STT were bypassed here. [Earlier synthetic speech results](../BENCHMARK.md) measure a separate read-only task.

## How to interpret the result

The model chooses A–D or ASK from a real capture of our Tk window. A fixed instruction allowlist supplies the approved field and value. A separate check blocks a target mismatch. A conflicting visual selection gets one new observation and a text-only question listing the visible field labels in current order. It receives no expected row ID. Programmatic access to the form labels makes this task partly solvable with rules alone. The test demonstrates a guarded perception, edit and verification loop. It does not establish general task planning, free-form value extraction, pointer control or transfer to another app.

The same two city corrections failed visually in each repetition. A [previous visual retry](results/failed-visual-retry.json) retained the distracting screenshot and stopped one draft after two incorrect selections. It completed only three of four layouts. The text-only retry recovered these errors. Earlier development runs also exposed an overflowing color marker and a watchdog that could expire during startup. The marker is bounded and the watchdog now starts checking active drafts after startup. Repeated layouts provide a regression test. They do not establish an unseen-form success rate.

## Stop and isolation

- [Hotkey queue test](results/hotkey.json) registered Ctrl+Alt+F10 on a dedicated Windows thread. Posting a message to that thread revoked permission in 15.259 ms. An older decision was rejected. Physical keyboard delivery remains a pilot check.
- [In-flight Stop test](results/interrupt.json) invoked the visible button while a real model request was pending. Revocation took 13.633 ms and the local connection reset. The form was unchanged. Both tests recorded zero writes and zero submissions. Each time describes one observation up to revocation, excluding worker teardown.
- Escape, window close and a 500 ms active-form heartbeat timeout also latch Stop. A stopped gate cannot restart. New observations invalidate old permissions. A write must match the current revision, exact row snapshot, unique field name, allowlisted value, ten-second deadline and four-write budget.
- This is application-level isolation on the Windows host. Only read-only Tk entries owned by this process can be updated programmatically, and Submit is disabled. There is no OS input injection or submit action. The hotkey and watchdog share the Python process. An independent safety process, guest OS or external network block has yet to be tested.

## Standards

Review of the starting implementation found no documented coding-standard violations. The review identified six engineering concerns.

| Concern | Disposition |
| --- | --- |
| Blocking inference and disabled benchmark close | Closing the benchmark signals cancellation and shuts down the private worker. The form has a separate hotkey listener. Live Ctrl+C can still wait on a blocking call. |
| Same window handle after a tab change | Validate PID, process creation time, visibility and exact title. Same-title tab changes remain possible. Live inspection stays read-only. |
| Model worker lifetime | A Windows Job Object ties the private Ollama process tree to the owner. Crash during startup has not been fault-injected. |
| Report failure leaving Tk open | The benchmark queues shutdown in a finally block even if report generation fails. |
| Marker reused across warmup and trials | Each render uses its own marker, with a uniqueness test for all 303 possible benchmark renders. |
| Repeated profile selection logic | Three existing benchmark profiles remain explicit. Consolidate their settings before adding more. |

## Spec

| Gap at review | Current evidence |
| --- | --- |
| Emergency stop while waiting for inference | Button cancellation and hotkey queue tests passed. |
| End-to-end draft mutation | The owned form passed the prewritten four-step correction scenario. |
| Stale and duplicate decisions | One-use revision, expiry, duplicate-label rejection, state comparison and stop tests. |
| Malformed actions and cut-off output | Strict allowed responses, duplicate-key rejection for the object benchmark and a required complete stop reason for constrained replies. |
| Failed-trial accounting | An interrupted benchmark records a pending trial as failed, keeps completed latencies separate and exits with an error. Early setup errors remain run-level failures. |

## Next gates

1. Test the physical hotkey and voice commands in this same fixture during the pilot. Include recognition errors, corrections and cancellation during speech. Keep live window inspection read-only.
2. Compare the model against exact label matching on unseen layouts. Add a second renderer, ambiguity and refusal tasks, and verify focus handling and independent emergency shutdown before enabling any desktop input.
3. Use the [training guide](../training/README.md) for the bounded SFT pilot only when ready to spend credits. Measure dev accuracy, wrong rows and ASK before and after. Retest on the laptop after quantization. The larger teacher, interactive RL, drawing and arbitrary desktop automation remain planned work.
