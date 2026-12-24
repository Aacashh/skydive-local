# Low-latency local inference and execution

[Plan](README.md) · [Compression experiments](03-efficiency.md) · [Refactor sequence](06-refactor.md)

**Optimize two times.** The user needs an early indication that the assistant heard the right command, then a verified effect. Keep both clocks visible. For remote turns aim to leave little local work on the critical path beyond speech recognition, provider response and unavoidable app readiness. The current measurements do not establish API-bound operation.

## What to borrow from Skydive

[OpenAI’s description of Skydive](https://openai.com/index/meet-skydive/) describes continuous desktop observation during actions, streamed audio and immediate user takeover. Its reported 17× and 26× improvements concern reacting to new visual information relative to its own previous stack. Its OSWorld 2.1 comparison measures whole tasks separately. Neither number gives this laptop a defensible millisecond target.

Test the same distinction locally. In a synthetic app, vary when a named control appears while a prior step is settling. Timestamp the actual visibility change in the fixture and measure change → observation → validated click → confirmed effect. Compare polling after the previous step with continuous UIA/DOM events and a bounded latest-frame buffer for visually unresolved regions. Keep only the latest read-only snapshot per scope and discard stale frames. Preserve ordered action receipts independently. Repeat with the target moving, with a decoy and with user takeover before the click. Report misses and wrong clicks as well as time. This captures reaction speed without streaming a private desktop to an API.

## What consumes time now?

| Current path | Evidence and implication |
|---|---|
| [Speech](../../local_voice.py) | `listen` passes `silence=16` to `capture` even though its default is 24. Sixteen 32 ms quiet frames add about **512 ms** before the clip enters the decode queue. Capture overlaps decoding of previous turns. Whisper Small or Voxtral receives a whole clip. The stored `end` timestamp is already after endpointing. |
| [Recognition](../../training/DESK.md) | Five synthetic commands took 140–490 ms for warm local decode and 580–1,130 ms via Voxtral including network. Adding the current nominal silence gives roughly 652–1,002 ms local or 1,092–1,642 ms remote before planning in a serial path. These are illustrative sums, excluding queuing and startup, not live percentiles. |
| [Panel](../../desktop_operator.py) | Separate bounded queues for audio and transcripts, 15 s expiry checks, Tk polling at 20 ms and an intentional 80 ms pre-execution wait in hands-free mode (600 ms for typed approval). App enumeration already warms in the background. A busy worker can delay a replacement even if its result gets discarded. |
| [Planning](../../windows_direct.py) | `contextual_plan` tries `direct_plan` first. Flash normalizes eligible missed commands. [language_steps](../../native_plan.py) uses a new HTTPS connection with a 25 s timeout and reads the full response before validation. The separate workflow planner can also require remote geometry. Count each call. |
| [Actuation](../../windows_direct.py) | `observe` polls at 55 ms, opening may wait up to 8 s, and exact-name clicks walk UIA up to depth 18 with three attempts. The third failed scan also waits. Text dispatch waits 4 ms per character plus per-character focus checks. Even 100 characters have around 400 ms of requested waits alone. |
| [Visual verification](../../windows_vision.py) | The optional GUI-Owl path is for selected Calculator/Paint workflows. [DeskForge](../../training/desk_preview.py) runs only in the simulator preview. Optimizing DeskForge cannot speed up the current direct path. |

### A small timing control

On this workspace, with app lookup stubbed, one warm local planning call for opening Notepad measured 0.020 ms median / 0.021 ms p95. A three-operation list request measured 0.055 / 0.074 ms. This isolates parser overhead only. It excludes voice, UIA, app enumeration, scheduling, execution and model inference. Reproduce on Windows from the repository root.

```powershell
@'
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch
from windows_direct import contextual_plan
with patch("windows_direct.installed_apps", new=lambda: [{"Name":"Notepad","AppID":"fixture"}]):
    for text in ("Open Notepad","Open Notepad then new tab then make a list of bread and tea"):
        samples = []
        for i in range(1100):
            start = perf_counter_ns()
            goals = contextual_plan(text, None, "", set())
            elapsed = (perf_counter_ns() - start) / 1e6
            assert len(goals) == (1 if text=="Open Notepad" else 3)
            if i >= 100:
                samples.append(elapsed)
        print(text, median(samples), sorted(samples)[949])
'@ | .\.venv\Scripts\python.exe -B -
```

## Proposed turn lifecycle

```text
speech starts ── capture target + epoch ─── read-only candidate snapshot ───┐
audio frames ─── partial transcription ──── stable final instruction ───────┤
                                                                          ▼
                local parse → optional ranking or one remote normalization
                                      ↓
                 validate proposal against live target and active epoch
                                      ↓
                     one guarded effect → read back → next decision
```

1. **Observe while listening.** Keep continuous capture, bind the original target early and read a narrow accessibility snapshot on a separate UIA-initialized thread. Subscribe to relevant focus, structure and document changes. Invalidate by process instance, window, tab/document, generation, focus, scale or bounds changes. Never cache permission to act. Keep screenshots and window labels local.
2. **Reduce end-of-speech delay safely.** Replay the same audio through 16-, 12- and 8-frame endpoints (512/384/256 ms). Include pauses before values, negations, background speech and corrections. Evaluate truncated commands and unintended dispatch along with latency. Experiment with rolling partial transcripts for display and read-only prefetch. Re-decode the committed segment. No typing, clicking or remote planning based solely on a partial. Keep the old endpoint if segmentation worsens.
3. **Route by missing information.** Run direct parsing for supported complete requests. Resolve explicit names locally. When intent is known but target relations need interpretation, score permitted candidates using [the CPU ranker](04-training.md). Require calibrated confidence, margin and a unique, freshly validated binding. A true tie needs clarification. When intent is missing, use one allowed Flash normalization request only if cloud planning is enabled and the command passes eligibility checks. Reparse and verify literal values and scope locally. Never broaden an initially denied operation through fallback.
4. **Consult vision selectively.** Missing UIA evidence can trigger a local crop and surrounding context in shadow mode. For an incomplete candidate set, invoke a separate proposal/grounding stage or hand off. A ranker cannot recover a control it never saw. Do not let a confident pixel score override a blocked or ambiguous action. Do not make a user wait for a cold model on an ordinary turn. Compare speech-only GPU, CPU speech plus one resident visual model, and GPU speech with vision disabled on the [6 GiB machine](../plan/02-laptop-and-models.md).
5. **Keep one writer.** Compile an accepted multi-step plan once. Bind dependent steps only after each preceding effect is checked. Recheck epoch, stop, foreground process, document identity, target uniqueness, enabled state, sensitivity and expected prior values immediately before dispatch. After a timeout, reconcile by reading back the bound object. Unknown means stop and show what may have happened. Never automatically repeat a non-idempotent action such as append or new tab.
6. **Handle interruption outside the policy.** F8, Ctrl+E, voice pause, replacement, focus loss and user takeover invalidate dependent queued work. Maintain a monotonic generation and cancellation token captured by each worker. Drop stale plans, partial transcripts and late API results even after resume. Preserve verified receipts. An already dispatched operation may finish. Reconcile before executing a dependent correction. Speech recognition itself has delay, so measure both acoustic-stop-to-inhibit and recognized-stop-to-inhibit.

**Browser boundary.** [Session.tick](../../aakashdive.py) requires `about:blank` and already uses a generation token and approval flow. Preserve those semantics, including separate approval for remaining streamed steps. Run InfiniteWeb in an independent test adapter with a new origin and context per episode, no session cookies, no downloads and outbound requests blocked. Share observations and receipts, never the production workspace page or its privileges.

## Instrumentation before optimization

Use a single monotonic clock per host. Assign turn/epoch, step, parent span, route, model revision, warm/cold, queue depth and outcome to spans. Default to durations and anonymous counts. Omit raw audio, text, document values, titles, tokens, screenshots and credentials. For synthetic runs keep a separate replay manifest.

| Metric | Start and end |
|---|---|
| Endpoint delay | Last labeled speech sample to clip commit. On live data label the last VAD-positive estimate separately |
| Response | End of speech to first visible acknowledgement, first validated proposal and first dispatched input, each separately |
| Execution | Dispatch to first independently confirmed effect, then to final verified state. Record unknown/blocked as outcomes, never zero-duration successes |
| Provider | Enqueue, connection, request sent, first byte, complete response, parsed result. Separate Voxtral, Flash and geometry. Track cancelled and billed late calls |
| Interruption | Stop event to dispatch inhibition, then to worker idle. Count post-stop inputs and in-flight effects separately |
| Resource use | Peak VRAM, RAM, queue delay, dropped clips, fallback frequency, model loads, UIA nodes walked, retries, input length and calls per verified task |

Replay each fixed provider response at zero delay and with injected delays of 250, 750 and 1,500 ms. Hold app events fixed relative to dispatch. Compare paired timelines and quality. One serial provider should add about one delay increment, two sequential calls about twice that. Overlapping work changes this slope. Attribute the remaining time from spans on the critical path, avoiding double-counting overlap. Never subtract two unpaired p95s.

**Initial budgets to test.** For warm, already-focused short commands, target p95 ≤100 ms from final transcript or validated provider reply to guarded dispatch, excluding explicit human review. Count local parsing, queuing and revalidation inside it. Target ≤800 ms from end of speech to first dispatch for short local turns and ≤100 ms from a recognized stop to inhibition, with zero newly dispatched input after inhibition. The 80 ms wait leaves almost no room for the first target. Compare cancellable readiness checks with the current grace period and reject regressions in takeover behavior. Report app startup, long typing and verification separately and always include them in final user-visible time.

Run at least 100 paired warm trials per common route for an initial p95, then repeat across restarts. Measure cold starts separately. Include error, expired, blocked and offline cases. Report p50, p95, counts, completion and unnecessary handoff for each route. For API turns call latency provider-dominated only when the provider occupies most of the measured critical path, the residual meets budget and the zero-delay replay confirms it. A fast acknowledgement alone does not qualify.

## Optimize in measured order

* If queues dominate, invalidate obsolete work immediately, use bounded latest-result delivery for read-only jobs and keep ordered user commands distinct. Keep the writer serialized. Give stop events priority over progress notifications.
* If UIA dominates, narrow searches by scope and role with completeness checks. Wake on observed state changes with bounded polling fallback. Remove the final useless backoff first. Keep focus validation. For long text test a verified bounded insertion path in an owned editor only, including interruption and exact Unicode readback.
* If provider overhead dominates, measure connection reuse, tighter validated response bounds and deadlines tied to remaining turn age. Avoid retrying malformed plans. Keep local operation available on network failure. Stream validated previews only where supported.
* If visual compute dominates, follow [the measured token ladder](03-efficiency.md). Revisit history pruning only once historical frames exist and cache compression only for a measured multi-token decode workload.
