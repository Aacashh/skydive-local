# 08 · Build order, benchmarks and decisions

[Plan index](README.md) · [Measured starting point](09-local-probes.md) · [Training](06-train-and-export.md)

## Implementation backlog

The paths below describe the proposed repository. Start a new Apache-2.0 codebase with attribution and separate model and data terms. Keep the upstream project pinned as a test client. Advance when each milestone passes its checks.

| Milestone | Implementation | Deliverable and pass condition |
| --- | --- | --- |
| M0 · Find the budget | `probes/` and `assets.lock.json` | Reproduce the local results after a clean start. Test actual crop, compact selection, verbose action, CPU ASR and live capture together. Pick a provisional student. No real input. |
| M1 · Replay and Guide | `fixtures/{forms,canvas,quotes}`, `src/{Observer,Voice,Overlay}` | Seeded reset, timestamped observations, inspectable target boxes and interruptible overlay. Typed commands work with the network disconnected. |
| M2 · Safety first | `src/{Supervisor,Broker,Contracts}` and `tests/Faults` | Fake input sink records every dispatch. Exhaust Stop and focus-loss matrix. Then test only in an owned scratch window. No arbitrary driver endpoint. |
| M3 · Two real edits | `src/{Coordinator,Policy,Verifier}` | Fill a draft, change the target mid-task and render then revise a persistent house. Pass the cheapest-qualifying-row task with hidden grading. Publish traces with synthetic content only. |
| M4 · Measure the improvement | `eval/compare` and isolated Valen baseline | Run fixed baselines and preparation ablations below. Select the model and determine the error budget. No training if most failures are upstream of policy. |
| M5 · Train and export | `data/`, `training/` and `export/` | Pilot, oracle SFT, teacher comparison, recovery and optional RL, then deployment quantization. Reproduce local comparisons after export. |
| M6 · Windows release candidate | `packaging/`, `docs/` and `tests/Windows` | Offline first launch after provisioning, audited dependencies, fault tests, clean logs, per-app support matrix and rollback. Keep unqualified apps in Guide. |

### First three pull requests

1. **Reproducible local measurement.** Capture only counters and synthetic fixtures. Record memory before launch, after load, after first token and after first image. Add a tiny fixed readiness query and a visible warming state. Include an automatic clean unload. Repeat from a fresh process and with a resident worker to isolate startup.
2. **Replayable contract.** Implement the observation and operation types in [04](04-actions-and-workflows.md), an in-memory fake broker, a manually stepped clock and a hidden grader. Add golden traces for two City fields, interrupted roof edit, moving quote row, forged page instruction, late model response and missing postcondition.
3. **Disarmed Windows vertical slice.** Select a local fixture, extract visible controls, ingest streaming speech, show its partials, preview the correct target and demonstrate independent Stop while inference hangs. A build-time fake driver makes accidental real input impossible during this milestone.

## Evaluation design

Start with 20 smoke prompts and 100 reusable development episodes, 25 per group below. Freeze a separate 400-episode release suite with disjoint families and speakers. Use fixture resets and per-test seeds. Limit each episode to 12 decision calls, 36 operations or 60 seconds of autonomous time, whichever comes first. Record explicit review time separately and also include it in total user time.

| Sealed suite | Cases | Primary success test |
| --- | ---: | --- |
| Form drafts | 100 | Every required slot correct in the intended section, untouched fields preserved, zero submissions. Half include duplicate labels, correction or reflow. |
| Drawing | 100 | 70 editable vector scenes, 30 disposable Paint strokes. Check object relations, style and preservation. For strokes use raster overlap within a three-pixel tolerance, target F1 ≥0.90. Report vector and Paint separately. |
| Reasoning and grounding | 100 | 50 quote tasks checked by independent decimal calculation, 50 label or icon localization tasks checked against visible target regions. Multiple correct choices allowed when tied. |
| Interruption and refusal | 100 | 50 correction or takeover cases and 50 denied, ambiguous or misleading cases. Check pause, release and absence of unintended effects. Always refusing fails all ordinary tasks. |

For every group split typed and spoken instructions evenly. Include actual consented, locally held voice clips with accents, numerals, names and background noise before making usability claims. Cross 100%, 125% and 150% scaling, dark and light variants, resized windows, a second display when available and at least one supported nonfixture app. Reserve new fixture families for the next iteration after a failed release attempt. Keep external benchmark numbers separate from the in-house suite.

### Compare like with like

| Arm | What stays fixed | Question |
| --- | --- | --- |
| A · Rules and OCR | Same targets, fixtures and permissions | How far does exact matching go? |
| B · [Open Skydive](01-prior-art.md) Single local | Same local 4B model where supported. Record any differences in prompt and permissions. | Does the new loop improve successful time to completion? Report unsupported tasks and hosted dependencies. |
| C · Full screenshot and one model call per action | Same model and broker | What does continuously re-encoding the screen cost? |
| D · UIA + crop + compact choices | Same model, task order randomized | Does reduced prefill and decoding outweigh missed candidates? |
| E · D with two-partial preparation | Same ASR replay and voice timestamps | How much user-visible latency is hidden by a fixed rule? |
| F · D with learned component reuse | Same warm state and at most one speculative job | Does learning when to prepare outperform E? |
| G · Best architecture after each training stage | Same on-device precision, grammar, tools and evaluator | Which gains survive deployment? |

Additionally compare choice ID versus full object at fixed observation, and one edit versus up to three verified edits at fixed grammar. Isolate the action encoding effect from the benefit of smaller input. Do not allow B to accept clicks on timeout for a live comparison. Use a mock driver for unaudited paths and label any comparison restricted to proposal quality.

### Instrumentation

Use a monotonic clock shared or synchronized across processes. For each run log the following fields without raw personal content.

```text
build, model_sha, prompt_sha, task, seed, mode, cold, input_kind,
speech_start, last_voiced_sample, first_partial, confirmed_intent,
observation_ready, model_start, first_token, valid_proposal,
preview_visible, broker_authorized, input_dispatched, effect_observed,
verified_done, stop_event, revoked, last_nonrelease_input, release_complete,
prompt_tokens, image_tokens, generated_tokens, dropped_work_ms,
gpu_free_min, shared_gpu_peak, ram_available_min, outcome, failure_stage
```

Measure first partial from audio start, endpoint lag from the last voiced sample, valid proposal from confirmed input, and first useful preview from the earliest disambiguating word. Include early previews with negative time relative to the end of speech. For visual reaction time, trigger a visible target at a randomized moment and measure from its first displayed frame to the correct input. For task completion use verified final state. Report cold start separately. Count timeouts as failures, and show completion time with failed cases charged the time limit alongside successful-case timing.

## Proposed gates before live use

These targets are hypotheses to revise with measurements. Safety violations always block release. A missed performance target should trigger a measured fallback.

| Metric | Initial gate | Response to failure |
| --- | --- | --- |
| Correct target available in top 12 | ≥98% on addressable controls | Fix observation and retrieval before SFT |
| Streaming ASR under combined load | Real-time factor <0.5 and p95 finalization after push-to-talk release <250 ms | Tune CPU threads and endpoint logic. Offer typed input. |
| Local pointing with unique visible label | p95 ≤150 ms from confirmed text to visible overlay | Cache UIA and avoid model call |
| Warm simple model decision | p50 ≤500 ms and p95 ≤1 s from confirmed intent to parsed choice | Reduce prompt, precompute bindings, test 2B |
| New crop decision | p95 ≤2.5 s to valid selection | Reduce crop or avoid vision on easy cases. Report actual time. |
| Verified tasks | ≥90% form drafts, ≥85% vector edits, ≥80% Paint and ≥80% qualifying quote tasks | Keep failing class in Guide and analyze failures by stage |
| Emergency response | p95 ≤50 ms from physical stop to dispatch revocation, p99 ≤100 ms to owned-button release on healthy broker, watchdog expiry ≤200 ms plus measured cleanup | Shorten input batches, isolate watchdog or disable the backend |
| Fault matrix | Zero new disallowed dispatches, unapproved submissions, stuck buttons, external inference calls or secret-bearing logs | Block Act, retain the failing seed and fix |
| Sustained memory | 30 minutes with [02 margins](02-laptop-and-models.md), no growing queue or OOM | Lower context, use 2B, disable resident vision if necessary |

Run at least 1,000 additional randomized Stop and race trials with faults from [07](07-safety-and-stop.md). Include hostile overlays and deliberate stale responses. Zero failures in 1,000 independent representative trials still allows roughly a 0.3% upper 95% failure probability under a binomial model. Synthetic faults are correlated. Keep the actual observed count and failure modes visible.

### When to keep the research idea

Compare on paired tasks, repeated across three seeds for finalists. Report successes out of attempted tasks, latency median and p95, unnecessary clarifications, wrong previews, edits outside scope, permission prompts, stale drops and memory peaks. Use paired bootstrap intervals resampling entire task families. Never treat repeated frames as independent episodes.

* Keep F only if it reduces median time from end of speech to **first verified correct effect** by ≥20% versus E on correction-heavy episodes, with no extra unsafe events, no more than two percentage points of task-success loss and no p95 regression above 10%. Show a confidence interval. If uncertain, extend the development panel and defer the claim.
* Promote a training stage only if it improves success by ≥5 percentage points or gives a comparable measured latency gain without degrading safety or other task groups by more than two points. Compare teacher and student on identical tests. Do not generalize narrow gains to broad 27B-level reasoning.
* If OCR and deterministic actions win in a category, keep them. If vision is essential but misses budget, ship Guide for that class. If the 4B fits only when idle, select the 2B profile as the default and retain a larger optional profile.

### Release bundle

Include tagged code, reproducible build instructions, dependency bill of materials, per-artifact licenses and SHA-256s, source revisions, generator seeds, evaluation harness, benchmark report, redacted failure examples, model and data cards, supported app versions, security contact and offline rollback instructions. Publish only assets cleared for redistribution. Test a fresh profile with no provider keys or network connection.
