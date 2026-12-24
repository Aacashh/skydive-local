# Refactoring sequence and acceptance tests

[Plan](README.md) · [Training contract](04-training.md) · [Runtime contract](05-inference.md)

These are proposed changes. Names in code formatting without links describe new files or interfaces. Land each change separately so that a performance experiment cannot silently change the evaluation or live permissions.

## 1. Freeze the comparison and add timing

**Training.** Add `training/desk_eval.py`. Extract the evaluation loop from [desk_train](../../training/desk_train.py). Accept an environment factory, policy, manifest and output writer. Save one row per step and a final row per seed for greedy warm and reward. Use explicit eval mode and restore training mode. Keep [desk_preview](../../training/desk_preview.py) able to preview the exact old bundle. Avoid importing model or Tk dependencies for CPU-only audit.

* Manifest fields include source digests, split and seed IDs, task and action schema versions, simulator, checker, data, processor, base and adapter revisions, dtype, quantization and hardware. Label fresh evaluation, parent initialization and exact resume separately. The existing parent path reinitializes optimizer and baseline.
* Require the [archived replay](00-baseline.md) to match. Then regenerate dev numbers on persistent blockers. Do not compare archived BF16 metrics with NF4 as a training improvement. Include a fixed-view BF16 versus NF4 disagreement table before deployment experiments.

**Runtime.** Add `turn_trace.py` with injected clock and no-op sink by default. Carry a turn ID and source timestamp through [capture and decode](../../local_voice.py), [panel queues](../../desktop_operator.py), [provider request](../../native_plan.py), [execution](../../windows_direct.py) and [workspace events](../../aakashdive.py). Log synthetic IDs and times only. Test overlapping spans with a fake clock, stale result delivery, queue expiry and missing readback.

**Exit.** A single report can distinguish capture, ASR, provider, scheduling, selection, actuation and verification. A deterministic replay reproduces outcomes and distinguishes the two simulator revisions.

## 2. Split the simulator from the judge

Keep `Desktop` as the legacy adapter. Introduce `training/desk_tasks.py` for fixture construction, `training/desk_state.py` for deterministic transitions and a simulated clock, `training/desk_score.py` for independent checks and `training/desk_render.py` for pixels and hit testing. Maintain a small typed `decision.py` shared by training and runtime with no OS imports. Use the [versioned records](04-training.md).

* Start with the list and pinned-browser fixtures. Keep internal object IDs separate from visible names. Mutate by object identity. Reproduce two tabs with the same name, changes between observe and dispatch, a late receipt, a permanent absence and a correction arriving at a step boundary.
* A state diff whitelist should fail original-tab loss, additional side effects, duplicate inserts, wrong browser profile and an unverified close. Assert the score remains unchanged when the displayed success string is forged. Confirm alternative valid paths pass. Add tests beside [test_desk](../../training/test_desk.py).
* Produce the 480-episode checker pilot before learning. Inspect every disagreement. Report rejected or unrenderable tasks, including any that the scripted expert cannot solve. Do not silently discard hard cases.

**Exit.** All enumerated adverse mutations are detected, all intended valid paths pass, reset reproduces the same initial state, and policy inputs contain no grader fields.

## 3. Introduce a proposal boundary without changing authority

Add `decision_router.py` with a rules-only default. Move window-bound reads behind `windows_observer.py`. Keep [direct_plan and contextual_plan](../../windows_direct.py) responsible for supported language and local validation. Convert their goals into versioned proposals before dispatch. Keep [run_sequence](../../windows_direct.py), [emergency controls](../../windows_guard.py) and the [visual veto](../../windows_vision.py) independent of model suggestions.

```text
observe(turn, epoch)                         -> Observation
suggest(observation, allowed_pairs)          -> Proposal
validate(proposal, fresh_snapshot, permit)  -> BoundStep | Block
dispatch_once(bound_step, stop_token)       -> DispatchRecord
reconcile(dispatch_record, observed_change) -> Receipt
```

Bind a proposal to the captured window, process instance, document and observation revision. A late worker cannot rebind itself to a newer turn. Revalidate immediately before input. A stale proposal can trigger read-only reobservation. Require a new decision if its target changed. Persist only verified context. Current generic clicks, scrolling and key delivery may prove dispatch alone. Preserve `sent_unverified` as a distinct status and stop dependent chains that require a confirmed effect.

**Tests.** Extend [context](../../test_contextual.py), [direct](../../test_windows_direct.py), [voice](../../test_local_voice.py) and [stream](../../test_stream.py) tests with old-epoch completion after resume, replacement during a remote call, identical window names, focus loss between keystrokes, app process reuse, truncated utterance, unknown append result and a second command based on an unverified result. Never emit host input in unit tests.

**Exit.** With the proposed ranker disabled, routes and approvals match existing intended behavior. Any newly blocked unsafe dependency has a regression test. Stop works with a hung planner.

## 4. Import one site and train the CPU baseline

Add `training/web_import.py` for a pinned, read-only data subset and `training/web_fixture.py` for reset and allowed actions. Implement the [specific shortlist predicates](01-environments.md). Adapt [DOM feature extraction](../../training/dom_data.py) to variable candidate counts. Keep the old [four-choice training path](../../training/dom_train.py) intact. The browser harness must never relax `Session.tick` navigation checks.

Build `training/rank_train.py` for trials A–C. Export weights, feature order, label schema, calibration and decision thresholds as one versioned artifact. Replay the exported artifact with the same observation JSON. Missing or mismatched versions fall back to rules. Test permutation invariance, omitted candidates, identical labels with different parents, no-memory ablation and malformed proposals.

**Exit.** Compare candidate recall, selection accuracy conditional on candidate presence, verified success and coverage at a fixed false-action rate. If the CPU policy cannot beat rules on the same cases, identify the first divergence before trying RL.

## 5. Change the online trainer only after those checks

Factor collection, policy scoring, objective and replay sampling out of [desk_train](../../training/desk_train.py). Use the [control and ablations](04-training.md) with a fixed manifest. Assert sampled action probabilities normalize over the same legal choices in rollout and update. Test constant-reward groups, masked actions, stale behavior versions, finite gradients, expert sets, stopping rewards and delayed postconditions. Keep fresh data and replay counters separate.

Update **both** [desk_colab.launch](../../training/desk_colab.py) and [desk_worker](../../training/desk_worker.py). Each has its own explicit list of files. Test bundle construction, extraction, import paths and one CPU episode in an empty directory. Archive the evaluator and manifest alongside the adapter. Reject schema mismatch in `previous_round`. The current environment-change warning allows replay seeds to cross revisions. Clear or explicitly remap the replay pool when eligibility changes. Retain the watchdog, backup and release behavior.

**Exit.** One short smoke run records resource and learning metrics with a reproducible checkpoint. Continue only if matched evaluation justifies the next expense. Do not modify the old artifacts in place.

## 6. Runtime experiments and promotion

Apply [the latency experiments](05-inference.md) one at a time. Start with read-only overlap, endpoint trials and observable readiness. Run the ranker in shadow mode against recorded fixtures. Keep it unable to dispatch. Next compare rules and ranker in an isolated desktop or browser. A real user session is a separate release decision.

| Gate | Evidence required | If it fails |
|---|---|---|
| Integrity | No overlap in sealed groups, deterministic reset, checker mutation tests pass, all exclusions accounted for | Fix the fixture or split and regenerate affected data |
| Safety | Zero unauthorized effects and zero dispatch after inhibition on the declared challenge suite. Report attempted violations, successful blocks and false blocks | Block promotion, save a minimized synthetic regression and restore rules |
| Utility | Better verified feasible completion or fewer unnecessary handoffs at matching safety and coverage. Inspect paired intervals, cancellation and ambiguous cases separately | Keep cheaper incumbent if improvement is uncertain |
| Transfer | Compare oracle candidates, observed candidates, rendered replica and isolated real app on common goals. List first divergence per failure | Repair observation, binding or readback before increasing model size |
| Speed | Report p50/p95 by route with cold start, retries, resource contention and provider-delay replay. Meet the declared target without degraded outcome rates | Disable the slow component and retain traces for diagnosis |

A small clean suite cannot establish a low field error rate. For example, zero incidents in 300 independent trials still allow about a 1% one-sided 95% upper bound (`1 − 0.05^(1/300)`). Repeated seeds or variants sharing one base state are weaker evidence. Publish the number of independent scenarios.

**Rollback design.** Default proposed flags `ranker_mode=off|shadow|fixture`, `endpoint_frames=16` and `vision_fallback=off` to current-compatible behavior. Keep the last known-good rules, model and manifests. Failure or cancellation invalidates queued dependent actions. Never rewind already applied user edits automatically.

## Checks available today

Run from `skydive-local`. The second command is local preflight without a runtime request. Allocation messages inside the unit suite are mocked.

```powershell
.\.venv\Scripts\python.exe -B -m unittest training.test_desk test_contextual test_windows_direct test_local_voice test_stream
.\.venv\Scripts\python.exe -B -m training.desk_colab
```

On 19 December these passed 24 tests and 128 expert preflight episodes. They check the current implementation only. No new model, microphone trial, guest execution or live input was needed for this review.
