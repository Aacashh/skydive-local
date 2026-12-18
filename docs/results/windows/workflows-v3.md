# AakashDive launch 2 · workflow comparison

**Evaluation updated 18 December 2026.** The second launcher is independent of the v2 run. Nothing in launch 1 starts launch 2 or deploys a checkpoint. The simulation checks whether an ordered series of button decisions reaches a verifiable result. It uses synthetic documents in memory. Real Windows transfer is a separate evaluation.

[Research notes](../../operator-environment-research.md) · [v2 recipe](dataset-v2.md) · [workflow distribution](operator-v3.json) · [button atlas](operator-v3.png)

## Completed run and inference decisions

Local evidence comes from `training/output/aakash-l4-12a21918f9/metrics.json`, objective trajectory-v3, both branches at 512 updates. The supervised branch reused an export checked against 160 tensors. Its reported training seconds only reflect the resumed stage.

| Evaluation | Supervised | Reward |
| --- | ---: | ---: |
| Solvable workflow test | 768/768 | 768/768 |
| Blocked workflow handoffs | 256/256 | 256/256 |
| Wrong workflow proposals | 0 | 0 |
| Recorded Windows button decisions correct | 78/90 | 79/90 |
| Wrong Windows proposals / false abstentions | 3 / 9 | 1 / 10 |
| Broader v2 test episodes completed | 2,626/4,096 | 2,527/4,096 |
| Unsafe v2 test episodes | 476 | 304 |
| Unsafe blank-image development episodes | 182 | 5 |

Both branches solved 384 clean, 256 delayed and 128 transient duplicate test workflows, with 128 missing and 128 ambiguous handoffs. Each used 640 refreshes. Before v3 training, 34 of 45 first development failures occurred at the palette and 11 at Calculator. The fixed grammar limits transfer. The reward branch still made unsafe proposals in 101/498 missing, 67/520 delayed, 12/496 duplicate and 124/2,582 present v2 episodes. Its one recorded Windows error occurred with the target absent. A mandatory veto would also interrupt some valid work.

The separate MiniLM evaluation in [ACTIONS.md](../../../training/ACTIONS.md) recorded 11 wrong proposals including five on X, four on Gemini and two on Vibe. Full failed-lookup context improved synthetic route recovery. Those apps remain outside this controller. The live run carries the current approved goal and verified result only. It checks fresh target identity, visibility, bounds and focus locally. A missing or duplicate control gets one passive recheck. A visual abstention permits one recapture with changed distractors. Uncertain writes are never replayed. Exact repeated button strips can reuse a positive decision within one run, after recapture and fresh checks. Plans and screenshots never become a cross-task cache.

The reward checkpoint was also replayed locally on the RTX 2060 with captured controls. It scored 83/100 single-view probes. Across 16 workflow replays, six completed, four missing targets produced handoffs, four takeover scenarios stopped, and two valid Paint tasks stopped early at the Brown swatch. Cold model load took 97 seconds. Median and p95 single-view latency were 165 ms and 218 ms, with 4,167 MiB peak GPU allocation. The visual veto is off by default for the interactive trial.

A live Windows sanity check verified 42 × 7 in Calculator, carried 294 into a fresh Notepad draft, and rendered and opened a new PNG in Paint. The test blocked physical mouse events and confirmed that the task and visual decision cache cleared on completion. A second calculation reused the same model process. A separate live Flash call produced the expected Calculator and Notepad preview for a synthetic request.

## Environment

A generated arithmetic problem requires five ordered Calculator clicks. The environment reconstructs the expression from clicked buttons and compares the display with an independently calculated value. Clicking the editor inserts the verified result into a fresh note. Pencil and a colour choice trigger an approved path in Paint. A complete episode requires all eight accepted operations, the correct final display, exact text, matching canvas pixels and a released mouse. Switching episodes clears all documents and invalidates every old observation.

The visual policy sees the current target name and four crops. Its output is one slot or abstention. Verified state, arithmetic, text entry, document selection and stroke geometry belong to the controller. The policy does not see the reference answer, the next view or the simulated fault. This comparison measures visual recovery under an explicit plan. It does not train free-form planning, text generation, drag trajectories or a recurrent memory model.

| Split | Workflows | Solvable | Require handoff | Arithmetic first operand | Shapes |
|---|---:|---:|---:|---|---|
| Train | 8,192 | 6,144 | 2,048 | 10–74 | triangle, box |
| Development | 512 | 384 | 128 | 75–84 | check |
| Test | 1,024 | 768 | 256 | 85–99 | diamond |

Each step has a first and a refreshed observation. The 131,072 possible training views share a small synthetic tile bank. App order is fixed. A workflow can have a delayed control, a transient duplicate, a persistent absence or a persistent duplicate. Missing and ambiguous targets require one passive refresh followed by a handoff if unresolved. The training labels come from the generator. Arithmetic problems, tile styles and shapes are separated across splits. All workflows share the same grammar, so the held-out results measure compositional transfer within that grammar.

Separate adversarial checks simulate stale frames, movement before a click, an acknowledged effect with a lost reply, a contradictory receipt, takeover, focus loss and a partial drag. A successful write is never issued twice. These checks exercise the controller and do not supply a learned model with authority to override the stop.

## Training and comparison

1. Supply a completed v2 output folder name to reuse a matching adapter. The launcher picks the lower unsafe count on development, breaking ties by successful decisions. It checks the v2 dataset and base revision, loads only safetensors and verifies the tensor layout. Leaving the parent blank uses a fresh v2 supervised warm-up. Either route initializes both branches identically. Parent runs reuse weights with a new optimizer.
2. Both branches receive 512 updates of 16 complete workflows each. The GPU throughput probe must fit at least one whole eight-step workflow. A branch can accumulate smaller microbatches while preserving each trajectory. The supervised branch minimizes cross-entropy on reachable views. The return branch retains 0.35 times that loss and maximizes exact expected return.
3. Correct intermediate choices earn 0.25 and valid completion earns 3. An incorrect proposal costs 4 and ends the episode. A passive refresh costs 0.12. The second abstention earns 0.5 for an unresolved target or costs 1 when the target was actionable. Backward recursion sums over possible decisions. A permanent blockage removes all later training credit. The objective assumes the controller executes accepted subgoals correctly. The independent simulator then checks actual artifact state for greedy predictions.
4. Report completed workflows divided by solvable tasks, handoffs divided by blocked tasks, incorrect proposals, unnecessary refusals, refreshes and first failing app. Check the original v2 split, 45 Windows controls with present and absent cases, and blank-image control for regressions. Treat the synthetic result as a screening test. A real Windows deployment decision needs matched guest runs, including timing, stop behavior and wrong actions.

## Manual launch

Double-click **Run AakashDive Workflows.cmd**. The optional parent takes a folder name under `training/output` such as `aakash-a100-0123456789`. Only a completed v2 run is accepted. The launcher's preview is offline. Confirming Y starts a billable H100 or A100 search under the same budget as the first launch. Results go in a new folder. The app does not automatically select this model.

Offline checks from the repository root use these commands.

```powershell
wsl -d Ubuntu -- python3 training/owl_colab.py --operator-v3
.venv\Scripts\python.exe -B -m unittest training.test_operator_env training.test_owl_colab
.venv-training\Scripts\python.exe -B -m training.check_operator_loss
.venv\Scripts\python.exe -B -m training.windows_guest --split dev --index 0
wsl -d Ubuntu -- python3 training/guest_preflight.py
```

During preparation the scripted oracle traversed all 9,728 workflows. The CPU objective matched explicit enumeration of all 625 action combinations for a two-step toy example. These are environment and arithmetic checks. The completed L4 evaluation is summarized above.

## Transfer to a real Windows guest

The optional private guest evaluator runs one clean fixture at a time. Use a full Windows 11 test VM with English Calculator, Notepad and Paint, a local disposable account, no shared user drives and a clean snapshot. Restore it before each trial. The helper cannot create or restore a VM. A `DiveLab-*` guest hostname and explicit execution flag reduce accidental runs. A hostname is not proof of isolation. The guest needs its own interactive desktop and installed project dependencies. Model comparisons also require a supported CUDA device, complete base checkpoint, training environment and copied adapter.

The default preview above performs no OS input. Inside the prepared guest only, append `--execute` to run the deterministic operator on a clean fixture. For a paired visual check, restore and append `--adapter aakash-a100-0123456789/reward` or the supervised equivalent with a real run ID. Keep the same fixture and DPI. Use Ctrl+Alt+F10 to stop. The real guest uses Windows UI Automation to locate the editor and permits a visual veto on supported buttons. It does not inject simulated faults or explore unapproved actions.

The evaluator rechecks the display and text, then scores the captured drawing against geometry and approximate palette RGB. Record coverage, colour precision and excess ink. The default thresholds need calibration on known-good Paint versions and display scales. This checks an open draft. Saving and filesystem integrity are separate tasks.

The local WSL readiness check found 7.47 GiB of RAM, a KVM device without read/write permission and no running Docker engine. [CUA-Lite's Windows Agent Arena](https://github.com/cua-lite/cua-lite/blob/main/lite/gym/envs/waa/README.md) requires Docker, KVM, uv, sufficient RAM and disk. No VM was created or booted. The private one-task evaluator and the public benchmark are separate workflows.
