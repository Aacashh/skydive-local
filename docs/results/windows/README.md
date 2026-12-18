# AakashDive on Windows · 17 December 2026

## What worked on the real desktop

**Calculator → Notepad → Paint took 21.25 seconds** after a three-second idle gate on one Windows 11 desktop. AakashDive clicked 42 × 7, read 294 from Calculator, typed “AakashDive total = 294” into a fresh Notepad tab and drew a house and a tree using Paint's Pencil and palette. The image below is the captured 640 × 400 canvas. The real mouse test used Windows UI Automation for targeting and Windows input events for execution. No learned model controlled this run.

![Verified Paint canvas](paint.png)

The operator binds the app process, window handle, title and geometry. It checks the foreground window, cursor, held modifiers and hit target before input. Ctrl+Alt+F10 sets a stop signal independently. During drawing the mouse button is released in a finally block. A stop may leave a partial draft. A focus race between a check and an OS input event is still possible.

* **Geometry.** Identify Paint's canvas and tool via accessibility, map each vertex from 640 × 400 to visible physical pixels, and interpolate motion every five pixels or less. Compare before/after ink near each expected path every six canvas units. At least 70% of samples need changed pixels within three physical pixels. This checks path coverage. It does not grade exact colour, aesthetics, or changes elsewhere.
* **Context.** The native operator uses a single approved goal at a time, an exact role, name or automation ID, and the previous verified calculation when referenced. A local vision check can inspect four candidate crops. It can veto the proposed button. It cannot click its own alternative. Notepad text stays out of the vision model. Optional Mistral planning receives just the artwork request.
* **Observed failures.** Fast Unicode input repeated characters, so each character now requires a matching readback. Paint put an image child inside the Pencil button and resize handles on the blank border. The checks account for both. Moving the cursor alone left a dot. Absolute SendInput motion events during the drag solved this. Pointer movement interrupted a launch and a later stroke as intended.
* **Limits.** One successful run is a smoke test. English UI, visible tools, fresh documents and a new standard Calculator are required. Other apps, saved-file verification, general multi-monitor coverage, localisation, modal dialogs and varying DPI remain unverified. Test windows and partial drafts may remain open. Check them before saving. No desktop rollback is attempted.

## What trained

The completed Colab T4 pilot used [GUI-Owl 1.5 2B Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct/tree/528ceaec795bbfbe6103bd79e03db849feadfb24). See the [full model comparison and dataset notes](../../windows-research.md).

[Panel annotations](panels.json) came from real Windows UI Automation rectangles. Three manually reviewed small crops contain only the 24 Calculator keys, six Paint tools and 15 colour swatches. No Notepad screenshots, desktop recordings or application histories were uploaded. The original crops are local under `training/generated/windows`. The launcher pins all four input hashes. Replacing captures requires local review and new hashes. Reproducing the capture script requires a blank Paint file titled AakashProbe and Calculator visible.

1. **Direct point prediction** hit 31/45 controls. Calculator scored 20/24, tools 4/6 and palette 7/15. Median decode time was 549 ms and p95 was 780 ms, including a cold first request. A correct point alone is insufficient evidence that a task succeeded.
2. **Four-way selection plus abstention** used 20 training icons and 25 disjoint evaluation icons including all colours. Training shuffled distractors, randomized scale and removed the target with probability 0.23. The 100 evaluation strips reuse 25 icons. There were 17 missing-target strips. These are small, correlated fixture tests.
3. **Training** used rank 8 LoRA on the upper eight language MLP layers, 1,048,576 trainable parameters. The first 128 samples used cross-entropy. The next 256 maximized exact expected reward over five choices with an additional 0.20 cross-entropy weight. Correct choices earned +1, wrong clicks −2 and unnecessary abstention −0.5. This is a one-decision contextual bandit on real crops. There was no online exploration on the user's computer.

| Stage | Correct / 100 | Wrong button proposals | Correct missing-target refusals / 17 |
|---|---:|---:|---:|
| Base | 68 | 32 | 0 |
| Supervised warm-up | 76 | 20 | 8 |
| Warm-up plus reward | 82 | 12 | 13 |

[Raw T4 outputs](owl.json) include a blank-image control of 15/100. The reward checkpoint still made eight wrong proposals with the target present and four with it missing. An equal-budget supervised comparison was stopped before completion. The gain cannot yet be attributed to reward training alone. The saved local adapter is under `training/output/aakash-owl-17a/reward`. The local base download was stopped, so the optional veto and RTX 2060 replay are unverified and disabled. Neither the manual Colab launcher nor opening AakashDive resumes that download.

## Sequential training and deployment gates

[Three CPU Colab runs](polling.json) used 24,000 simulated sequences per seed. The observation contains the phase and elapsed-time bin. Q-learning selects a delay before another check. Stop signals and ambiguous targets bypass the policy. Evaluation masks early surrender and never reissues a potentially applied write. All policies and the fixed baseline solved the same 2,006 solvable sequences in a 4,000-case simulation. The other 1,994 cases stopped or handed back control. Mean polling fell from 53.15 to 19.65–30.71 per sequence, but mean waiting rose from 4.25 to 4.54–5.16 seconds. Keep the fixed schedule.

The offline visual task environment in `training/windows_visual_env.py` scores the Calculator and Paint sequences across ordinary, delayed, missing and takeover cases. A wrong target ends the episode. One abstention can request a fresh strip. A second ends the task. Only the environment logic has been tested with offline unit fixtures. No local model replay score is available.

For actual online RL, provision a disposable Windows VM with snapshots and guest-side verifiers, using [Windows Agent Arena](https://github.com/microsoft/WindowsAgentArena) as a reference. Keep real user documents, credentials and accounts out of that VM. Reset to a known image before each episode. Start with generated tasks and withhold apps, layouts and entire task families for evaluation. Score terminal saved text and image content independently from UI events. Penalize unintended changes, late input after interruption and repeated writes. Compare success, wrong actions, handoffs, median and p95 time against the deterministic operator before enabling a learned action policy. Colab here is a Linux trainer. No Windows VM was provisioned.

## Manual comparison launcher

Double-click **Run AakashDive Colab.cmd** in the repository root. The first offline check validates the reviewed crops and compiles the trainer and worker. Press Y to request a billable GPU. Closing the prompt or choosing N leaves the job unstarted. Nothing is scheduled.

The installed CLI has no separate free capacity query. The first successful allocation starts the job. Each round requests H100 first and A100 second. A success ends the search. It skips rejected accelerator types, sleeps five minutes after a round of temporary refusals and stops after six rounds by default. Colab's temporary refusal can also mean active-session limits. Explicit authentication, account limit, rate or billing failures stop the search. There is no T4 fallback or parallel allocation.

To adjust the wait from the repository root, use Windows PowerShell. The first command is offline. The second explicitly starts the job.

```powershell
wsl -d Ubuntu -- python3 training/owl_colab.py
wsl -d Ubuntu -- python3 training/owl_colab.py --start --rounds 12 --interval 600
```

The launcher now uses [dataset v2 and the paired H100/A100 recipe](dataset-v2.md). It benchmarks microbatches after allocation, with a fixed 256 views per optimizer update. The new path has not run on a GPU. Results go to `training/output/aakash-<gpu>-<id>` and do not automatically replace a deployed model.

Keep the terminal open. Ctrl+C cancels the wait or requests cleanup. The worker has a three-hour execution budget and arms a 190-minute backup timer. The launcher attempts to release its session on exit. After abrupt power or network loss, check `wsl -d Ubuntu -- /home/vulcan/.local/bin/colab --auth=oauth2 sessions` and stop only the session ID shown by the launcher if needed.
