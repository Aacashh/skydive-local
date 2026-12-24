# Navigation from the current view

The December 22 trace establishes two separate failures. The accessibility reader stopped at depth 22 on turns 39 and 40. The 9B selector became ready after both turns. On turns 23 through 28 a repeated runtime ID in the active view prevented unrelated navigation. The speech filter discarded the device request before any model could see it. A smaller or larger model alone would inherit these problems.

The prior [workflow experiment](16-workflow-training.md) improved aggregate task counts after reward tuning, from 92 to 102 and 107 to 114 out of 160. Correct navigation sessions fell from 18 to 15 and 17 to 15 out of 32. The strongest local adapter got 15 of 29 cases and missed seven required blocks. These measures use different tasks from this experiment.

## Decision and evidence

* [WebLINX](https://proceedings.mlr.press/v235/lu24e.html) evaluates multi-turn instructions using relevant controls and history. Here each choice has an operation, role, section, label and location. The model receives the original request, starting scope, current view, up to three actions and the latest observation. It scores up to 16 letters. Unseen sites remain a separate test.
* [Agent-SAMA](https://arxiv.org/abs/2505.23596) motivates checking transitions after each action. The simulator lets a wrong turn change the next view. A visited branch is suppressed after backing out. A route may explore up to 14 steps. Missing, repeated, stale and redirected targets require different decisions.
* [OSWorld](https://arxiv.org/abs/2404.07972) motivates checking the resulting application state. The existing browser fixture checks its final heading and protected data. A premature finish, wrong control, repeated action or input after takeover counts against the policy. A correct handoff is recorded separately from completion.

## Runtime

[Live](../../live_plan.py) keeps direct commands available during warm-up. For unqualified scrolling it checks the nearest accessible scrolling ancestor under the original pointer and proves window ancestry. A full scan remains the fallback. “A little bit” means one small vertical UI Automation increment. Ordinary scrolling uses one large increment. The app determines the distance. Directional readback is required. Neither a delivered request nor a click is proof of an outcome.

[Navigation scans](../../interface.py) allow depth 64 while keeping the 600-control and three-second limits. Repeated IDs and their descendants are ineligible. Form scans retain strict identity and depth checks. “Someone's story” selects the first visible labeled owner in reading order, excluding creation and own-story controls in the fixtures. A named owner must match uniquely. A device needs a device view and a uniquely scoped Connect button. A new scan rechecks the binding. No raw screenshot or audio enters the training archive.

After completion, **Panel → Local → Trained** loads the latest compatible experiment through the local training environment when listening starts. The original GGUF options remain available. On an unresolved navigation request the trained adapter proposes one visible next step. It uses the focused window title and up to 14 eligible controls plus clarification and finish. Live checks the view and role again, then asks for the exact spoken click. It does not autonomously explore signed-in accounts. Full multi-step execution is confined to the simulator and isolated browser. Hidden controls, unlabeled images, crowded views, ambiguous speech and unsupported app actions can still prevent completion.

## Training and selection

The Windows CLI requests one A100 or L4. Capacity refusals trigger a 120-second delay between attempts. CLI-level retries add time. Authentication, unknown failures and exhausted entitlements stop the run. The worker verifies the GPU, uses the pinned Qwen3.5-4B base, NF4 and rank-8 LoRA, and has a three-hour release watchdog. The host backs up weights and metrics, validates source hashes and releases its own session. Partial adapters lack optimizer state.

[Training](../../training/wayfind_train.py) uses 2,460 supervised episodes and 800 reward episodes with seed 217. The [environment](../../training/wayfinding.py) combines 12 training domains from the existing navigation simulator with paired panels for stories, devices, tabs, scroll distance, paraphrases, chats, ordinal selection and parent sections. Three development domains and five transfer domains have separate vocabulary. Templates are shared. Demonstrations contain 6,436 and 2,263 decisions respectively. During reward tuning, two sampled paths start from each identical state. Their clipped return difference supplies a policy gradient. An expected-return loss on the demonstrated path and a supervised term stabilize learning. Wrong controls, wrong direction or amount, false completion and acting after takeover incur larger costs than an unnecessary question.

Each stage runs its own closed-loop evaluation on 186 development and 342 transfer episodes. Development selection minimizes hazards, then maximizes correct outcomes, then completed tasks. Transfer and voice results never select weights. Retain both adapters even if neither is acceptable. There is no automatic deployment.

## Local regression and reproduction

[Replay](../../training/wayfind_replay.py) uses 27 selected turns from five local logs and 12 standalone examples from the two existing recordings. Eight cached speech decodes yield 96 speech-to-plan checks. These use reconstructed controls and existing listening notes. They are regression examples, not a blind test or a fresh microphone capture. The actual saved speech clips stay local. The 94 ranking examples with reconstructed controls exclude app and URL launch cases without a visible target. The independent [browser harness](../../training/wayfind_local.py) covers 36 network-blocked Chrome cases including detours, missing targets, duplicates and deeper navigation.

Run from the Windows project root. The first three commands use no Colab GPU.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.wayfind_replay
.\.venv\Scripts\python.exe -B -m unittest test_grounded_live training.test_wayfinding
.\.venv\Scripts\python.exe -B -m training.workflow_colab --wayfind
~~~

The background launch is recorded in [runner.json](../../runs/wayfinding/runner.json). To start a separate billable run after the active one has ended, use the following command.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -B -m training.workflow_colab --wayfind --start
~~~

After download, local evaluation runs if at least 4,600 MiB of GPU memory is free. Re-run against a specific verified archive with the following command. It requires the previously cached workflow base and local replay.

~~~powershell
.\.venv-training\Scripts\python.exe -X utf8 -m training.wayfind_local training/output/<session>/output.zip
~~~

Look in the session directory for metrics.json, checkpoint.zip, output.zip, local-<stage>.json and browser-<stage>.json. The two local files are available only after their respective evaluations complete.
