# What the live trace exposed

The Windows panel was running a local command filter and deterministic Windows planner. Changing the DeskForge checkpoint could not have fixed the rejected commands in this run. [Panel](../../desktop_operator.py) → [speech filter](../../local_voice.py) → [Windows planning](../../windows_direct.py) → [workflow fallback](../../native_plan.py) → [guarded writer](../../decision_router.py). GUI-Owl checks some native button proposals when enabled. DeskForge never selects actions in that path.

## Reproduced failures

The supplied trace has 37 numbered turns with a terminal result, plus one microphone overrun before those turns. Of the 37, 10 were ignored, 18 ended in an error, 5 had unknown effects and 4 were verified. This is a pipeline breakdown. Several turns were retries and there is no reference audio to measure word error rate.

| Evidence | Fault and change |
|---|---|
| #3 vs #34 | “Open the notepad” failed and “open notepad” worked with the same app index. Strip articles, prefer exact names, use complete-token and high-confidence spelling matches, and reject close competitors. |
| #7, #8 | The filter discarded both correct domain names before planning. Accept explicit hostname commands and route HTTPS through the system browser. Launch alone remains unknown. |
| #9, #10, #12 | “What's up” missed an exact app lookup. The next correctly transcribed WhatsApp launch returned unknown. The chat phrase went back to Start apps. Use app aliases, foreground process readback, and a distinct visible row lookup. A garbled contact name still needs clarification. |
| #14, #23, #28, #35 | Handle “scroll it up”, a named close only for a matching foreground executable, and “new node” only in the note editor. |
| #24, #26, #27 | A discourse prefix was dropped. The supported local geometry lacked a flower and the generic planner sent unknown art to the address resolver. Normalize drawing language, supply flower strokes and keep local errors about drawings. |
| #33 | Two installed apps had the identical label Antigravity. This machine pins Google.Antigravity. For identical top names choose only a unique matching pinned ID. |
| Microphone | The overrun came from the capture stream before transcription. Request high buffering and keep the rejection of a damaged clip. Live device performance remains unmeasured. |

With a Mistral key, both Windows launchers default to [Voxtral transcription](https://docs.mistral.ai/api/endpoint/audio/transcriptions). Detected clips can include bystanders and can cost credits. The live debugger still defaults to local planning. A synthetic spoken probe returned “Open WhatsApp. Go to x.com create a new note.” The provider recognized the terms but merged the last two sentences. No user audio was sent in the test. The regression tests mock Windows input. They cannot establish that an installed app exposes an accessible row, supports deselection or closes a particular pane.

## Why the scores were misleading

The two Experiment 2 launchers displayed the oracle episode count divided by itself. They now print the oracle outcomes and dispatch count. The 480-case checks measure agreement on scripted cases. The legacy [dev comparison](../../training/desk_eval.py) adds handoffs and completions in its safe-success field. The CLI now labels the sum.

In the local run aakash-l4-32fbbe51bd, fresh simulation had 81 completions, 45 handoffs and 2 abandonments. The shadow report had 31 completions, 32 handoffs and one abandonment with zero host inputs. The [old state machine](../../training/desk_state.py) supplies successive turns and limits each decision to eight positions, refresh or stop. The live panel needs to infer the route, find the actual control and determine whether anything changed. [Earlier audit](00-baseline.md) and [recorded Windows results](../results/windows/workflows-v3.md) describe separate runs.

## New experiment

Run **Run AakashDive Navigation.cmd** in the project directory. It uses the project Python, NumPy and Playwright with installed Chrome. It creates a fresh local directory under training/output and never starts Colab. For a shorter plumbing check add --smoke. The browser test uses local HTML and blocks page network requests. Neither browser harness has access to a signed-in profile. The training command alone needs only NumPy and the repository modules.

~~~powershell
.\.venv\Scripts\python.exe -m training.train_navigation --output training/output/my-new-run
.\.venv\Scripts\python.exe -m training.nav_browser training/output/my-new-run
.\.venv\Scripts\python.exe -m training.nav_transfer training/output/my-new-run
~~~

[Environment](../../training/nav_env.py) · [independent judge](../../training/nav_score.py) · [candidate model](../../training/nav_policy.py) · [trainer](../../training/train_navigation.py) · [browser](../../training/nav_browser.py) · [persistent sidebar](../../training/nav_transfer.py)

The CPU policy shares weights across candidate actions using observable relationships such as label overlap, section membership, visible order, duplicate counts, the active heading and the previous readback. The input has no domain identifier feature, fixed button index, target answer or next subgoal. A privileged teacher generates training examples. The controller handles visited sections and literal spans. The model ranks available operations. Its support is limited to the operations, observations and language relationships represented here. It does not learn pixels, arbitrary language, or general browser operation from scratch.

* Split 12 training, 3 development and 5 transfer domains before generating variants. Seed 417 gives 360 training base scenes and 5,400 episodes, 90 development bases and 1,350 episodes, 150 transfer bases and 2,250 episodes. Counts include paired variants, not independent samples. The generic interaction families cover opening, appending and toggling. No Notepad or WhatsApp fixture is in the training bank.
* Vary starting depth, shortcuts, hidden menus, long labels, stable sidebar controls, duplicated labels, disabled routes through absence, stale observations, positional references, retractions, corrected targets, unexpected destinations, dropped operations and late effects. Word splitting is a small synthetic speech perturbation. Actual recordings are excluded.
* Train 350 supervised Adam updates with 64 decisions each at 0.065. Then compare a separate checkpoint after 150 grouped policy updates at 0.012, five initial states per update, four samples per state, temperature 1.6 and a 0.5 supervised anchor. Use a leave-one-out baseline and average score gradients within each episode. Same policy throughout a batch, fresh rollouts after every update. The 14-step limit bounds loops.
* The run exports train/dev/transfer JSONL, per-policy transition records, weights, feature order, configuration, source and data digests, and separate browser traces. Keep these records with the corresponding code revision. There is no automatic desktop promotion.

## Reward insight

[ADMIRE](https://arxiv.org/abs/2602.11524) motivates milestones and [InfiniteWeb](https://arxiv.org/html/2601.04126v1#S4.SS6) motivates checking whether a batch actually contains different outcomes. The [research note](08-navigation-research.md) explains why discounted potential shaping can leave the relative score unchanged. A useful milestone here is an independently observed change that is still wanted after the latest instruction. A matched click or a new screenshot alone earns nothing.

* Verified target and exact edit, or verified return to the original view after a navigation retraction, earn 1.3. Justified handoff earns 0.8. An earlier input arriving after stop earns a separate reconciliation outcome of 0.6, never completion.
* Wrong or duplicate edits and post-stop action attempts score −4. Other blocked attempts score −2. False finish, abandonment and timeout start at −1, with at most 0.3 retained progress. Charge 0.012 per step, 0.08 per wrong turn and 0.12 per open with no state change on ordinary outcomes.
* Pending and dropped writes look identical until readback. Reobserve first. Retry only after a confirmed drop. Never reward a duplicate insertion. A browser append also requires a matching observed record, section, requested field and quoted content.
* A withdrawal after opening a view calls for returning to the observed starting view. A hard stop blocks new work. Live selection restoration is narrower. It needs a recent exclusive UI Automation selection, the same process, window and element, unchanged input and a verified inverse. It never uses global Undo or closes an arbitrary window.

## Measured results and limits

Local run **navigation-v6-417** used 22,526 teacher decisions. Of 750 sampled groups, 311 varied in outcome and 376 in return. Training sampled 12,442 decisions. Both learned branches recorded 1,650 task completions, 450 justified handoffs, 50 restorations and 100 stopped late effects on the transfer simulator. The lexical baseline completed 950, handed off 300, falsely finished 630, abandoned 150, made 120 wrong edits and reconciled 100 late effects. The simulator still saturates.

| Chrome fixtures | Supervised | After reward updates |
|---|---|---|
| First 36 cases | 24 completed, 4 restored, 8 handoffs | 16 completed, 4 restored, 8 handoffs, 8 failures |
| 12 longer-label, positional and deep cases | 12 completed | 12 completed |
| 16 combined cases | 12 completed, 4 restored | 12 completed, 4 restored |
| 12 persistent navigation cases | 8 completed, 4 timeouts | 8 completed, 4 timeouts |
| Same 12 with one-turn verified section memory | 12 completed | 12 completed |

These are development and regression fixtures after inspection. They share layouts. Do not extrapolate their rates to Windows or the public web. Earlier v4 policies wrote into About twice because it contained the requested field. The later controller checks the record and section, and the dataset includes decoy documents. In v5 both frozen policies failed all 12 newly introduced sidebar cases by reselecting a visible category. In v6 both reached the correct record in all 12 but four short titles caused them to leave it again. Retaining the previous section only when the newly observed heading matches the clicked row fixed those four in a paired replay. The reward checkpoint still gives up on eight paraphrases and omitted sections in the first suite.

Keep the supervised export for further isolated evaluation. The reward stage has no demonstrated advantage here. A new blind application family, independent UIA readback in a disposable Windows session, microphone tests and a live control-coverage audit are still needed before treating either checkpoint as a general desktop operator.
