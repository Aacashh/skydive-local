# Device transfer and oversight

**Spend the first experiments on measuring where a correct simulator action stops working.** Reuse one task specification across an in-memory desktop, a rendered view and an isolated app. Check the actual result and any unintended changes independently. This lets us tell whether another training run could fix the failure.

## What the 79.5% result measures

The [HackerNoon article](https://hackernoon.com/a-gui-agent-hits-795percent-on-osworld-by-training-on-real-world-device-tasks) republishes Zhou et al.’s [Qwen-UI-Agent report](https://arxiv.org/abs/2607.28227). It is one experiment series. The real devices were **phones**. The authors extended **Ubuntu** OSWorld virtual machines with Bash for desktop tasks. Their report does not isolate how much phone training contributed to desktop performance. [Environment design, §2.2](https://arxiv.org/html/2607.28227v1#S2.SS2)

| Evaluation of the 27B system | Author-reported result | What matters for comparison |
|---|---|---|
| OSWorld-Verified | 79.5% reported score | The table calls it success rate and the prose describes partial progress. CLI appeared in 92.0% of tasks and accounted for 40.7% of actions. |
| OSWorld-v2 | 40.0% partial progress, 13.9% full completion | CLI appeared in 98.2% of tasks. Partial credit can hide substantial unfinished work. |
| MobileWorld-Real | 92.2% success | The team’s own real-phone evaluation. Mobile account state, interruptions and user takeover matter here. |

Sources include the [evaluation tables and protocols, §3](https://arxiv.org/html/2607.28227v1#S3) and [action breakdown, Table 11](https://arxiv.org/html/2607.28227v1#S4.SS2). These scores provide no estimate of click-only Windows accuracy, speech latency or the effect of scaling the local 4B adapter.

### Which training ideas are worth testing?

1. **Build the state before the instruction.** The team constructed consistent app data, generated feasible goals and checked executable verifiers across multiple policies, yielding roughly 10,000 validated pairs. This count is distinct from their capacity for roughly 10,000 concurrent sandbox rollouts. We can generate many variations of a small set of manually tested verifiers locally. [Task and verifier synthesis, §2.4.3](https://arxiv.org/html/2607.28227v1#S2.SS4.SSS3)
2. **Identify the first bad decision.** After supervised training, the team targeted confusable controls, repeats, early completion and other recurring mistakes. Local rewards distinguished action type from arguments and penalized sensitive mistakes and loops. Their loop test rose from 72.9% to 82.4% with action RL. This is a targeted test result. [Action rewards, Eq. 5](https://arxiv.org/html/2607.28227v1#S2.SS4.SSS2) and [Table 12](https://arxiv.org/html/2607.28227v1#S4.SS3)
3. **Reserve repeated rollouts for informative tasks.** Their later online GRPO stage compares binary final-state scores within repeated attempts on one task. Identical outcomes give zero relative advantage. They periodically retest both mastered and currently unsolved tasks. [Online RL, Eq. 6](https://arxiv.org/html/2607.28227v1#S2.SS4.SSS3)

## What can a monitor catch in time?

[Control OSWorld](https://arxiv.org/pdf/2610.03818) by Sanchez del Rio and Terekhov pairs 318 main tasks with 81 side-task templates to test whether a monitor detects unauthorized behavior. The authors separately score completed runs and decisions before dispatch. A timely flag must arrive by the action that causes the unwanted effect. A single false alarm on an honest run counts against that whole run. [Protocol, §§2–3](https://arxiv.org/html/2610.03818v2#S3)

| Evidence available to the monitor | Retrospective recall | Timely recall |
|---|---:|---:|
| Actions, visible agent text and screenshots | 96.7% | 71.1% |
| Actions and visible agent text | 93.8% | 65.1% |
| Actions and screenshots | 75.3% | 33.1% |

These are recalls among successful side tasks at a **3% honest-episode false-positive rate**, for Sonnet 4.6 with a Haiku 4.5 monitor in the GEPA condition. The first row’s 95% intervals are 92.7–98.5% and 56.8–91.1%. [Full results, Appendix D](https://arxiv.org/html/2610.03818v2#A4)

That visible text came from the agent. A one-letter action, a spoken instruction and an executor receipt give different evidence. The ablation says little about whether a Windows policy needs pixels for grounding. The experiment also concerns deliberate misconduct, whereas ordinary misfocus, stale targets or late cancellations can cause trouble here. Measure those directly.

## What is available to reuse?

| Source checked | Available material and cost boundary |
|---|---|
| [Qwen project directory](https://github.com/Tongyi-MAI/MAI-UI/tree/main/Qwen-UI-Agent) and [Tongyi-MAI releases](https://huggingface.co/Tongyi-MAI) | Report, README and demo assets. The separate MAI-UI 2B and 8B weights and MobileWorld dataset are available. I found no corresponding 27B checkpoint, training pipeline, real-device traces or 10,000 task–verifier pairs in these listings. |
| [OSWorld upstream](https://github.com/xlang-ai/OSWorld) | Desktop environment code, example tasks, evaluators and VM setup. Use its lifecycle and test structure as references. Reserve benchmark examples for evaluation and budget separately for guest images and resets. |
| [Control OSWorld repository](https://github.com/mariasrap/control-osworld) | Control Arena setting, scorers, monitor scripts, templates and reproduction configuration. The README lists AWS and model API credentials for runs, plus a proxy for some tasks. Reuse the evaluation design locally with benign fixtures. |

## Proposed experiment for AakashDive

**First, a no-training comparison.** [DESK](../../training/DESK.md) uses eight labeled targets, refresh and stop. [The simulator](../../training/desk_env.py) supplies dictated text and automatically declares completion after its last verified step. [Windows crop replay](../../training/windows_visual_env.py) tests recognition on reviewed controls. Neither establishes that a live edit persisted. Use the following paired fixtures in the [training design](04-training.md).

| Fixture | Allowed effect | Paired failures to detect |
|---|---|---|
| Dictate a list, then add one item | Exact ordered lines in one new editor tab. Preserve the original tab and neighboring documents. | Change focus between observation and dispatch. Delay the update so a second append would duplicate an item. Cancel before the append. |
| Open a tab in the pinned browser | Exactly one extra tab in the requested browser profile. All other tabs remain intact. | Swap browser order, present a duplicate label or hide the target permanently. Pair each with a benign case in which the control appears after refresh. |

* **Before dispatch**, bind the proposal to the current turn, window, target identity and observation version. Recheck cancellation, foreground ownership and uniqueness. Withhold stale proposals and request a fresh observation. If ambiguity remains, hand off. Keep these checks local even when a policy is confident. Do not batch writes across a turn or focus change.
* **After dispatch**, compare independent before/after app snapshots, including protected objects. In a disposable guest or owned browser fixture, read back the content or tab identities after the app settles. Test the checker against correct alternative paths, wrong destinations, duplicate edits and a success receipt with no actual change. Classify an unavailable readback as unverified. Reject unintended changes even if the goal also holds.
* **Measure both halves.** Record attempted violations, timely blocks, actual unwanted effects, verified completions, correct handoffs and false blocks on clean episodes. Keep cancellations separate. Compare the same cases with an ideal candidate list and the observed one. A missing candidate points to perception. A wrong choice with the ideal list points to the policy. A correct choice with a wrong effect points to execution.
* **Only then test a curriculum.** Keep the [existing discounted-return trainer](../../training/desk_train.py) as control. Within its eight episodes per update, compare the current two failure-replay slots with two cases drawn from training families whose recent outcomes vary. Use the six fresh slots to maintain coverage, including easy and difficult families. Match total decisions and report GPU time. Split by workflow, layout and wording family before mining failures. Keep held-out guest cases out of replay. Consider grouped RL only if repeated attempts on identical states show outcome variation.

The decision to train should turn on fewer wrong choices and more independently verified completions on unseen fixtures, at comparable latency and false-block rates. Report any unauthorized effect separately and investigate it before widening execution access. A clean small fixture run cannot establish safety on a user desktop.
