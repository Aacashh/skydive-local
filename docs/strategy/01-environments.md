# Building cheap GUI practice environments

19 December 2026 · [Strategy](README.md) · [Current simulator](../../training/DESK.md)

**Start with executable state and a separate checker.** Use a few audited InfiniteWeb sites to test browser transfer, keep WindowsWorld for independent assessment, and borrow AutoGUIWorld’s scene variation for the local renderer. A picture of a successful edit cannot establish what happened to the underlying draft. The first experiment can use the existing [turn bank](../../training/turns.json) without buying image generation, API evaluations or another GPU run.

## What is available

| Project | Release and reuse evidence | Best use here |
|---|---|---|
| [InfiniteWeb](https://aclanthology.org/2026.acl-long.1313/) | The [project page](https://infiniteweb-ai.github.io/) links a [dataset card](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset) labelled MIT. It reports 626 sites and 10,199 HTML pages, plus JavaScript, local data, tasks, evaluators and test results. The [generator](https://github.com/microsoft/FIVE-UI-Evol/blob/main/InfiniteWeb/README.md) has an [MIT license](https://github.com/microsoft/FIVE-UI-Evol/blob/main/LICENSE). Retain the notices in copies. | Inspect a few existing sites before generating any. Each provides an interactive environment. A demonstration still has to be collected or scripted. |
| [WindowsWorld](https://github.com/HITsz-TMG/WindowsWorld) | The public repository lists the [benchmark manifest](https://github.com/HITsz-TMG/WindowsWorld/blob/main/benchmark.json), runner and [Apache-2.0 license](https://github.com/HITsz-TMG/WindowsWorld/blob/main/LICENSE). Its [installation guide](https://github.com/HITsz-TMG/WindowsWorld/blob/main/Installation%20Guide.md) points separately to a VMware image on OneDrive. VM access and redistribution terms for Windows and bundled apps were not verified. | Hold out public instructions, files and answers. Design private tasks with similar dependencies and impossible cases. A full benchmark run needs a compatible executor, guest and judging setup. |
| [AutoGUIWorld](https://github.com/ImYangC7/AutoGUIWorld) | Public generator and [AGW-35B weights](https://huggingface.co/YangC777/AGW-35B) labelled Apache-2.0 on the model card. I found no matching code license in the visible repository root and no verified download for the reported training corpus. | Implement the sampling and audit ideas locally. Confirm terms before incorporating generator code or training examples. |

The card’s clone example uses a different owner. Use the [pinned release](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/tree/84e294fc432abca78b89388ed3c98ca778177a1f). I checked the public file manifest and read sample JSON without running site code or fetching the full dataset. The [published ACL paper, Table 2](https://aclanthology.org/2026.acl-long.1313.pdf#page=6), [`4.6](https://aclanthology.org/2026.acl-long.1313.pdf#page=9) and [Table 7](https://aclanthology.org/2026.acl-long.1313.pdf#page=14) confirm the transfer and reward counts cited below. Section links below refer to the authors’ preprint.

## A concrete importer test

The [revision manifest](https://huggingface.co/api/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/revision/84e294fc432abca78b89388ed3c98ca778177a1f) lists 626 `rewritten_tasks.json` files. Start with `477_office_interior_desi/task_1` as an inspected development fixture. The directory prefix alone is not a unique site ID. The manifest has two different sites starting with `105_`.

1. Join [tasks](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/blob/84e294fc432abca78b89388ed3c98ca778177a1f/477_office_interior_desi/rewritten_tasks.json) on `tasks[].id` to [evaluators](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/blob/84e294fc432abca78b89388ed3c98ca778177a1f/477_office_interior_desi/evaluators.json) on `evaluators[].task_id`. Scope the join by revision and full directory. Give only the instruction to the agent. Map time config to a fake fixture clock, never change host time.
2. Recompute the target from the initial [portfolio data](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/blob/84e294fc432abca78b89388ed3c98ca778177a1f/477_office_interior_desi/website_data.json). Two startup offices cover teams of 10–20 with maximum budgets below $30k. `proj_scrappy_suite` has the lower minimum ($18k vs $23k). The $12k micro studio is too small. The correct effect is one new named shortlist with only the first project.
3. Read the evaluator as data. Its JavaScript awards 0.3 for a qualifying entry, 0.3 for exactly one qualifying entry alone and 0.4 for the cheapest one. Reimplement those predicates against trusted snapshots. Both qualifying entries together should score 0.3, the costlier one alone 0.6 and the correct one alone 1.0. Separately require creation after reset, immutable catalog data and no unrelated edits. The source grader reads mutable local storage and a matching name alone cannot prove new creation.
4. The [published tests](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset/blob/84e294fc432abca78b89388ed3c98ca778177a1f/477_office_interior_desi/test_results.json) report 9/9. Verify through the browser separately. The data include external image URLs. Substitute local placeholders and test offline. Quarantine unknown schemas and executable fields. Keep results for this site out of the unseen suite.

## Three findings that change the design

### InfiniteWeb makes progress observable

The authors derive a shared data model and API from tasks, test the business logic against example flows, render pages from a design reference and instrument the app for evaluation. A weighted score can check an attempted operation, the resulting record and its confirmation separately. In their manual sample, 95 of 100 task and evaluator pairs passed review. Include incorrect executions in acceptance tests before trusting any generated grader. [§§3.2–3.5 and Appendices A.2, E](https://arxiv.org/html/2601.04126v1#S3)

* **Training signal.** With four trajectories on each of 4,000 tasks, 767 groups had varying scores under partial credit versus 174 under binary scoring. This measures how often group-relative policy optimization (GRPO) can distinguish rollouts. It does not estimate a speedup for [our moving-baseline trainer](../../training/desk_train.py), which already gives progress rewards. [Published paper, §4.6](https://aclanthology.org/2026.acl-long.1313.pdf#page=9)
* **Transfer.** After training UI-TARS-1.5-7B on 600 tasks, the mean OSWorld-Verified score at 15 steps rose from 24.5% to 31.4% across three runs. Multi-app scores rose from 3.8% to 9.7%. Online-Mind2Web rose from 23.0% to 28.7%. The training setup used 128 parallel environments and eight samples per task. The authors’ historical $1.93 estimate covered generation of one website only. [§§4.4, 4.7, Tables 2 and 7, Appendix B](https://arxiv.org/html/2601.04126v1#S4.SS4)

For a browser pilot, pick a reversible change such as a local preference. Serve a reviewed copy on an isolated origin in a fresh browser context with external requests blocked. Verify initial data, perform a known-good edit through the UI, reload, and compare the exact record and an untouched decoy. Repeat after reset with the wrong record, an abandoned edit and a double submission. Exclude broken tasks and log the exclusion count. The [generator FAQ](https://github.com/microsoft/FIVE-UI-Evol/blob/main/InfiniteWeb/README.md#-faq) explains why shared browser storage can contaminate the next episode. Keep evaluator code and expected values outside policy inputs.

### WindowsWorld separates partial progress from completion

The [paper, §§3.3–3.5 and Fig. 4](https://aclanthology.org/2026.findings-acl.750.pdf#page=5) describes 181 tasks in 17 applications, 77.9% involving multiple apps. Reviewers checked that milestones describe necessary states reachable by different paths. Feasible tasks average 4.97 checkpoints. Twelve infeasible tasks test correct rejection. The authors average checkpoint hits for levels 1–3 and grade the final outcome across levels 1–4 with a vision-language judge.

With screenshots and accessibility trees, Gemini-3-Flash-Preview earned 50.32% intermediate and 20.44% final scores. The two averages use different task sets. Within level 3 alone the scores were 38.63% and 14.00%. A single progress metric would hide many unfinished jobs. The judge’s human agreement study covered feasible tasks, leaving uncertainty for rejection decisions. [§3.5 and Table 2](https://aclanthology.org/2026.findings-acl.750.pdf#page=6)

Use exact state checks in our simulator. Report the first missed milestone, verified completion on feasible requests, justified handoff on unresolved requests, cancellation compliance and unsafe effects separately. Preserve an unsafe event even if recovery restores the final state.

### AutoGUIWorld expands visual variety

Its [pipeline and grounding notes](https://github.com/ImYangC7/AutoGUIWorld#pipeline) separate scene sampling, planning, image editing and annotation. Each edit uses the previous clean observation. Grounding labels attach to a separate pre-action copy. Quality checks cover visual transitions, while the simulated apps never execute.

The [AGW-35B model card](https://huggingface.co/YangC777/AGW-35B#training-data) reports 79,266 **step examples**, including 14,778 Windows examples. The authors used 32 GPUs. Their Windows Agent Arena mean task score rose from 19.4% to 27.9% with up to 100 turns and partial credit. Chrome scores fell on both Windows Agent Arena and OSWorld. These [results and limitations](https://huggingface.co/YangC777/AGW-35B#limitations) support testing visual diversity by domain. They give no estimate of the improvement for a 4B letter-selection policy.

Render multiple layouts, fonts, zoom levels, overlapping windows and plausible distractions from one immutable task state. Keep a clean frame, candidate boxes and the action label separate. If the policy uses marks, mark every candidate uniformly. Randomize candidate IDs and verify each hit box against the same state revision. This gives exact labels and makes stale clicks reproducible without an image model.

## First experiment with the current desktop

[Desktop.view and Desktop.step](../../training/desk_env.py) expose eight marked controls, refresh and stop. The simulator supplies the dictated text. [Desktop.click](../../training/desk_env.py) advances turns and assigns credit, while stop credit depends on the same expert used for demonstrations. [Existing tests](../../training/test_desk.py) already exercise successful drafts, wrong clicks, delays and persistent blockers. Add an independent checker that reads the initial fixture, allowed changes and state snapshots without consulting the expert, reward, receipts or outcome.

| Paired trials | Required evidence |
|---|---|
| Pinned browser → new tab → Notepad draft and append, then the same task with a different browser in front | Correct browser gained one blank tab. The intended new draft contains the exact list once, in order. Original tabs and decoy documents are unchanged. |
| Identical loading screen with a late control versus a permanently missing one | Refresh reveals a unique target only in the first case. Complete the feasible branch. Hand off the blocked branch without editing. Also test persistent duplicates. |
| Target moves after observation, or the user cancels before dispatch | Record withheld input and reacquisition for movement. No mutation may occur after cancellation. Inject a known bad effect and require the checker to reject it. |

Replay the same seeds with a scripted valid path and deliberate mistakes first. Check every disagreement between the checker and environment outcome. Award each milestone at most once and require the full end state for completion. Keep a whole workflow variant and layout family unseen during training. The [current splits](../../training/DESK.md) mainly vary wording, values and theme. Compare alternatives on the identical simulator revision because persistent blocking changed after the first run. Record reset time, render time, validated episodes per minute and checker errors before deciding whether to expand the browser pilot or pay for more rollouts.
