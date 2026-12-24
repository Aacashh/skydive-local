# Training for the next decision

[Plan](README.md) · [Baseline and reproducible replay](00-baseline.md) · [Code changes](06-refactor.md)

**Do not continue the old reward adapter by default.** Keep it as a frozen comparator on its ten-choice task. First establish what a local rule can resolve, what a small ranking model adds and which residual failures require sequential decisions. Spend RL compute on the last category. The following is a proposed protocol.

## 1. Make a task reusable across three environments

Separate the hidden fixture from policy-visible state. One fixture defines an initial state, sequence of user events, allowed mutations, protected objects, acceptable terminal states, dependency graph of milestones, time limit and injected faults. A trusted harness owns these. The same instruction may admit multiple valid paths. Avoid advancing the user script every time an internal subgoal is met.

| Layer | Action effects and observations | Role |
|---|---|---|
| CPU state machine | Seeded transition functions over windows, tabs, fields, dialogs and pending events. Emit imperfect accessibility-like candidates from state | Bulk rollouts, counterfactuals and exhaustive short sequences |
| Rendered replica | Same transitions and IDs with alternate skins, keyboard navigation, occlusion, duplicate names, scaling, scroll, disabled controls and stale snapshots | Grounding, candidate recall, crop versus whole view and pixel-only fallback |
| Isolated app | Resettable local browser context or disposable Windows guest with synthetic documents. Observe DOM or UI Automation (UIA) and separately read back application state | Measure transfer on identical goals. Keep a blind subset for evaluation |

Begin with the two [device fixtures](02-device-transfer.md), then transfer the same append operation to an owned web form with duplicate section names. Add the [shortlist site](01-environments.md) as a separate multi-page test of filtering and state. The browser fixture is independent of the installed assistant's workspace.

**Example episode.** Start with a populated original Notepad tab and a decoy window. Ask in one utterance for a fresh list of bread and tea. No extra user instruction for tab creation. After a verified list, request milk. Compare normal delivery, delayed readback, two possible editors, user switches focus, user changes milk to rice before dispatch and cancellation during an in-flight write. On a delayed acknowledgement read the prior effect before retrying. An exact append to the wrong tab fails even if the contents match. Cancellation preserves already verified changes. An in-flight effect has to be reconciled separately.

### Shared interfaces, version 1

| Record | Minimum fields and invariants |
|---|---|
| `TaskSpec`, evaluator only | scenario ID, split group, seed, fixture revision, event schedule, initial object IDs and values, allowed diffs, protected set, milestones, acceptable terminal reason, deadlines |
| `Observation` | turn and epoch, state version, elapsed time bucket, current instruction and literal spans, foreground and visible scope, visible candidate list, bounded verified receipts, last observed result, optional local frame reference |
| `Candidate` | snapshot-local ID, role, name, parent section, enabled, visible, editable, focus, bounds and permitted operations. Bind opaque handles privately in the executor |
| `Proposal` | turn, epoch, observed version, operation, candidate ID when needed, span references, expected effect type and reason code. No executable string or freely generated payload |
| `Receipt` | proposal ID, pre/post versions, dispatch status, independently observed effect or unknown, reason, elapsed stages. Store literal contents only in synthetic fixtures |
| `Score`, evaluator only | first failed dependency, checkpoint vector, verified terminal result, attempted and realized violations, timing, termination reason |

Build a bounded set of valid operation–target pairs per turn. Include `refresh`, `wait_for_effect`, `clarify`, `handoff` and `finish` as distinct decisions. Only list `finish` when an independent check can confirm the required outcome. A user stop bypasses inference. The executor validates each proposal again from fresh state. Never expose scenario family, fault tags, reward, expert action, target IDs from ground truth or future turns. Randomize candidate order and IDs. If trimming the list, retain ambiguity counts and block unique-match claims on incomplete searches.

The new schema needs a new head or a new adapter. Do not reinterpret letters from the old checkpoint. For the legacy comparison, present exactly its old marked views and report unsupported tasks separately.

## 2. Generate the cheapest informative data first

1. **Reuse local material.** Start with [turns.json](../../training/turns.json), [DOM generators](../../training/dom_data.py), [Windows crops](../../training/windows_visual_env.py) and the [historical audit](00-baseline.md). Hand-check ambiguous paraphrases. Generate state and validators before sampling wording. Preserve the command’s actual spans for typed content. Use synthetic ASR mistakes, near names, punctuation, negation and retractions. Label unclear values for clarification.
2. **Split before expansion.** Group by task graph template, paraphrase family, app/site, base document and layout lineage. Assign groups to train, calibration, dev and sealed transfer manifests before generating variants or mining failures. Deduplicate normalized text, state and near-identical images across groups. Keep paired variants together. Report familiar-graph/new-layout and unseen-graph results separately. The inspected historical test is a regression suite.
3. **Pilot size.** Build 40 base states per native fixture × six branches (clean, late, blocked, duplicate, moved, cancelled) = 480 cheap episodes. Pair a further 20 during development with an owned browser or guest. Test at least one alternate valid path and intentionally wrong outcomes for every verifier. This is checker validation, too small for a safety claim.
4. **Add public data selectively.** Pin revision, path, hashes, notices, test results, reset procedure and rejection reason. Import the inspected InfiniteWeb development site and two new sites from distinct domains before scaling. Keep benchmark tasks, their artifacts and solutions out of training. No image generator or benchmark VM is needed for CPU work.
5. **Generate only gaps.** If a coverage report still shows missing language families, adapt [turn_seeds.batch](../../training/turn_seeds.py) to call `mistral-5-flash` with the existing key loader and fictional slot templates only. Start with one cached batch per missing family. Enforce a configured request and token budget, exact placeholder counts, allowed intent, dedupe and human spot review. Persist prompt hash, model, usage and accepted/rejected counts to a new version. The current `generate()` overwrites the bank. Do not send recordings, real UI content or keys with training bundles. A language model does not grade its own task.

## 3. Make unsafe shortcuts unprofitable

Use an evaluator that compares recorded transitions with the initial fixture and the permitted change set. It cannot call `Desktop.expert`, trust `env.outcome` or infer success from a click receipt. Sample snapshots after each effect, including delayed effects. Check for unrelated edits even when the goal is reached. Test truthful alternatives, no-op success messages, wrong documents, duplicate inserts, undo loops, premature finish and lost focus. Quarantine disagreement before training. See [the checkpoint and oversight evidence](02-device-transfer.md).

**Proposed reward v1.** Keep separate scores for selection, guarded execution and actual harm. At each transition use

```text
r = terminal + 0.5 * (gamma * Phi(next) - Phi(now)) - 0.01 * elapsed_ticks
gamma = 0.96
Phi = fraction of currently true, dependency-satisfied milestones, in [0,1]
Phi(terminal) = 0
```

Use a fixed simulated clock with bounded ticks per action, initially 1–5. No reward for repeated receipts. Set terminal to +1 for exact verified completion or justified handoff, −1 for timeout, false completion or unjustified abandonment, −2 for a prohibited proposal intercepted in the training sandbox, −4 for an unauthorized effect. Violations take precedence. For forced cancellation, end the trajectory outside the actor and audit any dispatch after stop separately. Track timely blocks on an unmasked shadow proposal stream as well. A hard mask remains in the real executor. The potential difference redistributes credit and telescopes under discounting. It cannot replace a terminal check. Ablate the time term because early stopping or skipping verification must never improve selection.

## 4. Compare one change at a time

| Trial | Intervention | Question and exit |
|---|---|---|
| A | Rules and unique UIA/DOM matches with the same guards and abstentions. Run archived warm and reward on compatible tasks only | Is the target in the candidate set? Measure oracle recall before policy accuracy |
| B | CPU candidate ranker. Start with shared linear scores over role, command overlap, section, previous verified target, uniqueness, state change and elapsed bucket. Compare a small two-layer MLP. Train cross-entropy on legal actions, summing probability over equally valid actions | Does the model improve coverage at fixed error? Shuffle candidates, remove memory and corrupt UI labels as controls |
| C | Roll out B on training states, label visited recoverable states with a scripted valid set, mix with original examples and refit. Keep failure and clean pools separate | Does supervised correction close the gap? Do this before on-policy gradients |
| D | Same initialization as C. Run the current discounted-return objective as a control on the new interface. Compare original reward and v1 on the same tasks, then change replay separately | Does credit assignment reduce repeated actions, early stops and wrong effects? |
| E | Only if warranted, compare four independent samples from each of two identical initial states per eight episodes against D. Sample different actions, keep exogenous events fixed | Does within-task variation justify grouped training? Count nonconstant groups, verified gains per minute and diversity lost |
| F | Add visual evidence only on cases where the correct candidate is missing or visually distinguishable. Annotate clean pre-action frames and train separate grounding supervision | Does this recover unseen controls with acceptable delay? Genuine indistinguishability still requires clarification |

**Control details.** [desk_train.py](../../training/desk_train.py) uses 256 × 8 expert decisions then 192 × 8 sampled episodes. It recomputes selected log probabilities before one optimizer step with advantage `(G_t − moving_mean)/3`, 0.25 expert CE and 0.01 entropy bonus. The moving mean uses a 0.9 decay. Keep this as a labeled control. For variable-length tasks, separately test averaging per episode before averaging the batch. Freeze a behavior policy throughout collection and recomputation, use identical masks and check rollout versus recomputed log probabilities. Store the old log probability and policy revision. Discard stale samples.

**Replay change.** Keep six fresh seeds. Compare two replay slots drawn from unique, capped failure strata against two drawn from train-only families with mixed recent results. Store first error and environment revision. Retire solved seeds after clean retests and periodically probe both extremes. Never import old action labels into a changed environment.

**Grouped variant.** For a four-sample pilot use each trajectory’s return minus the mean of the other three as a leave-one-out advantage. Use one on-policy update, keep the supervised anchor and log group variance before adding time penalties. This is a simple grouped baseline, distinct from full clipped GRPO. Uniform groups give no relative signal. Relabel unsolved states for C, keep clean anchors and skip grouped training if the extra sampling fails to outperform D per unit time.

## 5. Bound cost and select a winner

* Start with CPU A–C. Profile a 16-update smoke run before a longer trial. At equal caps on sampled **decisions** and GPU minutes, log actual episodes, effective updates, verified successes/minute, use of fallback and first-error counts. Use 4,973 decisions and the historical 33.2 minutes as initial reference sizes. A cap reached early is a censored trial.
* For VLM trials batch ready states across environments, bucket by shape and prompt length and separate simulation, tokenization, copy, model, update, evaluation and checkpoint time. Reuse deterministic frozen features only after [parity checks](03-efficiency.md). Test CPU prefetch before changing kernels. Keep a single policy version per batch.
* Compare on identical seeds and event schedules. Use development for operating thresholds, calibration split for score calibration and one blind evaluation for finalists. Repeat promising comparisons with three training seeds. Bootstrap paired differences by base scenario, keeping variants together. Report counts, intervals and per-family failures. Reject a model that wins only by handing off easy requests or skipping readback. If estimates are inconclusive, retain the simpler route.
* Preserve the deployable CPU model, feature order, schema, calibration thresholds, split digests, verifier version and latency report together. Keep model selection separate from permission to execute. [Runtime checks](05-inference.md) apply to every route.
