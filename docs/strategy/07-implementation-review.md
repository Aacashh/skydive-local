# Implementation review and training readiness

[Strategy](README.md) · [Original acceptance plan](06-refactor.md) · [Training protocol](04-training.md)

Reviewed the uncommitted workspace against `8105fde`, including new files and the Phase 6 handoff. No repository-specific coding standard or separate issue tracker was needed for the supplied plan. All figures here are local checks. No paid model or guest run was performed.

**Ready for the CPU A–C comparison and controlled fixture tests.** Keep the ranker out of live input. The GPU entry point still trains the legacy ten-letter control. Using it now would not train the new candidate ranker or a native sequential policy.

## Six phases

| Phase | What changed in review | Evidence still needed |
|---|---|---|
| 1 · Evaluation and timing | [Evaluation](../../training/desk_eval.py) batches active views again. The trainer stores all evaluation manifests, adapter and checker digests, rollout log probabilities, separate checker outcomes and first failures. Preview restores the split simulator and its own decision schema from the recorded archive. Turn IDs survive the audio queue, panel, planning and direct execution. | Paired warm/reward evaluation on the revised environment and fixed-view BF16/NF4 comparisons. Measure endpoint delay from labeled speech. Current capture spans can include waiting for speech. Actuation includes readback spans, so never sum them as disjoint work. |
| 2 · State and scoring | [Checker](../../training/desk_score.py) rejects multiple additions, unsafe ambiguous clicks and missing final readback. Added the native 40 × 2 × 6 pilot alongside the legacy 80 × 6 regression. | Native scenarios check scripted behavior. The renderer and DeskForge training path still use legacy scripts. The new fixtures do not prove real OS transfer or free-form text insertion. |
| 3 · Execution | [Panel](../../desktop_operator.py) now calls [run_routed](../../windows_direct.py), retaining native preconditions, process-instance checks and app readbacks. Generic key delivery, clicks and scrolls no longer authorize dependent writes. Stale snapshots fail closed. Endpoint and visual retry flags reach the runtime. | Mocked I/O only. Verify focus changes, hung providers, identical titles, real F8/Ctrl+E behavior and interruption in a disposable guest. Titles and process identity cannot uniquely identify all same-title tabs. Browser tab count does not prove profile identity. |
| 4 · Import and ranker | [Importer](../../training/web_import.py) accepts the actual four-file release and checks known hashes. [Ranker](../../training/rank_train.py) partitions source apps and distractors before sampling, orders collision donors, abstains on ties, rejects unsupported finish and invalid weights, and distinguishes decision accuracy from a synthetic edited-field diff. Trial C includes reobserved missed edits and excludes retries after wrong writes. | The form is an in-memory fixture. Test actual page interaction, independent reload and unrelated state separately. The stress slice is inspected development data. Prefix changes alone do not establish language generalization. The artifact version is now 2, so older rankers fall back to rules. |
| 5 · Trainer | [Launcher](../../training/desk_colab.py) and [worker](../../training/desk_worker.py) include the checker. Exact legal masks are compared separately from floating-point tolerances. Added an explicit short dev-only profile. Shared imports now resolve predictably in flat bundles, the package and archive preview. | No GPU updates performed. The production objective remains the control with the original failure pool. Native reward v1, stratified replay and grouped trials remain conditional experiments. A schema-less historical checkpoint remains suitable for frozen preview only. |
| 6 · Promotion | [Gates](../../promotion_gates.py) reject malformed numeric evidence, inconsistent counts and invalid timing distributions. Repeated states no longer produce a bound claiming independent trials. The general binomial calculation avoids underflow at large sample sizes. [Shadow](../../shadow_rank.py) reports invalid weight payloads. | Gates consume supplied evidence. Passing their unit tests does not pass a release gate. The shadow runner remains offline and dispatch-incapable. No end-to-end latency, independent live safety sample, provider-delay replay or transfer comparison has been established. |

## Standards

No hard coding-standard violation was identified. The code review raised five contract concerns and one maintainability concern. The ranker pooled apps, label agreement was called verification, legacy results had no independent checker, random donor choice depended on hash iteration, and numerical tolerance could conceal different action masks. The repeated import fallback also swallowed internal import errors. The changes above address these issues. Legacy result fields remain for continuity. Use `independent_outcomes` for the independent readback comparison.

## Spec

Seven findings in the independent spec pass concerned false success, train/dev overlap, unconditional finish, ties, the wrong pilot population, supervised corrections and checkpoint identification. Integration checks additionally exposed the panel bypass, incomplete archive restoration, raw dataset mismatch and confidence-bound problem. The implementation now supports useful comparisons, with the outstanding evidence in the last column above.

## Reproduced evidence

* 363 tests passed in the application environment and 8 in the training environment. The latter has Torch, which the application environment lacks. [Panel integration tests](../../test_review_integration.py) mock OS input. [Training integration tests](../../training/test_strategy_integration.py) cover the archive, checker, partitioning and artifact fallback.
* 480/480 scripted legacy and 480/480 scripted native cases matched expectations across six branches in each pilot. These are paired variants, not 960 independent trials. Both local launcher profiles passed 128 synthetic preflight episodes. Torch CPU loss matched the Python reference with and without masking. Gradients were finite and a changed mask was rejected.
* Replaying the 1,536 historical training action streams on the revised simulator, stopping at the first terminal event, left 74 unfinished prefixes. The independent judge flagged 14 legacy completions, 20 timeouts and 4 abandonments for disallowed state changes. Of the 14 completions, 13 involved a wrong browser profile and one an extra side effect. These are historical sampled actions under changed semantics, not fresh model results. Keep independent and legacy outcomes separate.
* The real [InfiniteWeb task](01-environments.md) was verified in `training/output/infiniteweb-audit/` using four pinned JSON files. Both qualifying entries, only the costlier entry and only the cheapest entry scored 0.3, 0.6 and 1.0. The checker also rejects the wrong shortlist name. No downloaded JavaScript ran. The local audit cache is ignored by Git.

| Rules-only diagnostic | Correct decisions | Verified synthetic edits / feasible | Wrong candidate selections |
|---|---:|---:|---:|
| Projects dev templates, seed 303 | 480/480 | 211/211 | 0 |
| Paraphrases, seed 404 | 105/160 | 17/72 | 0 |

The rules baseline saturated the regular dev templates. On paraphrases the first implementation ignored section constraints in eight cases. Requiring scope agreement removed those wrong selections. The remaining 55 missed feasible edits are the reason to compare B and C. Report coverage and false-action rate together. A model that abstains on every hard command is not an improvement.

## Next run

1. Run the CPU comparison in `training.rank_train`. It writes all three versioned candidates and their metrics to a fresh `training/output/rank-comparison-*/` directory and checks exported decisions against in-memory predictions. It leaves the previous export untouched. Compare rules, linear, MLP, no-memory and corrected models on both development slices. Keep the Journal partition sealed.
2. Run the best candidate in shadow on separately recorded synthetic observations. Compare with an oracle candidate list and verify state after actual app interactions in an isolated fixture. Reject regressions in wrong-target edits, cancellation or false blocks.
3. A short GPU control is available only if justified. `python -m training.desk_colab --smoke` is a local preflight. Adding `--start` requests a paid runtime. Fresh smoke uses eight warm updates, sixteen reward updates and eight dev episodes per evaluation. It skips the test split. Omitting `--smoke` retains the full schedule. No result from this control alone supports live deployment.

### Repeat the local checks

```powershell
$tests = Get-ChildItem -Path . -Filter 'test_*.py' | ForEach-Object { $_.BaseName }
$tests += Get-ChildItem -Path training -Filter 'test_*.py' |
    Where-Object Name -ne 'test_action_data.py' |
    ForEach-Object { 'training.' + $_.BaseName }
.\.venv\Scripts\python.exe -B -m unittest -q @tests
.\.venv-training\Scripts\python.exe -B -m unittest -q training.test_action_data
.\.venv\Scripts\python.exe -B -m training.desk_score
.\.venv\Scripts\python.exe -B -m training.desk_colab --smoke
```
