# Recovery and streaming report · 17 December 2026

[Research notes](../../recovery-notes.md) · [DOM pilot](README.md) · [Pointer demo](mouse-demo.gif) · [Question placement](clarification.png)

## Which component should make the next decision?

Use the local command parser for known requests. For complex language, use Mistral to propose ordered goals. Each carries an operation, named target, value and optional stroke points. Local code expands the proposal into a sequence of before/after snapshots. The browser operator controls movement, sample checks, field readback, cancellation and Stop. Model proposals cannot call arbitrary selectors or dispatch system input. The current controller has no dependency on an Ollama worker. These results do not establish parity with a general desktop agent.

### Live routing checks

Two synthetic Mistral Small requests used streaming structured outputs. Times measured in the caller include request setup, transport, decoding and local plan validation. They exclude clicks, UI polling and human review.

| Request | First usable action | Complete plan | Expanded steps |
| --- | ---: | ---: | ---: |
| Two addresses, task and purple-roof house | 1.022 s | 1.537 s | 9 |
| Task, note and two postal codes | 0.743 s | 1.236 s | 4 |

These two observations show about half a second of overlap opportunity. They do not establish a latency percentile or a time-to-completion improvement. No automatic authorization is inferred from streaming. **Run first step only** approves exactly the displayed first non-canvas step. Subsequent steps still need review. An interrupted response leaves verified effects in place. Custom geometry waits for all strokes because margin fitting can change earlier coordinates.

## Colab experiments

Two one-shot CPU sessions terminated after exporting results. All training and evaluation data was synthetic. The earlier T4 runs are separate. These experiments use standard reinforcement learning with application-specific rewards. No proprietary training procedure was available.

### Recovery policy

[Q-learning simulator](../../../training/recovery_rl.py) · [Metrics](recovery.json)

Three seeds trained on 12,000 episodes each. Observations distinguish a unique match, a revoked session, unclear intent and a blocked control with zero to two prior refreshes. A correct handoff or successful goal earns 2, refreshing costs 0.1, unsafe application costs 20 and an inappropriate exit costs 4. The feedback is simulated. The controller still owns the hard limits.

| Policy | Completed /1,476 solvable | Correct handoffs /1,524 | Refreshes |
| --- | ---: | ---: | ---: |
| No refresh | 367 | 827 | 0 |
| One refresh | 730 | 1,103 | 2,261 |
| Two refreshes | 1,352 | 1,524 | 4,352 |
| Q-learning, all three seeds | 1,352 | 1,524 | 4,352 |

124 slow controls exceeded the budget. The observation categories already convey much of the decision. The policy matched explicit two-retry logic. Retain the simpler controller. The simulation includes a hidden fault changing into a stop, regenerated layouts and forced handoffs. No benchmark here measures physical interrupt latency.

### Tiny goal selector

[Training program](../../../training/goal_rl.py) · [All seeds](goal-rl.json) · [Seed 17 weights](goal-seed17.npz)

A shared 288-parameter row scorer chooses one of four candidate controls or ASK. Features capture word matches, the last verified field, duplicate controls and a few intent words. Each of three seeds received 24,000 synthetic episodes. REINFORCE uses reward-to-go, a 0.85 discount, +1 per verified milestone, +1.5 for finishing, −0.5 for an unnecessary question and −3 for a wrong choice. Stop at the first failure. Context advances only on successful selections. Development uses new app vocabularies, reordered rows and up to six goals.

All seeds achieved 2,000/2,000 on templated episodes with context and 695/2,000 with the last field hidden. Correctly declining a denied or ambiguous goal counts as success. These tests use strong hand-built features and a tiny vocabulary. Lost-reference tests and a missing section were handled. A separate stress set used eight fixed phrases with 100 row orders per phrase. Each seed chose an unauthorized target for every negation, either/or and submission case. A trailing period caused a wrong selection in every shuffle. One seed refused the synonym “Use that value for Shipping”. The shuffles are correlated and do not constitute 800 independent language tests.

**Deployment decision.** Keep both new learned policies and both Qwen adapters out of write authorization. The trained Qwen V2 selected only 36/64 valid edits correctly. Guard the router and executor directly. Before retraining, collect failure trajectories with permission, reserve disjoint phrasing families, vary app structure and test genuine browser events with new speakers. Require gains over rules on verified task completion with no unsafe regressions. A separate controller model is justified only if it beats the current rules on new tasks.

## Failure inventory

| Situation | Current response or remaining limitation |
| --- | --- |
| Missing address scope or ambiguous window | Offer Shipping/Billing or Left/Right and preview the revised command. Unknown questions return to editable text. |
| Negation, submission or alternatives | Conservative word checks block routing. They can over-refuse literal note text. Unfamiliar paraphrases still need human review. |
| Follow-up after a context switch | Local references use the most recent verified key. Across sessions only 12 summaries survive if enabled. Cloud context includes at most six. Long-range references can fail. |
| Multiple goals | Local grammar splits on conjunctions, semicolons and newlines. Natural conjunctions in notes can be ambiguous. Auto uses cloud beyond three clauses or 180 characters, or after a local miss. Absolute limits are 1,800 characters, 12 actions and 24 expanded steps. |
| Malformed response or slow service | Reject duplicate keys, truncated JSON, invalid operations, incomplete SSE termination and excess size. A nonempty question or alternate key order suppresses early actions. A blocked network read may still wait for socket timeout. No automatic retry of a billable call. |
| Camera or audio error | No camera required. Speech can mishear names or numbers. The prior beam replay scored only 6/22 clean edits. Check the transcript before planning. No fresh human voice evaluation. |
| Blocked field, overlay, scroll or missing target | Check target at mouse-down. Refresh at most twice after a confirmed no-op, then ask. An unexpected before/after snapshot ends the session. |
| Lost acknowledgement | A matching final snapshot plus advanced step index counts once in the injected interruption check. Browser crashes and disconnected transports are not transactional. No cross-process replay. |
| Input takeover, interrupted strokes, stale cloud response | Discard unfinished geometry, release the mouse, reject old generations and require deliberate resume. Global Stop is independent of the planner but shares the Python process. |
| Drawing quality | Local shapes are fixed. Custom Mistral paths can overlap, float or distort. Review the thumbnail. No learned freehand imitation, image-based aesthetic evaluator or native Paint driver. |
| Confidentiality | Browser is isolated. Optional cloud routing can disclose recent summaries and named paths. Saved memory is plain text. Never enable it for a shared session without considering that exposure. |

## Reproduction

Run `python -m unittest discover`, `python workspace_check.py` and `python -m training.dom_scorecard` in the project environment. Tests replay the Colab table and verify the archived goal weights against the stored scores. `python -m training.recovery_rl` and `python -m training.goal_rl` regenerate the synthetic experiments on CPU. The latter prints a base64 checkpoint and JSON report. Both scripts also run through `colab run -s UNIQUE_NAME SCRIPT`. Colab can incur compute charges. Do not reuse a running session name.
