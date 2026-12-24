# AakashDive after the first DeskForge run

19 December 2026 · Working plan for the Windows assistant and owned browser workspace

**Decision to test first.** Keep the local executor in charge. Let speech and read-only observation overlap. Resolve routine turns against live controls without a model call. Ask a small local policy to rank ambiguous *permitted* actions and let it abstain. Keep the visual model off the common path. Measure what remains between end of speech and verified effect before buying more training time.

## Why this order

* **Ambiguity is the strongest signal in the run.** On the archived test, 99 of 103 expert-solvable episodes completed. All 15 handoffs were cancellations. None of the ten duplicate cases got a handoff. The current simulator changes the denominator, so re-score before resuming.
* **There is already a web data source.** The [InfiniteWeb release](https://huggingface.co/datasets/WhiteFlamesCN/InfiniteWeb-Dataset) contains 626 site task files. Start with the inspected two-candidate shortlist task and a trusted state checker. No generation budget is needed for the first pass.
* **Speed comes from the runtime first.** The assistant waits for about 512 ms of quiet before speech decoding. DeskForge only runs in preview. Continuous read-only observation, measured endpointing and interruption handling are more relevant to [Skydive’s interaction model](https://openai.com/index/meet-skydive/) than a faster preview model.
* **Do not assume either compression method will help here.** One image and a single action score leave no image history to shrink and no repeated decoding over cached image tokens.

**[Implementation review and current training readiness](07-implementation-review.md)** records the fixes, measured CPU baselines, remaining evidence and recommended first run. The work order below preserves the original design.

## Work order

| Order | Work and reference | Evidence needed to advance |
|---|---|---|
| 0 | [Reconstruct the ceiling](00-baseline.md) from the saved L4 artifacts and audit the evaluator | Reproducible denominators, split and simulator identity, and examples of false credit |
| 1 | Read [environment construction](01-environments.md), [device transfer and oversight](02-device-transfer.md) and [inference efficiency](03-efficiency.md) | Separate reusable assets from recipes and benchmark-only material. Identify which costs exist here |
| 2 | [Build a shared task and observation contract](04-training.md) | Two vertical slices replay across cheap state, rendered controls and isolated apps. Independent checks reject incorrect effects |
| 3 | [Measure the runtime and run a shadow policy](05-inference.md) | Paired speech and typed traces, attributed latency, interruption checks and a fallback path |
| 4 | [Implement and compare in small changes](06-refactor.md) | Evidence per change. Extend coverage only if quality, cost and safety gates pass |

Steps 0–1 and the designs for 2–4 are the scope of this reference set. Implementation starts with instrumentation and evaluator tests. Run those in parallel with data inspection. Defer paid rollouts until both are ready. Preserve [the original recipe](../../training/DESK.md) and [earlier Windows plan](../plan/README.md) for reproduction.

## What would change the decision?

* If rules plus fresh accessibility state solve a slice at the same coverage and error rate as a learned ranker, ship the rules there. Count clarification as a cost.
* If failures persist with perfect candidate lists, work on intent, memory or recovery. If the correct control is absent, improve perception or the adapter first.
* If verified local work dominates even with recorded API replies, isolate endpointing, UI waits and app launch before changing weights. An API-free command has no network latency to hide behind.
* If a visual fallback materially improves safe completion, benchmark its full path on the laptop alongside speech. Only then consider token or cache surgery.

All budgets and promotion criteria below are proposed engineering decisions unless identified as measured. None of the research scores are deployment claims.
