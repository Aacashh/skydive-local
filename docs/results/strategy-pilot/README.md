# Strategy Pilot Summary & Required Changes Before Full Training

19 December 2026 · [CPU Policy Comparison](cpu-policy-comparison.md) · [GPU Smoke Training Report](gpu-smoke-training.md) · [Training Protocol](../../strategy/04-training.md)

Both pilot runs completed their diagnostic objectives without spending full-run compute or unsealing the `Journal` test split:
1. **CPU Policy Comparison (Trials A–C + Mistral Stress):** `C_corrected` recovered **100% of feasible edits on `challenge`** (72/72 vs 17/72 for rules; paired bootstrap Δ = +0.764 [+0.662, +0.857]) and **98.2% on unseen `mistral-5-flash` spoken paraphrases** (214/218). **However, it failed two safety gates:** (a) 100% of dev/challenge false actions came from feature aliasing on absent targets, and (b) on realistic Mistral denied/cancel phrasings, **`C_corrected` actively edited the form on 50/60 denied commands (83.3%)**, pushing FAR to 15.0% (25.2% of acted turns).
2. **Colab GPU Smoke Run (`aakash-a100-88b0a4990f` on A100-40GB):** Confirmed ~2.5× speedup over L4 (`0.60 s/warm step`, `2.89 s/reward step`, `20.4 GiB` peak VRAM) and 8/8 exact agreement between the simulator and independent snapshot checker (`desk_score.py`). **However, it crashed mid-reward-stage (step 9–15 of 16)** on `assert_consistency` (`0.498`-nat rollout-vs-update log-prob divergence on unchanged weights), proving the current trainer **cannot complete a full 192-step run without fixing batch/padding parity.**

**Recommendation: Do NOT launch a full training run yet.** Apply the P0 changes below, re-run the cheap CPU comparison + a passing 16-step GPU smoke run, and only then commit full GPU compute.

---

## P0 Blockers (Must Fix Before Full Training)

### 1. Fix Rollout-vs-Update Micro-Batch & Left-Padding Parity in `desk_train.py` / `desk_policy.py`
- **Problem observed:** On A100, `Qwen3.5-4B` (`bfloat16`, hybrid Gated DeltaNet) drifted by `0.12` nats on reward steps 1 and 8 and **`0.498` nats** by steps 9–15 between `desk_collect.play` and `desk_train.update` on identical weights, tripping `CONSISTENCY_TOL = 0.25`. Root cause: `desk_collect.play` and `desk_train.update` group views into different micro-batch compositions with different left-padding lengths, shifting real tokens across Gated DeltaNet's 64-token chunk boundaries (where `beta=sigmoid(0)=0.5` and `g!=0` at padded positions) and altering BF16 reduction order.
- **Concrete change:**
  1. **Pad to a fixed sequence length or bucket identically** across rollout and update (or better: **preserve the exact rollout micro-batch groupings during update** — store the rollout batch index on each `Step` and replay those exact micro-batches during gradient accumulation instead of concatenating reversed episodes and re-slicing!).
  2. **Check `eval` parity too:** Run a quick single-item (`micro=1`) vs batched (`micro=8`) logit parity check on `desk_eval.py` so reported dev/test scores match live single-turn inference (`03-efficiency.md`).
  3. **Log KL / max-abs-diff diagnostics separately from staleness:** Guard true policy staleness strictly via `behavior` revision + exact legal-mask equality, and keep a tight numerical tolerance once rollout and update share identical micro-batch tensors (with identical tensors, divergence should drop from `~0.50` to `< 0.01`).
  4. **Checkpoint frequency in smoke mode:** Also save checkpoint at `step % 8 == 0` when `smoke=True` so partial smoke telemetry is never lost.

### 2. Fix CPU Ranker Feature Aliasing & Unseen Denied-Command Safety (`training/rank_train.py`)
- **Problem observed:**
  - Every false action on `dev` (13/13) and `challenge` (6/6) occurred on absent targets (`target_present=False`) because the 14-feature vector makes cross-terms (`parent_overlap=1, prev_name=1`) identical to `other` follow-ups and prior targets (`prev_name=1, prev_parent=1`) identical to `same` follow-ups.
  - Because `DENIED_PHRASES` only matches 3 literal strings, unseen Mistral cancellations/bulk-deletes bypassed `op:handoff` and caused `C_corrected` to edit the previous field on **50/60 denied commands**.
- **Concrete change (bump to `ARTIFACT_VERSION = 3`):**
  1. **Add set-level & utterance-context features** to `FEATURE_ORDER`:
     - `both_overlap` (`name_overlap == 1 and parent_overlap == 1`)
     - `any_both_overlap` (whether any candidate matches both name & section)
     - `missed_explicit_name` / `missed_explicit_parent` (another candidate's field or section appears in the instruction while this candidate does not — separates `other`/`next`/`direct` from `same` and cross-terms!)
     - `dup_requested_in_obs` (a candidate matching the utterance has `unique == 0`)
     - `has_denied_cue` and `has_anaphora_cue` (so `op:handoff` and `op:clarify` get direct lexical signal, not just a 3-string substring check)
  2. **Replace the 3-string `DENIED_PHRASES` list** with a broader cancellation / negation / destructive-bulk guard tested against `mistral-paraphrase-stress-v1.json`, and ensure **never** falling back to a `prev`-only edit when an utterance contains no anaphora cue or contains a denied cue.
  3. **Drop `focused` and `elapsed` noise features (or increase L2 regularization to `1e-3`)** and **use LR decay** if retaining the MLP — otherwise **keep the linear model (`B_linear` / `C_corrected`) as the sole CPU candidate**, since the MLP showed high multi-seed variance (`0.556–0.736`) with no upside.
  4. **Lower calibration `target_far` from `0.05` to `≤ 0.01`** once the aliasing features are added, and evaluate on `dev`, `challenge`, and `mistral-paraphrase-stress-v1.json` (still keeping `Journal` sealed until final selection).

---

## P1 High-Leverage Improvements (Before Full GPU Run)

### 3. Align the GPU Trainer with `docs/strategy/04-training.md` Before Buying a Full Run
As noted in `07-implementation-review.md`, `desk_train.py` still trains the **legacy ten-letter control** with the old simulator rewards and failure deque. Before spending a full 192-step GPU run:
- **Decision needed:** Decide whether the next full GPU run is (a) a **revised-simulator legacy control** (to establish a clean post-`blocked`-fix reference on `desk-turns/v1` / `desk-letters/10`), OR (b) the **new reward v1 + stratified replay + duplicate-heavy curriculum** from `04-training.md` Sections 3–4.
- **Address duplicate-handoff failure directly:** Both the archived L4 run (`0/10` test duplicate handoffs) and the A100 warm-8 eval (seed 7 `ambiguous_click` on duplicate `Close window`) fail on duplicates. If running the control first, explicitly log per-fault (`clean`, `late`, `blocked`, `duplicate`, `move`, `cancel`) counts in `metrics.json` (not just `by_task`) so duplicate handoff progress is directly visible.
- **Implement Proposed Reward v1 (`04-training.md` §3) as a toggleable ablation arm** (`--reward-v1`) alongside the control: potential-based shaping `r = terminal + 0.5*(0.96*Phi(next) - Phi(now)) - 0.01*ticks` with `terminal ∈ {+1, -1, -2, -4}` computed from `desk_score` snapshots rather than `env.step` rewards, plus per-episode return averaging (`04-training.md` §4 "Control details").
- **Upgrade replay pool (`desk_replay.py`):** Compare the current failure deque against unique, capped failure strata that **retire solved seeds after clean retests** (`04-training.md` §4 "Replay change") so the pool doesn't overfit repeated `duplicate` seeds.
- **Spot-review and version `turns-gap-v2-candidate.json`:** Review the 177 Mistral-generated negation/retraction/ASR utterances before merging into a versioned `turns-v2.json` (keep `turns.json` intact for the control comparison!).

### 4. Expand Smoke Dev Set & Fix Kernel Fallback / Transfer Overhead
- **Increase smoke `dev_size` from `8` to `32`:** Seeds `0..7` had zero `blocked` cases and missed 4 of 8 task families (`browser`, `click`, `correct`, `draft`). 32 seeds on A100 take only ~10 extra seconds and cover all families and faults.
- **Test installing prebuilt `causal_conv1d` / `flash-linear-attention` wheels (or verify speedup):** The A100 smoke run fell back to reference PyTorch for both Qwen3.5 kernels. Installing compatible wheels on Colab could cut the projected ~12.5 min A100 full run even further — benchmark in the next smoke run first (never change kernels without parity checks, per `03-efficiency.md`).
- **Make `desk_worker.py` failure exit code propagate cleanly:** Even though `desk_colab.py` caught the failure via `report["complete"]`, ensure `desk_colab.py` always prints the last lines of `train.log` on incomplete runs so diagnosis is immediate.

---

## Recommended Next Sequence

1. **Patch CPU ranker (`rank_train.py` v3)** with set-level/utterance features + expanded denied guard → re-run `training.rank_train` + Mistral stress eval → verify `FAR ≤ 0.01` and `denied` edits = `0/60` across 3 seeds.
2. **Patch `desk_train.py` micro-batch parity** (replay rollout micro-batch groupings during update + `smoke` `dev_size=32` + per-fault eval summary) → verify unit tests pass.
3. **Re-run Colab GPU smoke test (`desk_colab --smoke --start`)** → confirm `complete=True`, `max_divergence < 0.01`, and compare `warm_dev` vs `reward_dev` across all fault types.
4. **Only after step 3 passes cleanly**, launch the full Colab A100 training run (projected ~12–15 min compute) and then evaluate the sealed `Journal` partition once for finalist selection.
