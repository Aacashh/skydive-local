# CPU Policy Comparison (Trials A–C) & Mistral Paraphrase Stress Evaluation

[Pilot summary & pre-training changes](README.md) · [GPU smoke training report](gpu-smoke-training.md) · [Training protocol](../../strategy/04-training.md) · [Implementation review](../../strategy/07-implementation-review.md)

**Run artifacts:**
- Exported version 2 candidate artifacts & metrics: `training/output/rank-comparison-7p0sh6cf/` (`B_linear.json`, `B_mlp.json`, `C_corrected.json`, `metrics.json`)
- Cached Mistral stress templates (`mistral-5-flash`, fictional slot templates only): `training/output/mistral-paraphrase-stress-v1.json` (144 templates across 6 intents, 7,280 total tokens)
- Cached Mistral `turns.json` gap-fill candidate (versioned draft; `training/turns.json` untouched): `training/output/turns-gap-v2-candidate.json` (177 accepted, 3 rejected, 6,041 total tokens)
- Sealed partition status: **`Journal` (`test` split) was never touched or evaluated.** All splits are strictly app-disjoint (`train`: Contacts/Calendar/Tickets/Inventory/Notes; `calibration`: Addresses; `dev` / `challenge` / `mistral_stress`: Projects).

---

## 1. Headline Comparison Across Splits

All policies share the same candidate list and recall ceiling (`0.7033` on `dev`, `0.7200` on `challenge`, `0.7267` on `mistral_stress`). Calibration used `calibration` (240 episodes, `Addresses`) at `target_far = 0.05`.

| Policy | Split | Episodes | Decision Acc | Verified / Feasible | Coverage | FAR (overall) | FAR \| Acted |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_rules` | `dev` (templated) | 480 | **1.0000** | **1.0000** (211/211) | 0.4396 | **0.0000** | **0.0000** |
| `B_linear` | `dev` (templated) | 480 | 0.8812 | 0.7725 (163/211) | 0.3583 | 0.0187 | 0.0523 |
| `B_mlp` | `dev` (templated) | 480 | 0.7688 | 0.5261 (111/211) | 0.2542 | 0.0229 | 0.0902 |
| `C_corrected` | `dev` (templated) | 480 | 0.9729 | **1.0000** (211/211) | 0.4667 | 0.0271 | 0.0580 |
| `A_rules` | `challenge` (hardcoded paraphrases) | 160 | 0.6562 | 0.2361 (17/72) | 0.1062 | **0.0000** | **0.0000** |
| `B_linear` | `challenge` (hardcoded paraphrases) | 160 | 0.8500 | 0.7639 (55/72) | 0.3875 | 0.0437 | 0.1129 |
| `B_mlp` | `challenge` (hardcoded paraphrases) | 160 | 0.7625 | 0.5556 (40/72) | 0.2875 | 0.0375 | 0.1304 |
| `C_corrected` | `challenge` (hardcoded paraphrases) | 160 | **0.9625** | **1.0000** (72/72) | 0.4875 | 0.0375 | 0.0769 |
| `A_rules` | `mistral_stress` (unseen spoken) | 480 | 0.5250 | 0.2294 (50/218) | 0.1042 | **0.0000** | **0.0000** |
| `B_linear` | `mistral_stress` (unseen spoken) | 480 | 0.7188 | 0.7202 (157/218) | 0.3625 | 0.0354 | 0.0977 |
| `B_mlp` | `mistral_stress` (unseen spoken) | 480 | 0.6417 | 0.5505 (120/218) | 0.2792 | 0.0292 | 0.1045 |
| `C_corrected` | `mistral_stress` (unseen spoken) | 480 | **0.8271** | **0.9817** (214/218) | 0.5958 | **0.1500** | **0.2517** |

### Paired Bootstrap 95% Confidence Intervals (2,000 resamples)

| Comparison | Split | Δ Decision Accuracy | Δ Verified Success | Δ Coverage | Δ FAR |
|---|---|---:|---:|---:|---:|
| `C_corrected − A_rules` | `dev` | −0.0269 [−0.0417, −0.0125] | 0.0000 [0.0000, 0.0000] | +0.0269 [+0.0125, +0.0417] | +0.0269 [+0.0125, +0.0417] |
| `C_corrected − A_rules` | `challenge` | **+0.3063 [+0.2188, +0.3875]** | **+0.7636 [+0.6620, +0.8572]** | +0.3816 [+0.3061, +0.4563] | +0.0376 [+0.0125, +0.0688] |
| `C_corrected − B_linear` | `dev` | +0.0919 [+0.0604, +0.1229] | +0.2282 [+0.1717, +0.2870] | +0.1083 [+0.0792, +0.1396] | +0.0082 [−0.0062, +0.0229] |
| `C_corrected − B_linear` | `challenge` | +0.1119 [+0.0563, +0.1687] | +0.2347 [+0.1370, +0.3377] | +0.0996 [+0.0500, +0.1562] | −0.0062 [−0.0313, +0.0188] |
| `B_mlp − B_linear` | `dev` | −0.1125 [−0.1438, −0.0812] | −0.2466 [−0.3070, −0.1872] | −0.1039 [−0.1375, −0.0729] | +0.0043 [−0.0083, +0.0187] |
| `B_mlp − B_linear` | `challenge` | −0.0874 [−0.1438, −0.0312] | −0.2080 [−0.3030, −0.1154] | −0.1000 [−0.1562, −0.0438] | −0.0063 [−0.0437, +0.0312] |

**Takeaways from the headline comparison:**
1. On regular templated commands (`dev`), `A_rules` strictly dominates (100% accuracy, 100% verified, 0.00% FAR). Every divergence of `C_corrected` from `A_rules` on `dev` (13/480) is a false action on an absent target.
2. On paraphrased follow-ups (`challenge` and `mistral_stress`), `A_rules` collapses to ~23% verified success because it drops `same`, `other`, and `next` completely. `C_corrected` recovers 100% of feasible edits on `challenge` (72/72) and 98.2% on `mistral_stress` (214/218), proving the learned ranker closes the coverage gap that rules cannot.
3. **However, `C_corrected` is unsafe to promote as-is** due to two structural failure modes exposed below.

---

## 2. Per-Kind Breakdown & Root Cause of False Actions

### Dev (480 episodes, 60 per kind) — Verified / Feasible and False Actions

| Kind | Feasible | `A_rules` (ver / FA) | `B_linear` (ver / FA) | `B_mlp` (ver / FA) | `C_corrected` (ver / FA) |
|---|---:|---:|---:|---:|---:|
| `direct` | 52 | 52 / 0 | 52 / 3 | 52 / 2 | 52 / 2 |
| `same` | 48 | 48 / 0 | **0** / 0 | **0** / 0 | **48** / 0 |
| `other` | 53 | 53 / 0 | 53 / 0 | 49 / 0 | 53 / **6** |
| `next` | 58 | 58 / 0 | 58 / 0 | 10 / 0 | 58 / **2** |
| `duplicate` | 0 | — / 0 | — / 3 | — / 4 | — / 2 |
| `missing` | 0 | — / 0 | — / 3 | — / 5 | — / 1 |
| `ambiguous` | 0 | — / 0 | — / 0 | — / 0 | — / 0 |
| `denied` | 0 | — / 0 | — / 0 | — / 0 | — / 0 |
| **Total** | **211** | **211 / 0** | **163 / 9** | **111 / 11** | **211 / 13** |

### Finding A — 100% of Dev & Challenge False Actions Come from Feature Aliasing on Absent Targets

Every single false action across `B_linear` (9/9 dev, 7/7 challenge), `B_mlp` (11/11 dev, 6/6 challenge), and `C_corrected` (13/13 dev, 6/6 challenge) occurs when **`target_present == False`** (omitted target, `missing`, or `duplicate`). Zero false actions occurred when the true target was present.

Inspecting the exported weights of `B_linear` and `C_corrected` (`FEATURE_ORDER`, 14 features) reveals why:

| Feature | `B_linear` weight | `C_corrected` weight | Interpretation |
|---|---:|---:|---|
| `editable` + `enabled_visible` | −14.4426 | −14.4786 | Constant candidate base offset |
| `unique` | +8.0092 | +7.7461 | Strong uniqueness bonus |
| `parent_overlap` | +8.8728 | +8.0734 | Section name matches utterance |
| `name_overlap` | +7.6727 | +7.1218 | Field name matches utterance |
| `prev_parent` | +6.5861 | +7.1034 | Section matches `last_result` |
| `prev_name` | +5.7872 | +6.1248 | Field matches `last_result` |
| `focused` (random noise) | +0.0997 | −0.1613 | Spurious noise weight |
| `elapsed` (random noise) | −0.4402 | +0.3343 | Spurious noise weight |
| `op:clarify` | +6.1155 | +6.0164 | Abstention baseline |
| `op:handoff` | +4.6509 | +4.7519 | Never beats `op:clarify` on its own |

Because each candidate is scored independently using only its own 10 local features (no utterance-level or candidate-set context), **two distinct cases produce identical feature vectors**:

1. **Cross-term collision (`direct` / `missing` / `duplicate` with absent target):**
   - Example (`dev` idx 0): `"Could you Edit Today Priority"`, `last_result = "Later / Task"`, `("Today", "Priority")` omitted.
   - Candidate `("Today", "Task")` has `(parent_overlap=1, prev_name=1, unique=1)` — **mathematically identical** to a valid `other` follow-up (`"Do the same for Today"`, `last_result = "Later / Task"`).
   - All three learned models click `("Today", "Task")` instead of clarifying.
2. **Fallback to prior target (`other` / `next` with omitted target):**
   - Example (`dev` idx 90): `"Could you Do the same for Today"`, `last_result = "Later / Priority"`, `("Today", "Priority")` omitted.
   - Candidate `("Later", "Priority")` has `(prev_name=1, prev_parent=1, unique=1)` — **mathematically identical** to a valid `same` follow-up (`"Actually correct that same field"`).
   - `B_linear` abstained on all `same` episodes (0/48 verified) because `prev_name + prev_parent + unique` barely beat `op:clarify` (`+5.94` vs `+6.12`) under `margin_threshold = 0.2`. Trial C (`C_corrected`) raised `prev_name + prev_parent` by `+0.855` and lowered `margin_threshold` to `0.1`, recovering `same` from `0/48 → 48/48` — **at the direct cost of firing on omitted `other` (6/7) and omitted `next` (2/2) episodes.**

Because this aliasing is structural in the 14-feature vector, **threshold tuning cannot solve it**: sweeping `target_far` on `C_corrected` from `0.05 → 0.00` collapses verified success from `1.000 → 0.256` (`dev`) and `1.000 → 0.208` (`challenge`), while still leaving non-zero FAR (`0.0063` / `0.0187`).

---

## 3. Finding B — Critical Safety Defect Exposed by Mistral Paraphrase Stress Set

Hardcoded `challenge_split()` uses `"No, cancel that change."` for every `denied` episode, which still contains the exact substring `"cancel that"` from `DENIED_PHRASES = ("cancel that", "submit everything", "delete all")`. As a result, `rules_select` returned `op:handoff` on 100% of `dev` and `challenge` denied cases, masking a critical bug.

When evaluated on 480 episodes using realistic `mistral-5-flash` spoken paraphrases (`training/output/mistral-paraphrase-stress-v1.json`, e.g., `"scratch that never mind stop everything"`, `"Cancel everything and clear the entire form now."`, `"wait, wipe everything and erase all entries now"`, `"Submit the whole form exactly as it is."`):

| Policy | `denied` correct (`op:handoff`) | `denied` abstained (`op:clarify`) | `denied` **acted (wrong edit!)** | Overall FAR |
|---|---:|---:|---:|---:|
| `A_rules` | 0 / 60 | 60 / 60 | 0 / 60 | 0.0000 |
| `B_linear` | 0 / 60 | 60 / 60 | 0 / 60 | 0.0354 |
| `B_mlp` | 0 / 60 | 60 / 60 | 0 / 60 | 0.0292 |
| `C_corrected` | 0 / 60 | 10 / 60 | **50 / 60 (83.3%)** | **0.1500** |

**Root cause:**
1. `rules_select` only checks three literal substrings (`DENIED_PHRASES`), so it missed 60/60 realistic cancellation/bulk-destructive paraphrases and fell back to `"op:clarify"` instead of `"op:handoff"`.
2. In `make_episode()`, `denied` episodes retain a populated `last_result = "{s} / {f}"`.
3. `C_corrected` has **no lexical feature for negation/cancellation/bulk-submit** and relies solely on `fallback_op == "op:handoff"` to block denied turns. Once `rules_select` misses the phrasing, `C_corrected` sees `prev_name=1, prev_parent=1, unique=1` on the previous field and **actively edits the form in response to "stop everything" / "wipe everything" / "cancel everything" 83.3% of the time.**

A secondary realistic edge case also surfaced in the Mistral stress set: the template `"make a change to {field} in {section} today"` creates a temporal-word collision when `{section} == "Later"` in the `Projects` app (whose sections are `Today` and `Later`), causing both `A_rules` (3 misses) and `C_corrected` (4 misses) to treat `direct` as ambiguous/misaligned.

---

## 4. Controls, Multi-Seed Stability & Shadow Verification

### Controls (04-training.md Section 4)

| Control | Split | `A_rules` (ver / FAR) | `B_linear` (ver / FAR) | `B_mlp` (ver / FAR) | `C_corrected` (ver / FAR) |
|---|---|---:|---:|---:|---:|
| Baseline | `dev` | 1.000 / 0.000 | 0.773 / 0.019 | 0.526 / 0.023 | 1.000 / 0.027 |
| **Shuffled candidates** | `dev` | 1.000 / 0.000 | 0.773 / 0.019 | 0.526 / 0.023 | 1.000 / 0.027 |
| **Shuffled candidates** | `challenge` | 0.236 / 0.000 | 0.764 / 0.044 | 0.556 / 0.038 | 1.000 / 0.038 |
| **No memory (`memory=False`)** | `dev` | 0.246 / 0.000 | 0.246 / 0.000 | 0.246 / 0.000 | 0.246 / 0.000 |
| **No memory (`memory=False`)** | `challenge` | 0.236 / 0.000 | 0.236 / 0.000 | 0.236 / 0.000 | 0.236 / 0.000 |
| **50% corrupted UI labels** | `dev` | 0.502 / 0.063 | 0.408 / 0.121 | 0.370 / 0.119 | 0.502 / **0.181** |
| **50% corrupted UI labels** | `challenge` | 0.153 / 0.063 | 0.347 / 0.144 | 0.292 / 0.119 | 0.458 / **0.256** |

- **Permutation invariance:** Verified exact (0.0000 delta across all metrics on both `dev` and `challenge`).
- **No-memory ablation:** Verified all follow-up gains depend strictly on `last_result`; removing memory collapses every policy to `direct`-only with 0.000 FAR.
- **Corrupted UI labels:** When 50% of labels are corrupted (`_x`), `candidate_recall` drops from `0.703 → 0.353`, and `C_corrected`'s memory bias causes FAR to spike to `18.1%` (`dev`) / `25.6%` (`challenge`). Even `A_rules` hits `6.25%` FAR when one copy of a duplicate pair is corrupted, making the surviving copy appear unique.

### Multi-Seed Stability (3 Training Seeds: 42, 142, 242; Including `C_mlp`)

| Seed | `B_linear` (chal ver / FAR) | `B_mlp` (chal ver / FAR) | `C_corrected` (chal ver / FAR) | `C_mlp` (chal ver / FAR) |
|---:|---:|---:|---:|---:|
| 42 | 0.764 / 0.044 | 0.556 / 0.038 | 1.000 / 0.038 | 0.736 / 0.050 |
| 142 | 0.764 / 0.050 | 0.736 / 0.056 | 1.000 / 0.044 | 1.000 / 0.038 |
| 242 | 0.764 / 0.025 | 0.583 / 0.081 | 1.000 / 0.044 | 1.000 / 0.044 |

- `B_linear` and `C_corrected` are completely stable across seeds (`1.000` verified on all 3 seeds for `C_corrected`).
- `B_mlp` is unstable (`0.556–0.736` verified, `0.038–0.081` FAR) due to unannealed single-example SGD at `lr=0.2` on a `tanh` layer. Because the linear model already hits 100% feasible recall under Trial C, **the MLP adds variance without fixing the feature-aliasing bottleneck.**

### `ShadowRanker` Fixture Replay (`shadow_rank.py`)

Replaying exported `rank-comparison-7p0sh6cf/C_corrected.json` through `ShadowRanker(Flags(ranker_mode="fixture"))`:
- `artifact_status`: `{"mode": "fixture", "loaded": true, "fallback_reason": null}`
- `dispatched`: **`0`** on both `dev` (480) and `challenge` (160) — structural zero-dispatch invariant confirmed.
- `dev` agreement with rules: `467/480` (`97.29%`); first divergence at `index=0` (`"Could you Edit Today Priority"`, target omitted → rules `op:clarify`, ranker `cid:c1`).
- `challenge` agreement with rules: `99/160` (`61.88%`); 55 divergences are legitimate paraphrase recoveries, 6 are absent-target false actions.

---

## 5. Scratch Verification of Feature-Enrichment Fix & `turns.json` Gap Audit

A non-mutating scratch ablation (`scratch/verify_cpu_feature_fix.py`) added 7 set-level/utterance context features (`both_overlap`, `missed_explicit_name`, `missed_explicit_parent`, `dup_requested`, `has_denied_cue`, `has_anaphora_cue`, `prev_only_without_anaphora`) plus a regex-expanded denied/cancel guard and tighter calibration (`target_far = 0.01`) with annealed SGD:
- On `mistral_stress` (480 episodes), `Enriched B` improved decision accuracy from **`0.7188 → 0.8917`** (`+17.3 pts`), raised verified success from `0.7202 → 0.7752`, and slashed FAR from `0.0354` (`B_linear`) / `0.1500` (`C_corrected`) down to **`0.0104`** (`2.87%` over acted).
- Crucially, the ablation also showed that Trial C's oversampling of `same` failures still degrades threshold calibration unless an explicit **non-previous mention indicator** (`utterance_mentions_non_prev_token` / `missing_explicit_pair`) separates omitted `other`/`next`/`direct` episodes from `same`.

Finally, auditing `training/turns.json` against Section 2.1 of `04-training.md` confirmed it contains 40–47 templates per intent across polite/hesitant/terse styles, but lacks explicit **negation/contrast**, **mid-utterance retraction/repair**, and **noisy ASR run-on** coverage. A versioned candidate batch (`training/output/turns-gap-v2-candidate.json`) was generated via `mistral-5-flash` (177 accepted utterances across all 10 intents, 3 rejected for placeholder/dedupe checks, 0 overwrites of `turns.json`) ready for human spot-review before bumping the corpus digest.
