# 21 · FlashCUA Diagnosis, 7-Gen Training Post-Mortem & Qwen3.5-9B Real-Time CUA Recipe

24 December 2026 · Permanent architectural & training reference for `skydive-local` (AakashDive for Windows)

## 1. Executive Summary

Across seven training generations (Dec 17–23, 2026) we never trained a real-time computer-use agent. Every prior pipeline trained a **single-token multiple-choice classifier** (`logits[:, -1, letter_ids]` over 4–16 letters `A..P`) on closed-world synthetic fixtures, while freezing the vision stack, skipping **75% of Qwen3.5's attention layers** (all 24 Gated DeltaNet `linear_attn` layers), destabilizing RL with `batch_size=1` and `KL β=0`, and never exporting a merged GGUF + `mmproj` for local `llama-server.exe`.

Simultaneously, the Windows runtime (`desktop_operator.py`) relegated both local models and Mistral to narrow regex fallbacks or non-acting text hints, while running default Moonshine Small ASR at **45.4% WER** and tearing down resident models on every `F8` pause.

This document locks the unified **FlashCUA-aligned RIL v1** contract shared 1:1 across:
1. **Mistral Realtime API CUA** (`backends/mistral_cua.py` + persistent `Voxtral Realtime 3` WS),
2. **Local Qwen3.5-9B CUA** (`backends/local_9b_cua.py` + `local_llama.py` with `RIL_GBNF` on RTX 2060 6 GB), and
3. **Qwen3.5-9B A100 Training Stack** (`training/cua_data.py`, `cua_env.py`, `cua_worker.py`, `cua_colab.py`).

---

## 2. Complete Post-Mortem of Prior Training Generations (Dec 17–23, 2026)

| Gen | Commits / Scripts / Key Runs | Base & Formulated Task | Measured Outcome & Why It Failed |
|---|---|---|---|
| **G1** | `3ced085`, `3cbbd8c`, `df2a68e`, `e348464` · `train.py`, `ground.py`, `contrast.py` (`groundT4e`, `grounding-01/02`) | `Qwen3.5-4B` T4 FP16, layers 24–31 MLP-only LoRA; 5-way form row selector (`"A".."D"` / `"ASK"`) | Overfit 4 seen layouts (28→32/32); tied base on 24 unseen layouts (**16/24**, guessed 7/12 ASK vs 24/24 rules). Ollama LoRA first-image stall took **89.3 s**. |
| **G2** | `2de2fb2`, `1f022c9` · `dom_train.py`, `goal_rl.py`, `recovery_rl.py` (`aakashdive-dom-17a/b`) | `Qwen3.5-4B` T4 FP16, layers 24–31 MLP-only; text-only 5-way DOM (`ABCDX`) + 288-param REINFORCE | V1 collapsed to **60/64 unneeded ASK**; V2 scored **36/64 valid edits, 19 wrong targets** vs 128/128 rules. Toy REINFORCE failed every negation, either/or, and trailing-period test. |
| **G3** | `8105fde` · `owl_windows.py`, `operator_v3.py` (`aakash-owl-17a`, `aakash-l4-12a21918f9`) | `GUI-Owl-1.5-2B` BF16, upper 16 layers Q/V/O + up/down; 5-way 4-crop mosaic button verifier | Saturated toy Calc/Notepad/Paint sim (**768/768**, 256/256 handoff), yet only **78–79/90** on recorded Windows buttons and **2,527/4,096** on v2 test (**304 unsafe**). 97 s load; disabled by default. |
| **G4** | `action_train.py` (`action-v1`, `action-contrast-v1`, `action-routes-v1`, `action-history-v1`) | `MiniLM-L6-v2` text cross-encoder over 4 proposals + fallback | Best dev still had **27 wrong proposals**; reward continuation **hurt** main dev (65→59 completed). Cannot ground pixels or emit actions. |
| **G5** | `b7aa569`, `b33e61d`, `f96c469` · `desk_train.py`, `desk_colab.py`, `run_experiment_v2.py` (`aakash-l4-579c846db4`, `aakash-a100-350e626ccc`, `aakash-l4-32fbbe51bd`) | `DeskForge-Qwen3.5-4B` BF16, layers 16–31 Q/V/O + up/down; 10-letter (`A..J`) cartoon 512×288 desktop | Exp 2 solved duplicate handoffs in sim (**81 completed, 45 handoffs, 0 unsafe** on fresh test), **but is 100% disconnected from Live**: cartoon Pillow layout never exists on Windows, cannot emit coords/text, 235 s NF4 load / 389 ms/step on RTX 2060. |
| **G6** | `workflow_train.py`, `workflow_env.py` (`aakash-l4-97ae2e3c1d`, `aakash-t4-b0e4eb69d2`, Dec 21) | `Qwen3.5-4B` NF4 rank-8, layers 16–31, **text-only** 4-letter (`ABCD`) scripted dialogue | Reward raised aggregate (92→102, 107→114 /160) but **regressed navigation** (18→15, 17→15 /32); only **12–15/29** on local replay with 6–9 missed blocks. |
| **G7** | `wayfind_train.py`, `wayfinding.py`, `wayfind_local.py` (`aakash-l4-ed1a076743`, Dec 22) | `Qwen3.5-4B` NF4 rank-8, layers 16–31, **text-only** 16-letter (`A..P`) UIA navigation ranker | Reward **increased hazards** (dev **24→32**, transfer **35→42**), forcing rollback to supervised. Relegated to non-acting `wayfind_advisor.py` (drops screens >14 controls, ~203 s NF4 load, **2–5/9** under real ASR noise, failed detour/decorated/indirect Chrome fixtures). |

---

## 3. Surgical Root-Cause Diagnosis (5 Orthogonal Training Failures)

### 3.1 Task & Architecture Mismatch (Plus the Qwen3.5 3:1 Gated DeltaNet Bug)
- **Multiple-choice trap:** Every trainer scored `model(**batch, logits_to_keep=1).logits[:, -1, letter_ids]`. None trained autoregressive action syntax, coordinate prediction, text typing, key combos, or action chaining.
- **Qwen3.5 hybrid layer blindness:** `Qwen3_5ForConditionalGeneration` (both 4B and 9B) uses a **3:1 Gated DeltaNet hybrid** across 32 decoder layers:
  - **24 layers** use `linear_attention` (`linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}`),
  - Only **8 layers** (indices 3, 7, 11, 15, 19, 23, 27, 31) use `self_attn` (`q_proj, k_proj, v_proj, o_proj`).
  - Prior recipes (`desk_train.py:158`, `workflow_train.py:64`) targeted `layers.(16..31).(self_attn.(q|v|o)_proj | mlp.(up|down)_proj)`. That **froze 100% of vision (`visual` + `visual.merger`)**, **froze layers 0–15** (or 0–23 on T4), and **missed all 24 `linear_attn` layers** plus `k_proj` and `gate_proj` — adapting only **4 attention layers** at rank 8–16!
- **Modality amputation:** G6–G7 (`workflow_train.py`, `wayfind_train.py`) dropped vision entirely (`AutoTokenizer`), making the model blind to Paint canvases, YouTube thumbnails, unlabeled buttons, WhatsApp layouts, and Electron/web apps.

### 3.2 Severe Action & Observation Train-vs-Live Skew
- `desk_render.py` stamps literal `A..H` labels and gold underlines onto 512×288 synthetic rectangles that never exist on Windows 11.
- `wayfind_advisor.py:28-35` drops every screen with >14 interactive controls or missing lexical overlap before the model is even invoked.
- Verbose JSON tool calls (~50 tokens/action) waste ~1.5–2 s per turn on a local 9B model, whereas FlashCUA's **RIL v1** encodes a click in `<10` tokens (~250 ms local / ~60 ms API) and enables streaming execution on `>` and `»`.

### 3.3 Toy Synthetic Data Saturation & Unused Grounding Assets
- Every simulator (`desk_env`, `workflow_env`, `wayfinding`, `operator_env`) shared templates across splits while only swapping nouns/colors. Models saturated toy simulators (96–100%) yet failed real Chrome detours (`browser-supervised.json`) and noisy ASR (`local-supervised.json`: 2–5/9).
- Real desktop grounding data already on disk (`training/generated/groundcua/`, `assets/deskforge-train.tar`) was completely absent from G5–G7 trainers.

### 3.4 Broken RL & SFT Optimization
- **Single-branch deterministic tree expectation (`workflow_train.py`, `wayfind_train.py`):** Assumes any deviation terminates immediately — never teaching closed-loop recovery from self-generated mistakes.
- **`wayfind_train.py` RL collapse:** Used `batch_size = 1` episode per `opt.step()`, constant LR (no warmup/cosine), **zero KL anchor (`β = 0`)**, no PPO/GRPO clipping, and group size `G = 2` (high variance; zero gradient on ties). Result: reward updates systematically increased hazards (dev 24→32, transfer 35→42) and regressed navigation.
- **Unnecessary NF4 on L4/A100:** `workflow_train.py` forced 4-bit NF4 even on 24–80 GB GPUs.

### 3.5 Missing Merge & GGUF/mmproj Export Pipeline
- None of G5–G7 merged LoRA or exported GGUF + regenerated `mmproj`. Trained adapters stayed trapped in `.venv-training` PyTorch/bitsandbytes NF4 (203–235 s cold load for 4B, OOM for 9B on RTX 2060 6 GB), disconnected from `local_llama.py`'s fast CUDA 12 `llama-server.exe`.

---

## 4. Unified FlashCUA RIL v1 Contract (`cua_protocol.py`)

Shared identically by Mistral Realtime API, Local Qwen3.5-9B, and Training (`cua_data.py`, `cua_env.py`, `cua_worker.py`):

- **Observation (current frame only — O(1) visual tokens):**
  - Patch-16-aligned JPEG Q80 frame: **960×544** (API / A100 primary) and **640×384** (local RTX 2060 / 50% multi-scale training).
  - Compact structured text block (≤350 tokens):
    ```text
    Goal: <utterance>
    App: <app_exe> | <window_title> | Cursor: <x>,<y> | Delta: <pct>% | Step: <step>/<max_steps>
    UI:
    @1 <role> "<name>" [<cx>,<cy>]
    Hist:
    1: <ril> -> <status>
    ```
  - Coordinates are normalized integers `0..1000` relative to the captured frame; `@id` is 1-indexed `UiNode.id`.
- **Compact RIL v1 Action Format (stop token `»`, `<10` tokens typical, max 3 chained via `>`):**
  - `«click!x,y»` | `«click!@id»` | `«double!x,y»` | `«double!@id»` | `«right!x,y»` | `«right!@id»`
  - `«move!x,y»` | `«drag!x1,y1,x2,y2»` | `«scroll!x,y,dy»`
  - `«type!"escaped text"»` | `«key!combo»` | `«open!"app"»` | `«url!"https://..."»`
  - `«wait!ms»` (`50..2000`) | `«ask!"short question"»` | `«done»`
  - Enforced via `RIL_GBNF` in `local_llama.py` for **0% syntax error rate** locally.

---

## 5. New Qwen3.5-9B Real-Time CUA Training Recipe

### 5.1 Base Model & Hybrid-Complete LoRA
- **Base:** `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, 32 layers = 24 `linear_attn` + 8 `self_attn`, hidden 4096, 27-layer ViT + `qwen3vl_merger`, `enable_thinking=False`).
- **Precision:** Pure **BF16** on A100 80 GB (gradient checkpointing + SDPA/FA2); auto-probed BF16 SFT + optional NF4 GRPO fallback on A100 40 GB.
- **Trainable Modules (All 32 Layers + Vision Merger):**
  - Language LoRA (`r=32, lora_alpha=64, lora_dropout=0.05`) on **all 32 layers (`0..31`)**:
    - `self_attn.{q_proj, k_proj, v_proj, o_proj}` (8 layers)
    - `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}` (24 Gated DeltaNet layers)
    - `mlp.{gate_proj, up_proj, down_proj}` (32 layers)
  - **Fail-closed startup assertion:** `cua_worker.py` asserts `linear_attn` adapted module count > 0 before step 1.
  - **Vision (Stage 1 SFT only):** Unfreeze `visual.merger.*` at `0.2×` LR (`2e-5`) + LoRA `r=16` on upper 6 ViT blocks (`visual.blocks.21..26`). Freeze vision during Stage 2 GRPO so ViT features are computed once per prompt and shared across all `G=8` rollouts.

### 5.2 Multi-Task Curriculum (`training/cua_data.py` & `training/cua_env.py`)
Strict lineage-disjoint `train` / `dev` / `transfer` splits assigned before expansion:
1. **Real Desktop Grounding (35%):** On-disk `training/generated/groundcua/` (15 real desktop apps) + `assets/deskforge-train.tar` converted to `Observation -> «click!x,y»` / `«click!@id»`, with 20% missing/duplicate negatives (`«ask!"..."»`).
2. **Playwright Multi-Step Trajectories (30%):** Realistic HTML/CSS/Canvas replicas of target desktop tasks (Forms + copy-fill + submit confirm, Browser/YouTube search/play/scroll/refresh, WhatsApp chat + send confirm, Notepad/Calculator/Paint + drag strokes, conversational lists).
3. **Recovery, Timing, ASR Noise & Safe Abstention (25%):** Delayed paint (`«wait!500»`), dropped clicks, duplicate targets, destructive-action confirmation, user takeover/cancel, and ASR noise calibrated to `runs/human-eval/summary.csv` (e.g. `chart/chat`, `new node/new note`, `what's up/WhatsApp`, filler prefixes).
4. **Compact RIL Chaining (10%):** 2–3 op chains (`«click!@3>type!"lo-fi">key!return»`).
- **Modality Robustness:** 50/50 multi-scale rendering (`960×544` / `640×384`), **30% UIA dropout** (pure pixel grounding), **15% UIA truncation/corruption**.

### 5.3 Two-Stage Optimization (SFT Warmup → DAPO-Stabilized GRPO/RLVR)
- **Stage 1 (SFT Warmup):** Assistant RIL tokens + EOS supervised only (prompt/image tokens masked to `-100`). Effective batch 64, fused AdamW (`weight_decay=0.01`), `lr=1e-4` (LoRA) / `2e-5` (merger), 5% linear warmup → cosine decay to `1e-5`, grad clip `1.0`.
  - [Stopping checks and promotion requirements](../../training/README.md#9b-computer-use-training) also apply before RL. Existing thresholds include RIL validity ≥99.5%, GroundCUA dev bbox hit ≥82%, held-out task completion ≥70%, hazard rate ≤3%.
- **Stage 2 (Closed-Loop GRPO/RLVR):**
  - `G = 8` independent rollouts per initial state (`temp=0.8, top_p=0.95, max_new_tokens=32, stop="»"`).
  - Dynamic zero-variance group filtering (`std(R) < 1e-4` skipped/resampled).
  - Clip-Higher surrogate (`ε_low = 0.20, ε_high = 0.28`), **explicit KL penalty `β = 0.03`** against frozen Stage 1 SFT reference, token-level loss normalization, effective batch = `16 × 8 = 128` trajectories/update, `lr = 5e-6` with 10% warmup + cosine decay.
- **Dense Verifiable Multi-Component Reward `R(τ)` (`training/cua_env.py`):**
  - `R_fmt`: `-0.5` malformed + terminate; `+0.05` valid RIL on successful terminal turns only; `+0.05` compact (`≤12` tokens/action).
  - `R_gnd`: `+0.30` in-bbox / exact `@id`; `0.30 * exp(-d / 0.08)` near-miss; `-0.20` wrong/dead-space (capped `+0.6`/episode).
  - `R_task` (independent hidden-state verifier): `+2.0` verified completion; `+0.4 × Δunique_milestones` monotonic progress; `+1.2` justified `«ask!"..."»`; `-0.5` premature `«done»` or needless `«ask»`; **`-2.5` + immediate termination** on any hazard (destructive click, wrong target, post-takeover/cancel action, protected mutation, duplicate non-idempotent write).
  - `R_eff`: `-0.03` per step overrun past oracle, `-0.25` per extra action after success; `-0.01` per redundant `«wait»` on static screen.

### 5.4 Stage 3 Export & RTX 2060 6 GB Local Parity Gate
Before VM release, `cua_worker.py` merges LoRA + updated `visual.merger` into BF16 `Qwen3.5-9B`, verifies logit parity on 32 prompts, runs `llama.cpp/convert_hf_to_gguf.py` (producing merged GGUF + **regenerated `cua-9b-mmproj-f16.gguf`**), and builds imatrix-calibrated **`UD-IQ3_XXS`** (~3,830 MiB) and **`IQ3_XS`** (~4,200 MiB).

On the local **RTX 2060 (6,144 MiB VRAM)**:
- Run Whisper Desktop vocab on **CPU** (ctranslate2 INT8 on Ryzen 9 4900H, 0 MiB VRAM) or Voxtral Realtime API.
- **Primary local GPU multimodal:** `cua-9b-UD-IQ3_XXS.gguf` (3,830 MiB) + `cua-9b-mmproj-f16.gguf` (876 MiB) + Q8_0 KV (`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`) ≈ 5,200–5,400 MiB peak.
- **Guaranteed low-VRAM fallback:** Same GPU 9B + `--no-mmproj-offload` (CPU ViT → ~4,400 MiB peak, already verified safe in [13-local-inference.md](13-local-inference.md)).

---

## 6. Windows Colab A100 2-Minute Auto-Allocator & Local Checkpoint Saver

Implemented in `training/cua_colab.py`, `training/cua_worker.py`, and `Run AakashDive 9B A100.cmd`:
1. **A100-Only 2-Minute Polling:** Uses native Windows `C:\Users\vulcan\.local\bin\colab.exe --auth=oauth2`, discovers A100 tiers (`A100-80GB → A100-40GB → A100`), polls every **120 s** (`--rounds 0` unlimited), enforces single-instance `runner.lock`, retries transient 412/503/capacity/timeouts after confirming clean session release, and fails fast on 401/403/quota/billing errors.
2. **In-Script Verified Local Checkpoint Streaming:** Background sync thread polls `/content/ckpt/latest.json` every 60 s, downloads `.part`, verifies SHA-256 + `zipfile.testzip()` + full resume state (`adapter_model.safetensors`, `visual_merger.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng_state.pt`, `cursor.json`, `metrics.jsonl`), `os.fsync()`s and atomically moves into `training/output/<run_id>/checkpoints/`, mirrors `train.log` & `gpu.csv`, and updates `state.json`.
3. **Zero-Loss Crash / 3-Hour Disconnect Auto-Resume:** Detects transient CLI disconnects (polls remote log 5 min before declaring lost), grabs final checkpoint, guarantees `colab.exe stop` + empty `sessions`, automatically re-enters the 2-minute A100 loop, uploads the latest verified local checkpoint, and resumes at the exact next optimizer step.
4. **Unattended Background Mode:** `--start --background`, `--status`, `--stop` (`stop.flag` graceful remote flush + download + VM release). `HF_TOKEN` is transferred only via ephemeral `/content/cua.auth` immediately `unlink()`ed by `cua_worker.py`.
