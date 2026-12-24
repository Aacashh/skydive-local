# Where visual inference time goes

19 December 2026 · [Strategy](README.md) · [Runtime experiments](05-inference.md)

**Keep both compression methods out of the next DeskForge run.** GUIPruner gets its largest encoder savings by shrinking old screenshots. KVCapsule saves repeated reads of cached vision states during generation. Our action selector has neither cost. First measure how often a visual decision is needed and how much it adds to the time from end of speech to verified effect.

## What actually runs

* [Desktop.view](../../training/desk_env.py) renders one 512 × 288 image. History is the last three receipts and the last result in text. The policy chooses among eight labeled targets, refresh and stop.
* [Training](../../training/desk_train.py) uses one forward pass per batch of decisions. It samples during rollouts, then recomputes scores for the update. [Local preview](../../training/desk_preview.py) uses a 4-bit NF4 base with FP16 compute and greedy selection. Both pass `use_cache=False` and `logits_to_keep=1`, then index ten vocabulary entries. Neither runs a multi-token decode loop. BF16 training throughput on L4 and batch-one Windows latency are separate measurements.
* The [Windows controller](../../README.md) has direct workflows and a separate optional GUI-Owl verifier. [Its earlier RTX 2060 replay](../results/windows/workflows-v3.md) measured 165/218 ms median/p95 per view and a 97 s cold load. Those numbers belong to the crop verifier. The DeskForge preview operates inside the recorded simulator.

### Local processor check

I ran the cached DeskForge processor on CPU using one current development observation. The table counts image placeholders and full prompt tokens after preprocessing. It gives no timing or accuracy estimate.

| Input sent to processor | Patch grid (time, height, width) | Image tokens | Total tokens |
|---|---|---:|---:|
| 512 × 288 | 1 × 18 × 32 | 144 | 222 |
| 448 × 252 | 1 × 16 × 28 | 112 | 190 |
| 384 × 216 | 1 × 14 × 24 | 84 | 162 |
| 320 × 180, 256 × 144 or 160 × 90 | 1 × 12 × 22 | 66 | 144 |

To reproduce, use Transformers 5.22.2, `AutoProcessor.from_pretrained("training/output/deskforge-base", local_files_only=True)` and `Desktop(0, "dev").view()` from the working tree. Resize the original PIL image separately to each size, follow the chat template in [Policy.select](../../training/desk_preview.py) and record `image_grid_thw`, `(input_ids == 248056).sum()` and `input_ids.shape[-1]` before moving anything to CUDA. Prompt length varies across examples.

The cached [DeskForge checkpoint](https://huggingface.co/docling-project/DeskForge-Qwen3.5-4B/tree/72337e2fe9e8489ee324c40ea16da49d14b480ff) uses 16-pixel patches, a 2 × 2 spatial merge and a 65,536-pixel minimum in its processor config. [Transformers smart_resize](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py) rounds the dimensions and scales small inputs back up. In this probe, pre-shrinking below 320 × 180 buys zero additional token savings. At 384 × 216 the total sequence shrinks by 27%, while a 14-pixel label is already down to about 10.5 pixels before processor rounding.

## GUIPruner — budget history separately from the current view

[Xu et al., §§4–5 and Appendices A–B](https://arxiv.org/html/2602.23235v1) evaluate two inference changes on GUI-tuned Qwen2-VL-2B and Qwen2.5-VL-7B. Their compression requires no extra training. Their underlying agents received two epochs of task-specific LoRA supervision.

1. **Temporal-Adaptive Resolution (TAR).** Given T historical frames with N tokens each, allocate a total of floor(T × N × λ). For lag k starting at 1, assign weight γ + (1 − γ)(T − k)/(T − 1). Normalize weights to split the budget, then bilinearly scale each frame's sides by the square root of its token quota divided by N. The paper uses γ = 0.2. With four prior frames and λ = 0.10, the newest through oldest receive approximately 16.7%, 12.2%, 7.8% and 3.3% of one full frame each.
2. **Stratified Structure-aware Pruning (SSP).** On the current view, detect edges with grayscale smoothing, local contrast equalization, two Canny passes, closing and contour filtering. Max-pool the mask onto patches. Rank by shallow attention within foreground and background. Keep fractions μ and μρ respectively, rounding counts down. Fill the remaining slots up to floor(μN) from unselected positions on a uniform grid. Their μ = 0.75 and ρ = 0.3 keep 22.5% of background by salience before grid completion. This stage runs inside the language model, after image encoding.

**Evidence.** On AITW with four past images, 512-pixel long edges and an RTX 4090, the 2B model at 10% history and 75% current retention went from 1,320 to 310 tokens, 87.9 to 26.6 ms in the encoder and 47.5 to 24.1 ms in prefill. AITW step success dropped from 69.5% to 65.3%. With all history retained, SSP at 75% scored 67.7%. At the combined budget, changing the pruning layer from 2 to 1 dropped success to 12.4%. [Tables 1, 2, 4 and 5](https://arxiv.org/html/2602.23235v1#S5) make the quality cost visible. The 3.3× encoder result cannot be applied to whole desktop turns.

**Transfer decision.** With zero old images, skip TAR. For a future case that requires visual history, compare receipts alone, one prior frame and equal-budget uniform versus decayed history. Handle T = 1 directly. Cap the history length and count tokens after preprocessing. The four-frame example above would request about 58 history tokens total at our native grid, yet four separately processed small images at the observed floor would consume 264. Even retaining a full current image plus one small prior adds 66 tokens.

Avoid copying the SSP layer number. The cached config matches the [Qwen3.5-4B attention schedule](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) with three linear-attention blocks before every full-attention block, eight full blocks in total. Layer 2 lacks the ordinary dense attention map used for this ranking. A later prototype would need to retain original spatial positions, align masks, instrument attention extraction overhead and test tiny labels and duplicate controls. First compare the intact image against a fresh candidate crop with surrounding context.

## KVCapsule — compress stored visual keys and values during generation

[Huang et al., §3 and Appendix C](https://arxiv.org/html/2605.16439v1) freeze the backbone but fit components per layer on collected activations. Earlier layers retain more visual rows. For n visual positions and retention r, store ceil(rn) representative keys selected by a learned mask. Train a two-layer key reconstructor with squared reconstruction error and mask and retention penalties. Center values and fit a sequence-axis PCA basis by SVD on the training split. Store projected values and keep text KV unchanged.

The reference decode reconstructs full-length visual keys and values before attention. The [fused path in Algorithm 1](https://arxiv.org/html/2605.16439v1#S4.SS3) expands compressed key scores before softmax and projects probabilities into the reduced value space, adding the mean contribution. That path requires attention integration. Simply enabling the ordinary cache will not reproduce it.

**Evidence.** At roughly 60% visual KV reduction, [Figure 5](https://arxiv.org/html/2605.16439v1#S4.SS3) shows throughput scaling on AMD MI250X and reports batch-one decode latency falling from 74.58 to 70.22 ms/token at 9K input, and 89.16 to 66.18 at 15K. In [Table 2](https://arxiv.org/html/2605.16439v1#S4.SS1), Qwen3-VL-8B's MMMU score falls from 0.52 to 0.48. Image and video QA scores provide no direct evidence about correct clicks or stopping.

**Transfer decision.** Today's persistent visual KV saving is zero. Even if caching were enabled, one 144-token image in the eight full-attention layers would occupy about 4.5 MiB at batch one using two-byte elements (2 × 8 × 4 KV heads × 144 × 256 × 2 bytes). This excludes linear recurrent state, text, weights and temporary allocations. [Appendix D](https://arxiv.org/html/2605.16439v1#A4) adds reconstruction and PCA matrices whose sizes depend on visual length. At fixed visual length the text and generated terms cancel when subtracting cache sizes. Treat the paper's approximate 626-token crossover as setup-specific. Reconsider only for a separately profiled long-output model with large visual contexts, after measuring the full memory cost per supported grid and comparing fused and reference outputs.

**Reproducibility.** I could not verify an author-maintained implementation for either [GUIPruner](https://arxiv.org/abs/2602.23235) or [KVCapsule](https://arxiv.org/abs/2605.16439). The recipes above follow v1 methods and pseudocode. Neither method was run here.

## Experiments before retraining

1. Measure cold start separately. On identical saved views, time preprocessing, transfer, vision encoding, language forward pass and action selection at batch one. Use synchronized GPU timings for attribution and a separate wall-clock run for end-to-end latency. Repeat with speech resident. Track p50/p95, peak memory, visual fallback rate, retries and verified task time.
2. If the output projection matters, test scoring only the ten frozen action rows against the last hidden state. [Transformers](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) limits positions before projecting to the full vocabulary. Verify scores, ordering and near ties against the existing quantized preview before changing the path. This cannot remove the cost of the input embedding table.
3. If the encoder dominates, compare 512, 448 and 384 widths on matched development seeds. Keep the simulator and hit testing unchanged. If investigating training throughput, benchmark reuse of frozen image features between rollout and gradient recomputation on the exact same observation. Verify logits and adapter gradients, account for storage and invalidate on any encoder, pixel or processor change. Never reuse an old action on a changed screen.
4. Replay whole episodes as well as fixed frames. Report completion, correct handoff, unnecessary abstention, stale actions, cancellation failures and unsafe outcomes separately. Reject a speedup that hides more retries, incorrect effects or weaker stopping. Use the [recorded environment and current missing-control case](../../training/DESK.md) as distinct cohorts.
