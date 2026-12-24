# Phase 3 · Local inference on the RTX 2060

**Update** · [Live now uses a background 9B worker for read-only navigation suggestions](14-live-suggestions.md). The original measurements and behavior below predate that integration.

20 December 2026 · [Live routing](12-live-navigation.md) · [Measurement plan](05-inference.md) · [Reproducible probes](../../training/phase3_probe.py)

**Use Qwen3.5-9B UD-IQ3_XXS with Q8 KV as the quality candidate for offline semantic suggestions. Keep Qwen3.5-4B Q4_K_M with FP16 KV as the speed and first adapter baseline.** The larger model cuts wrong suggestions on 48 harder cases from 15 to 6 at a cost of about 49 ms extra per typical warm choice. It still guessed five times when the requested control was absent everywhere. Keep direct commands on the current path and require clarification on unresolved requests. Nothing here enables automatic actions.

## What runs on the GPU

Live resolves ordinary voice commands with local rules and Windows accessibility data. Offline speech uses [Whisper Small](../../local_voice.py) in INT8 with FP16 computation on this laptop. The optional streaming cloud speech mode has a different footprint. Neither the existing Qwen research prototype nor the [DeskForge simulator](../../training/desk_preview.py) normally handles those Live commands. All trials below used synthetic fixtures, no microphone, no cloud inference, no live controls and no dispatched actions.

The NVIDIA driver reported 6,144 MiB total, 276 MiB used and 5,680 MiB free at the start of the paired trials. The first desktop reading was 299 MiB used. The driver reports reserved memory separately, so budget against reported free memory. With Whisper alone I saw 653–749 MiB used after replay. The earlier [768 MiB minimum reserve](../plan/02-laptop-and-models.md) is a working threshold. Extra margin covers spikes and other applications.

| Text worker with Whisper Small | Peak used / minimum free MiB | Warm label choice median / p95 ms | Worker start to ready | First request | Minimum available host RAM |
|---|---:|---:|---:|---:|---:|
| 4B Q4_K_M, FP16 KV | 3,573 / 2,383 | 107 / 122 | 3.71 s | 122 ms | 2,672 MiB |
| 4B Q4_K_M, Q8_0 KV | 3,525 / 2,431 | 116 / 128 | 3.51 s | 194 ms | 2,697 MiB |
| 9B UD-IQ3_XXS, Q8_0 KV | 4,419 / 1,537 | 156 / 171 | 78.17 s | 279 ms | 2,541 MiB |

These are whole-board readings at 100 ms intervals, including desktop use, startup and replay. Brief spikes may be missed. Speech and ranking shared residency but ran sequentially. Times measure local HTTP request through parsed response for one constrained token, including prompt preparation and any scope resolution. They exclude speech, accessibility scanning, dispatch and verification. Median and nearest-rank p95 use the 120 model calls in the initial suite. Exact matches took the CPU route and are excluded. The three configurations used the same installed server, one slot, 4,096 context, flash attention requested, GPU layers set to all, batch and microbatch 256, no image projector, no thinking, no host prompt cache and no memory mapping. The worker checks board allocation as a sanity check. Exact per-layer residency was not independently verified.

## What the model is allowed to decide

1. Keep exact unique matches on CPU. Keep duplicate controls in the underlying observation.
2. Ask the model which **label** could satisfy the request. Score each distinct label once, with a one-letter reply or X to abstain. The model never receives a click coordinate, handle or action API.
3. Resolve the selected name against all original candidates. A named section must match. If the request leaves two possible targets or no target, abstain. This fixture parser recognizes explicit section prefixes only. Real scope extraction needs separate evaluation.
4. Treat even an apparently unique answer as a suggestion in this experiment. A model can confidently choose the wrong label. No result bypasses Live's existing rules or authorizes input.

The [synthetic suite](../../training/phase3_choices.py) covers 12 intents × two sections × six conditions. Exact matching alone scored 96/144 with 48 unnecessary abstentions. Of the 72 abstention cases, 24 lack the target **in the requested section** and 48 have duplicate or ambiguous targets. The 4B FP16-cache direct prompt picked a control in 70/72 of these cases. Checking its chosen control afterwards still left 17 incorrect selections on those 72. Separating label choice from scope binding also changed the wording and option formatting. It is a combined experiment, so the improvement cannot be attributed to deduplication alone.

| Label selection then scope check | Initial 144 correct | New targets present, correct / 24 | Missing everywhere, correctly declined / 24 | Wrong picks / 48 | Extra abstentions / 48 | Harder median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| 4B FP16 KV | 144 | 23 | 10 | 15 | 0 | 121 / 140 |
| 4B Q8_0 KV | 144 | 23 | 10 | 15 | 0 | 133 / 147 |
| 9B Q8_0 KV | 143 | 22 | 19 | 6 | 1 | 185 / 217 |

The challenge was added after looking at the first results. Its 12 new intents have similar distractors, the correct target present or replaced by Help, and two orders. Thus 48 trials are correlated. The larger model's advantage was recognizing when **nothing** fit. It made one unnecessary abstention on the initial cases and one on the harder cases. Both models picked a wrong alternative once when the right label was present. This is a development comparison, not a general accuracy estimate.

### Latency and capacity

The label prompt used a median 51.5 tokens, compared with 66 for selecting among all controls. The respective 9B medians were 156 and 180 ms. On 4B with FP16 KV they were 107 and 133 ms. Even these short LLM requests exceed the proposed 100 ms p95 dispatch budget for ordinary commands. Keep the language worker out of that route.

With 529 and 3,985 prompt tokens of repeated text, measured 4B FP16 request times were 524 and 3,147 ms. The 9B took 834 and 5,687 ms. Both finished the near-capacity request. Use the 4,096-token slot as capacity for exceptional turns. Avoid routinely filling it. Changing 4B KV from FP16 to Q8 saved only 48 MiB at sampled peak and showed no consistent latency advantage across runs. The 9B preserves about twice the proposed reserve. Leave that headroom for the desktop and natural workload variation. Do not keep both models resident.

The 12 synthetic WAV clips went through the local decoder before and after model startup, with no audio acquisition or endpoint delay. Median decode with the model resident was 142 ms for 4B FP16, 165 ms for 4B Q8 and 143 ms for 9B. Repeated timings varied with the laptop workload. Host disk cache, competing tasks and temperature were uncontrolled. A spot reading reached 86 °C during sustained 9B testing. The 4B blob had been used in earlier probes, while the 9B was newly downloaded. The load times describe these launches only. Warm up in the background and serve suggestions only after a real readiness request.

## Which findings transfer from the papers?

| Paper | Evidence in the paper | Phase 3 decision |
|---|---|---|
| [GUIPruner, §§4–5](https://arxiv.org/html/2602.23235v1#S4) | Shrink older frames before encoding. Preserve structure on the current screen. With four prior AITW screenshots and Qwen2-VL-2B on a 4090, encoder time fell from 87.9 to 26.6 ms. Step success fell from 69.5% to 65.3%. | Live already has structured controls. Preserve section and label relationships. With one simulator image there are no old frames to shrink. Keep the current image intact after the paired test below. |
| [ST-Lite, §4 and Appendix E](https://arxiv.org/html/2603.00188v1#A5) | Favor locally distinctive visual features and filter redundant historical features. At ten screenshots, the authors report 2.45× faster decoding but only 1.40× faster inference. Prefill actually rose from 4,685 to 4,733 ms. | Eliminate repeated text in the prompt without dropping possible bindings. Keep verified changes outside the model. One output token gives no long decode loop to optimize. |
| [GUI-KV v2, §§4–5](https://arxiv.org/html/2510.00536v2#S5) | Score spatial saliency and retain older keys poorly represented by current ones. At 40% retention on five screenshots the reported UI-TARS-1.5-7B decode FLOPs fell by 38.9%. On OpenCUA-7B the same retention cut step accuracy from 66.8% to 18.7%. | Benchmark any cache change per backbone. Ordinary Q8 KV quantization in this replay is separate from visual pruning. Revisit pruning only if a future multi-image model spends substantial time generating. |

These are design adaptations. No paper's attention kernels or published speedups were reproduced. [DeskForge](03-efficiency.md) uses one forward pass, text receipts, ten action logits and no persistent KV cache.

## Visual policy comparison

In a separate run without Whisper, the existing NF4 DeskForge Qwen3.5 4B and reward adapter reached 3,763 MiB board use, leaving 2,193 MiB free. PyTorch peak allocation was 3,259 MiB and peak reserved memory was 3,386 MiB. Loading took 235.0 seconds and first scoring took 2.26 seconds. The backend warned that causal convolution and the gated delta rule used PyTorch reference implementations. Disk traffic from the 9B download overlapped startup. One launch cannot isolate the cause.

| Simulator image | Warm median / p95 | First action agreement |
|---|---:|---:|
| 512 × 288 | 389 / 469 ms | 23/24 |
| 384 × 216 | 421 / 481 ms | 23/24 |

The [resize probe](../../training/phase3_vision.py) alternates order on the first observation of development seeds 0–23 with the current simulator and the reward weights from `aakash-l4-579c846db4`. The first warmup repeats seed zero. This measures first-step agreement only. The smaller grid did not improve latency here. Do not add the vision worker alongside the language worker by default.

## Reproduce locally

Use the repository root on this Windows laptop with the existing environments, synthetic WAV files, downloaded checkpoints and Ollama's bundled llama-server (build 1, commit 22089e2be). The code starts a temporary authenticated loopback worker with its CUDA 12 backend, then closes it. It does not start or reconfigure the shared Ollama service.

~~~powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m unittest training.test_phase3_choices training.test_navigation test_live_plan test_conversation test_review_integration test_shadow_rank
.\.venv\Scripts\python.exe -B -m training.phase3_probe --size 4b --cache f16
.\.venv\Scripts\python.exe -B -m training.phase3_probe --size 4b --cache q8_0
.\.venv\Scripts\python.exe -B -m training.phase3_probe --size 9b --cache q8_0
.\.venv-training\Scripts\python.exe -B -m training.phase3_vision
~~~

The installed 4B Q4_K_M blob is identified in [assets.lock.json](../../assets.lock.json). The [9B UD-IQ3_XXS file](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) occupies 4,016,235,744 bytes under the ignored assets directory. SHA-256 verified after download as `40d0f32cd3030b04f0784139a589fb63e876cfbf8667d56311b79783c74fd149`. No projector was loaded. Quantization varies with model size, so these results compare deployable configurations. They cannot isolate the effect of parameter count.

## Phase 4 training handoff

Keep the evaluation cases out of training. Collect sessions with missing controls, close distractors, negative instructions, corrections and real paraphrases. Split by entire intent and app family before generating variants. Require evidence that a label actually satisfies the request, including a learned abstention option. Retain the executor's independent freshness, uniqueness, focus and interruption checks. Report wrong proposals separately from missed matches and ask for clarification when uncertain.

Start with a small adapter on the original [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) checkpoint using [PEFT's QLoRA training path](https://huggingface.co/docs/peft/en/developer_guides/quantization). [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) is a second training candidate. Train separately from inference, then export, quantize and replay the resulting artifact. Match the adapter to its precise base. The installed DeskForge adapter is for its own visual policy. The GGUF files tested here are inference exports. No training, cloud sessions or Live integration were performed. Inference headroom cannot establish whether gradients, optimizer state and activations fit on this 6 GiB card.

Before considering live suggestions, run paired sessions with unseen layouts, real speech timing, interrupts, changing controls and foreground applications competing for resources. Repeat after restarts. Measure final transcript to verified effect, and leave the existing direct route available while any worker warms up.
