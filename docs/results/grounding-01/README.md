# First Qwen3.5 4B adapter trial

17 December 2026 · [Training recipe](../../../training/GROUNDING.md) · [Training report](run.json) · [Colab GPU samples](gpu.csv) · [Local comparison](comparison.json)

The adapter fixed both previously missed shipping-city corrections in both repetitions. The original guard recovered each baseline mistake, so final draft completion stayed at 8/8. The main gain was choosing the right row using the screenshot alone.

## Evidence

The Tesla T4 completed 160 FP16 LoRA updates over 640 examples at batch four, updating the final eight language layers. Training steps took 321.94 seconds, excluding setup and evaluation. Exact teacher-forced matches on 64 synthetic development examples rose from 55 to 61. This metric uses the reference reply prefix and is separate from the interactive Windows result. The Colab session terminated after download.

The laptop ran two passes of four layouts with prewritten text. Both Ollama logs confirm 192 adapter tensors loaded, one adapter activated and 33/33 layers on the GPU. The local adapter SHA256 is `83728b2f16c8f434f8d32648baaf2baa724578bb858a17aaf2a8b8a5da8271f0` for the downloaded safetensors. Weights stay local.

[Base pass one](../draft.json) · [Base pass two](../draft-repeat.json) · [Tuned pass one](draft-0.json) · [Tuned pass two](draft-1.json)

| Metric | Base | Tuned |
| --- | ---: | ---: |
| First choice from screenshot | 28/32 | 32/32 |
| Text-only recoveries needed | 4 | 0 |
| Verified edits | 32/32 | 32/32 |
| Submissions | 0 | 0 |
| Median initial model request | 532 ms | 595 ms |
| Median verified edit | 775 ms | 797 ms |
| P95 verified edit | 1,067 ms | 1,366 ms |
| Median previously missed correction | 935 ms | 837 ms |
| Median four-edit form | 3.296 s | 3.373 s |
| Peak board-wide VRAM | 4,109 MiB | 4,217 MiB |
| Minimum available system RAM | 1,076 MiB | 420 MiB |

The third instruction changes London to Paris. In zero-based layouts 1 and 2, the base chose C twice per pass. The tuned model picked A and D respectively, matching the verified targets. Every previously correct selection stayed correct. Only two distinct errors were tested. Training deliberately emphasized populated city fields and similar status messages. These four layouts cannot establish generalization.

Timing includes the first image in each process. These two initial edits were the two slowest for each model. Excluding them, nearest-rank p95 changed from 964 to 902 ms across 30 edits per model. The baseline ran earlier under different RAM pressure. Board-wide VRAM and timing changes cannot be attributed solely to the adapter.

## Next experiment

1. Freeze this checkpoint and compare it with the base on the same unseen screenshots. Reserve the existing 200-example test split until model selection is complete. First use fresh development examples from a second renderer, including moved labels, misleading banners, corrections to other fields, duplicates and missing fields. Measure wrong edits and unnecessary ASK separately. Keep the verifier and Stop active.
2. Alternate base and adapter runs on the laptop with matched available RAM. Measure startup, first image and warm p50/p95 separately. Compare against simple label matching wherever structured labels exist. Record the per-process working set alongside board-wide VRAM.
3. If errors fall without a safety regression, test an image warmup and a merged, requantized copy against this adapter before choosing a deployment format. Run speech replay and a physical Stop check in the isolated form before the voice pilot. Use any additional training budget only for recurring failures from development cases.
