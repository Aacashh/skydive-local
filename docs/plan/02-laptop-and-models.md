# 02 · What fits on this laptop

[Plan index](README.md) · [Speech measurements and reproduction](09-local-probes.md) · [Evaluation protocol](08-build-and-evaluate.md)

**Start with the installed `qwen3.5:4b`, one inference slot, 2,048 tokens, thinking disabled, and a CPU streaming transducer.** The 4B weights loaded on this GPU. Test a crop and simultaneous recognition before choosing a training base. Test the 4,096-token configuration only after a stable short-context run. Keep one model loaded. Use the largest candidate that passes the joint tests on this machine.

## Measurements on 17 December 2026

| Local observation | Consequence |
| --- | --- |
| Windows 11 Home build 26300, Ryzen 9 4900H, 8 cores / 16 logical processors, AMD display adapter reporting 1920 × 1080 at 144 Hz | Start with two CPU threads for speech, separate capture and UI Automation workers. Check cross-adapter copy cost before optimizing GPU kernels. |
| RTX 2060, CUDA capability 7.5, driver 617.42, 6,144 MiB dedicated. Two `nvidia-smi` samples showed 5,434 and 5,496 MiB free. | Start with a tested CUDA build containing SM 7.5 kernels, FP16 compute where supported and quantized weights. Profile actual kernel placement. Avoid dependencies on newer GPU-only kernels. |
| Windows reported 16,168,540 KiB usable system memory (15.42 GiB) with 1,122,408 KiB free at the first check. Subsequent samples also hovered around 1 GiB available. | RAM was tight. Defer concurrent model stress tests until memory is available. Paging could dominate latency. GPU offload into system RAM is a poor default here. |
| A local Ollama manifest lists Qwen3.5 4.2B Q4_K_M. Both blobs exist, 2,648,593,216 bytes of model and 675,569,120 bytes of projector. | No need to download another copy for the first trial. The manifest hashes and a rerunnable test are in [09](09-local-probes.md). These blobs differ from the public comparison build below. |

Sources for the machine facts are read-only local CIM, `nvidia-smi`, memory counters and manifest inspection. Free memory changes with the desktop workload. The [local probes](09-local-probes.md) ran when more memory became available. Qwen answered three warm, simple text choices in 270–286 ms. The cold request took 193 seconds. All 33 layers offloaded. A post-load sample showed 1,825 MiB free on the GPU. The probe stopped because available host RAM dropped to 925 MiB. These samples establish neither peak memory nor sustained performance. The two speech paths ran separately on synthetic audio.

## Size the complete runtime

Use binary MiB throughout. Reserve 768 MiB of the smaller observed free sample for changes in desktop demand. That leaves a **4,666 MiB incremental budget**. Recompute at every launch. For the primary public 4B pair, 4,666 − 3,255 = 1,411 MiB for caches, recurrent state, compute buffers, GPU context, capture and temporary allocations. An illustrative allocation is 320 MiB for model state, 800 MiB for compute and context and 291 MiB for transient work. If any component exceeds its allowance, measure total use before changing models.

| Candidate and file listing | Decoder MiB | Vision MiB | Sum MiB | Experiment |
| --- | ---: | ---: | ---: | --- |
| Installed Ollama 4B Q4_K_M | 2,526 | 644 | 3,170 | First local baseline |
| [Qwen3.5 2B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) | 1,222 | 637 | 1,859 | Lower latency fallback and distillation student |
| [Qwen3.5 4B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) | 2,614 | 641 | 3,255 | Primary reproducible build |
| [4B Q5_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) | 2,998 | 641 | 3,639 | Try if Q4 loses accuracy and memory allows |
| [9B UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) | 3,830 | 876 | 4,706 | Challenger with UIA text only, 836 MiB remaining without projector. Test speed and quantization loss. |
| [9B Q3_K_M / Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) | 4,457 / 5,417 | 876 | 5,333 / 6,293 | Skip these full GPU vision pairs on this device |
| [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f) | 5,878 | None supplied | 5,878 | Optional slow text comparison on a roomier machine |

Sums round exact file bytes from the linked repositories' metadata. File sizes approximate stored weights. Real allocations can differ in either direction. The projector column uses each checkpoint’s own `mmproj-F16.gguf` except for Ollama, whose manifest provides its own projector. A text request through a multimodal server can still keep vision weights resident. To test text alone in llama.cpp, omit the projector explicitly. See [multimodal components](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/README.md).

For the [4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json), eight full-attention layers use four KV heads of width 256. At FP16, their K and V alone cost `8 × 4 × 256 × 2 × 2 = 32,768 bytes/token`, or 64 MiB at 2,048 and 128 MiB at 4,096 for one sequence. The other 24 linear-attention layers need recurrent and convolution state. Runtime scratch, alignment, copies and any parallel slots are additional. Log actual allocations. A 384 × 384 crop at patch 16 and spatial merge 2 suggests 144 spatial tokens before processor resizing and delimiters. A 1920 × 1080 frame would be roughly 2,000. Count the processed tokens for the exact backend.

## Why further shrinking Loyal is a separate project

The [author’s card](https://huggingface.co/LoyalAI/loyal-6gb/blob/0508997ee518ecf7372cddf59200c83a694ab27f/README.md) identifies a text-generation GGUF derived from Qwen3.8-27B, with rotated ternary decoder weights, Q3_K output head and Q2_K embeddings. It requires a [specific llama.cpp patch](https://huggingface.co/LoyalAI/loyal-6gb/tree/0508997ee518ecf7372cddf59200c83a694ab27f/runtime). Its tool benchmarks do not establish screenshot grounding, 2060 speed or parity with the parent across tasks. One reported setup expands weights to BF16.

* Exact file size is 6,163,839,520 bytes, or 5,878.3 MiB. The gap to the sampled free memory is 444 MiB before inference overhead. Even on a completely empty card the file leaves only 266 MiB.
* At 26.90B parameters, the 4,666 MiB budget allows **1.46 bits per parameter** before any runtime overhead. With 800 MiB reserved for runtime that falls to **1.21**. A uniformly distributed ternary symbol needs about 1.585 bits on average under ideal coding. Skew or sparsity can change this, but random-access decoding, scales and mixed-precision layers have costs. Repacking this file is unlikely to deliver an efficient all-GPU student.
* A separate research arm could profile CPU/GPU layer splits at 1,024 tokens with abundant host RAM, log effective throughput and compare against 4B on the same symbolic inputs. Only pursue structured pruning and recovery training from licensed trainable weights if there is a measurable capability gap. Repeated quantization of this GGUF is a poor training starting point.

Use [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) on Colab to produce candidate decisions and corrections. Preserve its useful behavior with outcome-filtered demonstrations. Compare against both the teacher and a deterministic solver on held-out tasks. Any claim of matching the teacher applies only to measured tasks under the same tools.

## Choose the model before training

1. Preload one candidate and run 20 dry prompts to check schema validity, then the paired 100-case development screen in [08](08-build-and-evaluate.md). Include voice playback, WGC capture and verification under load. Compare Q4, Q5, the 2B control and the text-only 9B challenger on identical text cases. Count unsupported visual cases as misses in the full suite.
2. Test the same 4B build with UIA alone, UIA plus on-demand crops, and screenshot-only input. If vision is costly, first reduce crop area and image count, then context and batch buffers. Try CPU projector only with spare RAM. Keep that run separate.
3. Sample dedicated and shared memory every 100 ms, including load and first image. Query [DXGI budget and usage](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo) **inside the allocating process** where possible. Use Windows per-process GPU counters and `nvidia-smi` alongside it. Check [budget pressure](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info), page faults and actual placement. A monitor process’s DXGI usage alone misses another process’s allocations.
4. Start profiling when ≥3 GiB host RAM is available. Target ≥1.5 GiB remaining, ≥768 MiB dedicated free, no sustained shared-memory spill, no OOM and no progressive stutter over 30 minutes. These are provisional engineering margins. If the 4B path misses them, test 2B before any training. Avoid silently falling back to remote inference.
5. Among deployable candidates meeting safety, latency and coverage targets, choose the largest that improves success. If two are within two percentage points, prefer the faster one. Hold out the sealed release suite until the choice is fixed.

### What to pin

The trainable bases are [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) and [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). Keep model cards, processor, chat template, runtime commit, build flags and license notices with each run. For the public 4B Q4 pair above, verify SHA-256 before use.

```text
00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4  Qwen3.5-4B-Q4_K_M.gguf
cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864  mmproj-F16.gguf
```

[Microsoft Mage-VL-Cowork](https://huggingface.co/microsoft/Mage-VL-Cowork) is a useful 4B specialist comparison if the local runtime supports its architecture. Its [reported results](https://microsoft.github.io/Mage/cowork/) allow hybrid GUI and code tools. Evaluate it in a sandbox with the same restricted actions and no terminal. Label that as a changed tool setting. Do not transfer its headline score to this product.
