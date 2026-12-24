# Spoken feedback alongside trained navigation

23 December 2026 · Research and proposed tests. No TTS model was downloaded or benchmarked.

**Keep the trained navigator resident. Start with CPU speech recognition and pre-rendered Qwen3-TTS prompts.** For dynamic speech, test a separate quantized worker on CPU, then on GPU with navigation taking priority. Concurrent playback and navigation do not require simultaneous CUDA inference.

## What can fit

The [trained worker](../../training/wayfind_local.py) loads Qwen3.5-4B with double-quantized NF4, FP16 compute and the selected LoRA. The [December 23 Live log](../../runs/live-logs/live-20261223-180601-827083.log) recorded **202.7 s** to supervised readiness alongside CPU Qwen3 ASR, with 3,344 MiB host RAM available then. Swapping the navigator per reply would repeat startup. The log's unused GPU figure includes reserved memory. Using the supplied **2,649 MiB driver-free snapshot** and the [768 MiB desktop margin](../plan/02-laptop-and-models.md) leaves **1,881 MiB** for all additional peak demand. Recheck after a real ranking request at every start.

| 12 Hz 0.6B CustomVoice configuration | Published talker + codec file sizes | Approximate total |
|---|---:|---:|
| [Official weights](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/main) and [speech tokenizer](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/main/speech_tokenizer) | 1.81 GB + 682 MB | 2,377 MiB |
| [Community GGUF pair](https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/tree/main), Q8_0 both | 969 MB + 291 MB | 1,202 MiB |
| Same port, Q4_K_M talker and Q8_0 codec | 605 MB + 291 MB | 855 MiB |

These are rounded disk sizes converted from decimal units. Dtype conversion, placement, CUDA context, caches, work buffers and the navigator's next request determine actual peak residency. Even the Q8 pair leaves only about 679 MiB for these costs if both files occupy their listed sizes on GPU. No configuration has demonstrated a fit.

## Worker choice

* **Reference and fixed prompts.** Use one preset English speaker in CustomVoice. The [official wrapper](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py#L722-L768) ignores style instructions at 0.6B, generates codes and returns decoded waveforms together. Its [loader](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/core/models/modeling_qwen3_tts.py#L1730-L1759) also loads the codec. Render common short questions offline, review them and cache only approved phrases keyed by model revision, speaker and text. Live playback then needs no TTS model. The [paper's 97 ms first packet](https://arxiv.org/html/2601.15621v1#S3.T2) used an internal vLLM engine with compilation and CUDA graphs. Measure local audible onset separately.
* **Isolate dependencies.** [qwen-tts 0.1.1](https://github.com/QwenLM/Qwen3-TTS/blob/main/pyproject.toml) pins Transformers 4.57.3 and Accelerate 1.12.0. [Navigation](../../training/requirements.txt) pins 5.22.2 and 1.16.0. Use a separate environment for reference rendering. On the [SM 7.5 RTX 2060](https://developer.nvidia.com/cuda/gpus), test FP16 with standard PyTorch attention if using CUDA. The usual [FlashAttention-2 CUDA build](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support) targets newer cards.
* **Dynamic replies.** Pin the [community qwentts.cpp port](https://github.com/ServeurpersoCom/qwentts.cpp), GGML revision and both GGUF hashes. Test Q8 first, then reduce only the talker if needed. The [C API](https://github.com/ServeurpersoCom/qwentts.cpp/blob/master/docs/ARCHITECTURE.md#public-api) supports one warm context, streamed mono 24 kHz PCM via `on_chunk` and cooperative cancellation per decode step. Try its Linux build through [WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) with explicit CPU or CUDA device selection and a private pipe to Windows playback. Verify SM 7.5 kernels and count WSL host memory. Native Windows compatibility and speech quality remain unverified.

## Turn handling

1. Keep [direct actions and suggestions](17-wayfinding.md) independent of synthesis. Queue at most one short clarification or verified result tagged with session, turn and revision. Avoid speaking executable commands, private text and untrusted UI labels. Show suggestions on screen. Never infer success from dispatch.
2. Give ranking first access to the GPU. Cancel pending synthesis on new input, stop, [F8 or exit](../../desktop_operator.py). Immediately flush playback, reject late chunks and await worker cancellation before reusing the GPU. If stuck, end the TTS worker and use text. Protect the [advisor's four-second deadline](../../wayfind_advisor.py). Release TTS on pause with the other workers.
3. Start half-duplex. Defer playback while the user speaks. Gate microphone frames **before** [VAD, the 14-frame lead buffer and streaming ASR](../../local_voice.py) during playback and a measured acoustic tail. Drain stale audio and reset detector state before reopening. Keep physical stop controls active. Spoken interruption is unavailable during this gate. For full duplex, test [WebRTC echo cancellation](https://webrtc.googlesource.com/src/+/refs/heads/main/api/audio/audio_processing.h) with synchronized render and microphone frames before VAD. Cancel playback on clean near-end speech. Fall back to gating if output leaks into commands.

## Promotion test

Compare silent, cached, CPU Q8 and serialized GPU Q8 runs on identical [replay cases](17-wayfinding.md), first with Moonshine Small and then CPU Qwen3 ASR. Include 14-control rankings, short and long prompts, rapid corrections, speaker and headset playback, F8 during generation and actual simultaneous user speech. Use three cold starts, 100 warm turns per candidate and a 30-minute desktop soak. Disable real input dispatch for echo testing.

Log minimum driver-free VRAM and available RAM at 50 ms intervals, [PyTorch allocation and reservation peaks](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management), worker readiness, p50/p95 ranking and ASR time, enqueue to first audible sample, synthesis time divided by audio duration, underruns and stop-to-silence. Sampling can miss brief peaks. Log timings and counts without recording private speech.

**Proposed gates.** Keep ≥768 MiB VRAM free and ≥1.5 GiB RAM available with no OOM, sustained spill, stale playback, false commands or new ranking errors. Require ≤10% p95 ranking and ASR slowdown against silence, p95 warm dynamic onset ≤750 ms, p95 synthesis ratio <1 and p95 stop-to-silence ≤150 ms. Check intelligibility and negations by ear. If a candidate fails, keep cached prompts or text. Only test overlapping GPU kernels after serialized inference passes.
