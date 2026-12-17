# Combined inference benchmark on the RTX 2060

17 December 2026 · Windows 11 · Ryzen 9 4900H · 6,144 MiB dedicated VRAM · Ollama 0.40.22

The 640 px window profile completed **12 of 12** paired cases with the correct row and a **917 ms median** from the end of the recorded command to the complete answer. The benchmark completed all 36 warm requests with continuous Windows capture and active CPU recognition overlapping each vision request. It used a synthetic window and paced audio replay. The live command defaults to the 640 px window profile.

| Vision profile | Correct | Qwen request p50 | Audio end → answer p50 | Audio end → answer p95 | Prompt / output tokens, median |
| --- | ---: | ---: | ---: | ---: | ---: |
| 384 × 226 region, constrained choice | 10/12 | 547 ms | **644 ms** | 756 ms | 152 / 3 |
| 640 × 440 full selected window, constrained choice | **12/12** | 792 ms | **917 ms** | **946 ms** | 348 / 3 |
| 384 × 226 region, structured action | **12/12** | 852 ms | **938 ms** | 1,010 ms | 155 / 20 |

The small crop answered `UNSURE` twice. The structured output used more tokens and had different instructions, so the success difference between the two crop runs cannot be attributed to output length alone. Nearest-rank p95 is the maximum at 12 samples. Quantiles here summarize this fixture, with one synthetic voice and a small set of labels.

## Where the time went

| 640 px profile stage | p50 | p95 |
| --- | ---: | ---: |
| Audio start → first partial transcript | 822 ms | 832 ms |
| Last supplied sample → final transcript | 48 ms | 67 ms |
| Final transcript → fresh captured frame | 60 ms | 106 ms |
| Encode and base64 | 3 ms | 4 ms |
| Qwen request → first answer content | 744 ms | 803 ms |
| Qwen request → complete response | 792 ms | 845 ms |
| Audio end → first answer content | 875 ms | 904 ms |
| Audio start → complete answer | 2,938 ms | 3,054 ms |

The capture loop targeted 10 Hz and recorded 975 grabs over 107.5 seconds of warm trials, about 9.1 Hz. Grab time across those frames was 2.83 ms median and 16.62 ms p95. All planned target words were present in the final transcripts. The 640 px arm spent a median of 162 ms inside recognition across clips of about two seconds. Finalization used immediate silence padding at a known replay boundary. Microphone noise, accent coverage, voice endpoint detection and live multiturn work still need separate measurements.

## Memory and startup

| Counter | Baseline | Peak pressure in completed run |
| --- | ---: | ---: |
| RTX 2060 dedicated VRAM in use, all processes | 270 MiB | **4,029 MiB** |
| RTX 2060 dedicated VRAM free, including the effect of driver reservations | 5,686 MiB | **1,927 MiB minimum** |
| System RAM available | 2,687 MiB | **996 MiB minimum** |
| Summed working set, benchmark and Ollama process tree | 58 MiB | **1,436 MiB peak** |

NVIDIA and Windows counters were sampled at about 100 ms. The GPU counter is board-wide, so the increase of 3,759 MiB includes any unrelated desktop variation. Ollama reported 3,071,289,588 bytes of model residency in VRAM, and the runner reported 33/33 layers offloaded. Model residency and board-wide usage cover different allocations. The working-set sum may count shared pages in more than one process. The run does not measure memory sustained over a whole work session.

The cold run initialized ASR in 4.46 s and started the private model server in 5.53 s. The first model request took 7.52 s including the weights load, then the first image request took 684 ms. A previous run took **26.28 s for its first image**. The earlier text-only probe also saw substantially slower startup. Warm the worker with an image before recording, and keep cold results separate from steady-state latency. [Earlier text-only probe](docs/plan/09-local-probes.md)

### What changed after the failed run

With default host caching, the first combined run stopped after four warm requests. The guard reported 348 MiB of available system RAM between trials and the sampler saw a 327 MiB low. The bundled llama.cpp runner logged an 8,192 MiB prompt-cache limit and context snapshots of about 50 MiB each. The passing rerun disabled the host prompt cache and context checkpoints and removed an unnecessary repeated audio buffer. Live mode uses the same bounded configuration. The rerun preserved GPU offload and completed 36 of 36 requests, with two abstentions counted as accuracy misses. [llama.cpp server settings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Reproduction and raw data

The harness checked a current paint marker in each captured frame. Qwen received the spoken task and actual Windows frame. The benchmark held the correct answer independently, balanced target order and shuffled the order of three profiles for each case. CPU recognition of a separate synthetic clip ran during all 36 vision requests. No desktop clicks or keyboard input were generated.

A separate run through `live.py --wav` produced four partial transcripts for “Find the word River” and correctly returned “B River” from the fixture window. It completed 839 ms after the final transcript. Windows accepted the configured 16 kHz mono settings on the default input device. These runs used a recorded clip for reproducibility.

- [Completed run metrics](runs/bounded-20261217/metrics.json) contain timing, outcomes, model revision and memory samples.
- [Captured fixture](runs/bounded-20261217/synthetic-window.png) contains the synthetic window pixels used to verify the capture path.
- [Stopped run metrics](runs/combined-20261217/metrics.json) record the low-memory condition with cache enabled.
- [Run instructions](README.md) include setup and live usage. Run `benchmark.py --trials 12 --seed 17` for a fresh sample.

For the current fixture, keep 640 px as the default. The smaller crop saves about 273 ms in median end-to-answer latency with a short output, and it needs better grounding before replacing the full window. These results show the 4B pipeline fits this laptop for the measured workload. The useful question before training is how often it stays correct on unseen, denser interfaces with live speech.
