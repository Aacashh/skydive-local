# 09 · Local measurements and reproduction

[Plan index](README.md) · [Memory budget](02-laptop-and-models.md) · [Next experiments](08-build-and-evaluate.md)

17 December 2026 · Windows 11 · Ryzen 9 4900H · RTX 2060 6 GiB. These are **component measurements on this machine**. The inputs were synthetic. No screen capture, live microphone, real fields, mouse events or Colab sessions were used. Speech recognition and Qwen ran separately. The temporary streaming model and wheel downloads were removed after use.

## Findings at a glance

| Probe | Observation | Design consequence |
| --- | --- | --- |
| Local Qwen3.5 4B, one tiny forced choice | 277 ms median over three warm requests. First session request 192.92 s including load. | Start the worker before a session, run a readiness inference, distinguish “warming” from “ready.” |
| CPU streaming Zipformer | Median 209 ms total compute for short clips replayed as fast as possible. Median end flush 27 ms after all samples were available. | Use it to prepare matches during speech. End detection and real speech quality still need tests. |
| CPU faster-whisper base.en | Median 1,009 ms on the same complete clips | Keep as a comparison or optional dictation pass. |
| Recognition errors | Both decoders produced “pun” for the intended Pune from the same synthetic voice. | Show exact slots for review. Agreement between recognizers can still be wrong. |

## 1 · Qwen smoke test

The local manifest described Q4_K_M with a projector. The following identifiers are the manifest digests. Existence and byte lengths were checked locally. The large blobs were not independently rehashed.

```text
model      a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50
projector  e56a899b1540860385465756dd308c84417410b94dbc1c380adffd20a921ca60
```

The test launched a separate Ollama 0.40.22 process on a private loopback port with [cloud features disabled](https://docs.ollama.com/faq), one slot, one resident model and 2,048 context. It used `qwen3.5:4b`, nonstreaming [chat responses](https://docs.ollama.com/api/chat), `think=false`, temperature 0, seed 42 and a [constrained response](https://docs.ollama.com/capabilities/structured-outputs). Two earlier attempts with limits of 60 and 180 seconds timed out. The second logged 86.33 seconds to runner startup. A separate direct attempt with a 210-second timeout and an unconstrained readiness prompt succeeded. No root cause for slow startup was established.

* The successful run began with 2,052 MiB of available RAM and 5,498 MiB GPU free. “Reply with OK” took 192.916 s from request to response. The API reported 79.476 s of loading. Runner logs attributed 113.300 s to the first 15-token prompt evaluation. First-run compilation, caching and memory pressure are hypotheses to test. Do not extrapolate steady-state speed from this call.
* Logs showed 33/33 layers offloaded, 2,515.44 MiB CUDA model buffer, 64 MiB KV, 50.25 MiB recurrent state, 76.02 MiB compute buffer and 223.30 MiB vision compute buffer. The multimodal worker loaded. A post-load `nvidia-smi` sample showed 1,825 MiB free, a 3,673 MiB decline across the whole GPU. [Ollama’s model residency API](https://docs.ollama.com/api/ps) reported 3,071,289,588 bytes of VRAM. These counters cover different allocations.
* Four text-only responses followed. The first was an explicit warm-up. Each request had 45 prompt tokens and four output tokens according to the API. Timings use a monotonic client clock around the HTTP request and parse. No end-to-end latency claim follows from these tiny prompts.

| Request, top / bottom | Target | Answer | Wall ms | Prompt ms | Decode ms | Host available MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Warm-up, Lima / Pune | Pune | B | 340 | 178 | 115 | 1,008 |
| 1, Pune / Lima | Pune | A | 277 | 149 | 112 | 1,003 |
| 2, Lima / Pune | Pune | B | 270 | 144 | 111 | 1,039 |
| 3, Pune / Lima | Lima | B | 286 | 141 | 112 | 925 |

The low-memory guard aborted before request 4. The test unloaded the temporary model and exited. Warm throughput over these short responses was roughly 27 generated tokens/s as logged. For intuition only, 20 more serial tokens at that rate would add about 740 ms. Test that hypothesis with the full-object control. **Image inference, complex planning, sustained co-residency, action speed and live task success remain unmeasured.**

### Reproduce the small choice

Use an isolated process with the cached model. The example below uses port 11439 for readability. Check that it is unused. In a dedicated PowerShell terminal, set process-scoped values and start the server. Check available RAM first. The next run should start with ≥3 GiB available. End this dedicated server with Ctrl+C when the client completes. Leave any other Ollama instance alone.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11439'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_CONTEXT_LENGTH = '2048'
ollama serve
```

Run this abbreviated Python client in another terminal with `psutil` installed. It reproduces the text settings and adds a stricter preflight. The original run used a dynamically allocated port and a 1,000 MiB stop threshold. For extended testing use the stricter margins in [02](02-laptop-and-models.md).

```python
import json, time, urllib.request
import psutil

host = "http://127.0.0.1:11439/api/"
model = "qwen3.5:4b"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def post(path, data):
    request = urllib.request.Request(host + path, json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
    with http.open(request, timeout=300) as response:
        return json.load(response)

def ask(prompt, schema=None):
    if psutil.virtual_memory().available < 1536 * 2**20:
        raise RuntimeError("Insufficient host memory")
    args = dict(model=model, messages=[dict(role="user", content=prompt)],
                stream=False, think=False, keep_alive="5m",
                options=dict(num_ctx=2048, num_predict=40 if schema else 4,
                             temperature=0, seed=42))
    if schema:
        args["format"] = schema
    start = time.perf_counter()
    reply = post("chat", args)
    print(round(1000 * (time.perf_counter() - start)), reply["message"]["content"],
          reply["prompt_eval_count"], reply["eval_count"])

if psutil.virtual_memory().available < 3 * 2**30:
    raise SystemExit("Defer the probe until 3 GiB of RAM is available")
try:
    ask("Reply with OK")
    for i in [5, *range(8)]:
        top, bottom = ("Pune", "Lima") if i % 2 == 0 else ("Lima", "Pune")
        name = "Pune" if i % 4 < 2 else "Lima"
        ask(f"Which box has {name}? Choose A for top, B for bottom, C if unsure. "
            f"Return a JSON string. Top box = {top}. Bottom box = {bottom}.",
            {"type": "string", "enum": ["A", "B", "C"]})
finally:
    post("generate", dict(model=model, keep_alive=0, stream=False))
```

The full-object arm should return `{"action":"select","target":"A","verify":"selected"}` with the same alternatives. For the crop arm remove both labels from the prompt and render two black outlined boxes on a white 384 × 384 image with the labels inside. Randomize names, distractors and geometry after this smoke test. Measure 100 distinct cases per configuration and the cost of actual UI observation. Do not count repeated permutations as independent evidence.

## 2 · Speech test

Use Windows System.Speech with Microsoft Zira Desktop, default rate, writing to a memory WAV stream. Decode mono 16-bit PCM with the Python standard library, scale by 32,768 and linearly resample to 16 kHz float32. The installed faster-whisper audio file helper raised a `metadata_errors` argument error with PyAV 19.0.2, so both recognizers received the same PCM arrays. No packages were changed in the user environment.

| Input text | Clip seconds | Streaming result, case normalized | First partial, wall s | Complete words first visible, wall s |
| --- | ---: | --- | ---: | ---: |
| Draw a blue circle on the left. | 2.51 | draw a blue circle on the left | 0.826 | 2.110 |
| No, make the circle green. | 2.72 | no make the circle green | 0.828 | 2.426 |
| Fill in the city with Pune. | 2.23 | fill in the city with pun | 0.832 | 2.107 |
| Do not submit the form. | 2.13 | do not submit the form | 0.826 | 2.107 |
| Stop. | 1.46 | stop | 1.144 | 1.144 |

Times run from the beginning of the generated WAV, including any leading silence. The completed phrase can be wrong. The synthetic pronunciation could explain the Pune result. This is five distinct utterances from one voice, with no measured word error rate for a human speaker.

### Protocol and raw timings

* [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1, CTranslate2 4.9.1, cached [base.en](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c), CPU int8, four threads, one worker, English, beam 1, temperature zero. Disable timestamps, prior-text conditioning and VAD. Consume the full segments iterator inside the timer. Constructor 788 ms, process peak working set 319 MiB. All five transcriptions agreed with the streaming results after case and punctuation normalization.
* [sherpa-onnx](https://pypi.org/project/sherpa-onnx/2.0.4/) and [core](https://pypi.org/project/sherpa-onnx-core/2.0.4/) 2.0.4, Python 3.13.5, Windows x64, CPU, two threads, greedy transducer. Use [these files](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/tree/672fbf1b30579d6585301139bb363f42a0ad4a24) with `{encoder,decoder,joiner}-epoch-99-avg-1-chunk-16-left-128.int8.onnx` and `tokens.txt`. Constructor 4,308 ms, process peak working set 180 MiB. Verify model bytes against [pinned metadata](https://huggingface.co/api/models/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/revision/672fbf1b30579d6585301139bb363f42a0ad4a24?blobs=true).
* For each backend, discard one pass across all five clips, then repeat in table order three times. The following milliseconds include complete decoding, without waiting between input frames. New streaming state for every utterance. Feed 320 samples per packet, drain while ready, collect partials, append 8,000 zeros **immediately** at EOF, call `input_finished()` and drain again. No endpoint detector. Repeat once more paced by the audio sample clock for the wall timings above.

```text
                         Draw    No    Fill    Do not    Stop
Whisper, warm pass 1     1189   1042   1266     1180     1124
Whisper, warm pass 2      862   1009    892      818      906
Whisper, warm pass 3     1174    932   1219      966      874
Zipformer, warm pass 1    223    233    209      181      131
Zipformer, warm pass 2    216    237    214      182      133
Zipformer, warm pass 3    234    245    208      195      148
```

Median streaming compute time divided by clip duration was 0.090. The slowest measured packet processing was 32.4 ms. Median end flush was 27.3 ms and the slowest was 50.0 ms. The artificial end marker supplies knowledge that live voice lacks. A 27 ms flush **does not** mean a 27 ms speech response. Repeat with press-to-talk, natural endpoints, a real speaker, ambient noise, code-switching if needed and the GPU model active.
