# Switch models in Live

Start AakashDive Live, press F8 to pause, open Panel and choose **Voice** and **Local**. Press F8 again. Choices last until exit. Live starts with Moonshine Small and Qwen 9B. The separate Windows launcher keeps its previous configured-key default. Both launchers listen immediately.

- Local speech choices are English Moonshine Tiny, Small and Medium streaming on CPU, and Whisper Small in a separate process with GPU preference and CPU fallback.
- Mistral Voxtral Realtime 3 sends detected speech incrementally. Mistral Voxtral Mini latest sends an entire detected clip. Both need a configured key and can cost credits. Auto cloud planning is a different option.
- Navigation choices are Qwen3.5 9B Q8 KV, 4B FP16 KV or Rules only. GUI-Owl forces Rules only for navigation. Direct commands remain usable during Qwen startup. [Local model paths and measurements](13-local-inference.md).
- F8 cancels capture and unloads the speech and suggestion workers. Resume waits for previous cleanup before loading the new pair. A provider request already sent cannot be retracted. Old results are discarded. Each resume pays model startup again. The tested 9B launch took about 76 seconds versus six seconds for 4B. Use Rules only for no resident navigation model.

## Telemetry

Activity shows physical system RAM and NVIDIA GPU 0 memory across all processes. The bars show used capacity in green below 75%, amber from 75% to below 90%, and red from 90%. Dark space is the remainder, which can include reserved GPU memory. The OS may expose less physical RAM than the nominal 16 GB. The bars refresh every two seconds using the existing log worker, which samples on activity and every 250 ms while idle. Peaks can miss shorter spikes.

Session files under runs/live-logs include model selection, loading, per-turn latency, unloading, RAM and VRAM readings, and sampled peaks. These plain text files can contain private speech and window information. Clear affects the display and clipboard history buffer only. Delete old files when no longer needed.

Streaming timing measures first partial from the start of the detected clip, total streaming time, local endpoint to final, and local endpoint to ordered release. Batch timing measures decoding including any network wait. Endpoint timing excludes the nominal 512 ms of quiet before the VAD commits the clip. Navigation timing covers local model requests separately. No live cloud audio was used for the development measurements.

## Replay

Recreate the [Moonshine](https://github.com/moonshine-ai/moonshine) English model cache from the project root with the pinned Python environment. The cached runtime uses quantized_26_11_02. Review any future checkpoint changes before changing paths in voice_models.py.

~~~powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from moonshine_voice.download import get_model_for_language as get; [print(get('en',i,cache_root=Path('assets/moonshine'))) for i in (4,5,2)]"
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_replay
~~~

Median wait after the last input block on 12 synthetic clips was 6 ms for Small, 6.5 ms for Tiny, 13 ms for Medium and 137 ms for Whisper. Moonshine was fed at recording cadence. Whisper received the completed clip. Slowest waits were 104, 41, 194 and 176 ms respectively. All four matched 10 of 12 reference strings after ignoring case and punctuation. The two differences were correct postal codes rendered in digits. These are short, clean synthetic clips, not a word error rate or a microphone-to-action benchmark.

[Aizip Noa](https://huggingface.co/blog/aizip/noa-asr-frontier-level-streaming-speech-recognitio) has a public demo but a local deployment package was not verified. [FUTO](https://huggingface.co/futo-org/asr4all-m) has custom model terms and separate runtime requirements. [Nemotron](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) needs a separate compatible streaming backend. These three are research candidates only.
