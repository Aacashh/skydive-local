# Skydive product review · 17 December 2026

**Release recommendation** — Use the Windows address draft for supervised typed edits. Keep voice experimental. It can confidently propose the wrong name even on clean synthetic audio. The app has no external input, submission or persistence path. The original Windows assistant plan extends well beyond this draft.

## What changed

- The typed parser refused neither “York undo” nor “York save it” before this pass. It now rejects those trailing actions, cancels stale proposals, handles common corrections with a checked previous value, normalizes combining marks, accepts St. Louis and handles spoken oh, double and triple in postal codes. Validation covers syntax only. Unsupported instructions can still resemble place names.
- **Edit** selects the value for correction, including a misheard proposal. **Undo last edit** creates a fresh ten-second preview of the previous value. It is single-use and checks the entire row snapshot before changing anything.
- Local speech shows partials for feedback only. The full transcript gets a visible review prompt. A cancelled cloud call no longer holds the microphone lock during its network wait. Each recording owns its result queue. Stop is checked again before upload. A request already sent cannot be recalled.
- The typed path can start with Python and Tk without speech packages. The desktop app uses modified beam search with the existing local Zipformer. Research benchmarks keep their original greedy default.

## Command and speech results

The [32 development cases](../../../training/voice_dev.csv) start from the same sample draft. There are 22 supported edits and 10 requests that should produce no preview. Correct means the intended field and value, plus verified unchanged surrounding state in the in-memory draft. A miss means no preview on a valid edit. Wrong counts incorrect previews, which the harness never commits. The two alternative phrasing experiments only include the 22 valid edits and assume the intended field is known when constructing the synthetic input.

| Condition | Correct / 22 | Misses | Wrong | Correct refusals / 10 | Finalization p95 | Decode / audio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original typed](before.json) | 19 | 3 | 0 | 8 | — | — |
| [Updated typed](after.json) | 22 | 0 | 0 | 10 | — | — |
| [Original greedy, clean](before.json) | 4 | 15 | 3 | 10 | 79 ms | 0.108 |
| [Original greedy, noisy](before.json) | 3 | 17 | 2 | 10 | 85 ms | 0.128 |
| [Updated greedy, clean](after.json) | 5 | 14 | 3 | 10 | 76 ms | 0.104 |
| [Updated greedy, noisy](after.json) | 4 | 16 | 2 | 10 | 73 ms | 0.115 |
| [Updated beam, clean](beam.json) | 6 | 13 | 3 | 10 | 58 ms | 0.093 |
| [Updated beam, noisy](beam.json) | 4 | 16 | 2 | 10 | 57 ms | 0.087 |
| [Fixed sentence, clean](guided.json) | 6 | 11 | 5 | — | 113 ms | 0.143 |
| [Fixed sentence, noisy](guided.json) | 4 | 14 | 4 | — | 77 ms | 0.108 |
| [Preselected field, clean](value.json) | 10 | 4 | 8 | — | 194 ms | 0.256 |
| [Preselected field, noisy](value.json) | 9 | 7 | 6 | — | 255 ms | 0.352 |

The beam change alone recovered one more clean edit and no extra noisy edits after the parser changes. The sample is too small to establish superiority. “New Delhi” became “New Dully” and “billing” often became “building”. Do not silently replace these words. The fixed sentence used “The new [field] is [value]”. The preselected-field experiment supplied the correct field and recognized only the value. It increased wrong previews, so it stays out of the app.

These are development regressions with one Microsoft Zira Desktop voice, unpaced 20 ms blocks, the same recordings with and without deterministic 15 dB additive white noise, and a known end of audio. Nearest-rank p95 measures time from final supplied sample to finalized text. Decode / audio is aggregate processing time divided by clip duration. It excludes playback, confirmation and startup. Recognizer initialization ranged from 7.8 to 29.2 seconds across these runs. Cache state and concurrent work varied. Do not infer a speedup, live endpoint quality or human accuracy. The first report predates the code changes. All reports use the same CSV.

## Verification and release gaps

45 tests passed. In addition to 1,000 earlier sequential invalidations, the new tests race two confirmations 500 times and race Stop with confirmation 500 times. They require a single winner and no mutation after Stop returns. They do not measure physical interrupt latency. The final local Windows check passed in 23.1 seconds with four paced WAV edits, a typed correction and undo, an abandoned result, partial speech, focus loss and a posted hotkey message. One earlier run lost focus and correctly abandoned the active recording. No physical microphone, live Mistral call or OS input injection was used in this pass.

1. **Voice is the immediate blocker.** Gather separately consented local speaker sessions with new names, regional accents, leading zeros, different microphones and room noise. Split by speaker. Compare recognizers on exact field and value, refused requests, wrong proposals, correction time and cold start. Include open-ended corrections. Keep an independent release set. The new private replay path handles the current development script.
2. **Visual selection remains research.** The [fresh replay](../grounding-02/README.md) scored 16/24 for each model and 24/24 with structured labels. The [paired dataset and reward experiment](../contrast-v1/README.md) address duplicates and missing targets. No trained 4B change is installed. The screen model cannot repair a mistranscribed value.
3. **Release scope is narrow.** Validate scaling, keyboard navigation, fresh installs, extended memory use, physical Stop and isolated watchdog behavior before general release. The [original milestones](../../plan/08-build-and-evaluate.md) still require independent Windows controls, cross-application verification, drawing, quote tasks and a sealed multi-speaker evaluation. External actions stay disabled.

## Repeat locally

From the repository root with the existing assets installed, use fresh output filenames. Only synthetic replay writes recognized text into a report.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover
.\training\make_voice_dev.ps1
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/typed.json --text-only
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/greedy.json
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/beam.json --beam
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/guided.json --beam --guided
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/value.json --beam --value
~~~

For a consented local session place one mono PCM16 WAV per full command in a private directory, named 01.wav through 32.wav in CSV order. Run the following with a new report filename for each speaker. The report omits speech transcripts, recognized values, file paths and audio. The typed control contains only public synthetic cases. No microphone or network service is opened.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m training.voice_eval runs/session-01.json --beam --recordings C:\private\session-01
~~~
