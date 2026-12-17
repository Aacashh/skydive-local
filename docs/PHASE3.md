# Phase 3 · Local address draft

The [latest product review](results/voice-dev/README.md) adds 32 development commands, local speech comparisons, concurrent cancellation tests, field shortcuts and confirmed undo. The original checks below describe the earlier build.

The [Phase 2 replay](results/grounding-02/README.md) favored exact labels over both model variants. The interactive application supports optional Mistral transcription and uses the full command and the structured fields of its own window. It ignores screenshots and banners. Unsupported requests produce no preview. A preview binds the complete row snapshot, field and value to a single confirmation for ten seconds. The older synthetic fixture and its four-write gate remain separate. Interactive drafts allow repeated confirmed corrections.

## Reproduction

Close the interactive app first so the desktop check can register Ctrl+Alt+F10. From the project directory run

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover
.\.venv\Scripts\python.exe -X utf8 -B desktop_check.py
~~~

The desktop check opens a real Tk window and supplies synthetic WAV blocks in place of microphone input. Keep the window active. No physical input is sent.

| Check | Observed result |
| --- | --- |
| Unit suite including existing regressions | 37 passed |
| Reused Phase 2 structured cases | 12 correct edits and 12 refusals |
| Fixed four-step correction sequence | 24 field orders passed |
| Seed 171226, sequential invalidations | 1,000 rejected stale confirmations with unchanged state |
| Windows desktop | Typed 02139 preserved, changed command and focus loss invalidated previews, four WAV edits verified, posted hotkey message stopped another replay |

The final desktop run took 19.984 seconds including startup and audio playback. These are development regressions. The sequential faults cover stop, cancellation, replacement, expiry and row reordering. They do not measure concurrent races or physical hotkey latency. No live microphone accuracy was measured. Readback checks Tk labels against the intended state, without OCR or pixel verification.

## Manual pilot

Launch the compact draft with `python -B skydive.py`. Click Speak and wait for Listening. Say “Set shipping city to York”. Check the recognized command and verify that the old value remains until confirmation. Confirm and check that only the shipping city changes. Try a correction, then cancel a recording. Press Ctrl+Alt+F10 during another recording and verify the session stays stopped. Close to discard the draft.


## Optional cloud regression

The Mistral desktop check passed four synthetic English WAV commands through the live API, preview, confirmation, and readback. It used the configured key. This does not measure recognition on a real microphone or with different accents. A separate direct test transcribed the same four clips. Both tests incur API usage.

To repeat with a configured key, close the app and run the following. This explicitly opts into sending the four synthetic WAVs to Mistral. The final Stop check runs locally.

~~~powershell
$env:SKYDIVE_TEST_MISTRAL = "1"
try { .\.venv\Scripts\python.exe -B desktop_check.py }
finally { Remove-Item Env:SKYDIVE_TEST_MISTRAL }
~~~
