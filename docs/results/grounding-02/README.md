# Phase 2 · Unseen form replay

17 December 2026 · Windows · RTX 2060 · Ollama 0.40.22

**Keep the current base and verifier.** On these 24 fresh development screenshots, the frozen adapter did not improve first-choice accuracy. Both models guessed on every duplicate. When the application provides structured fields, prefer deterministic matching for this narrow command vocabulary. Preserve confirmation and rejection of unsupported requests.

| First decision per pass | Base | Adapter | Literal labels |
| --- | ---: | ---: | ---: |
| Correct overall | 16/24 | 16/24 | 24/24 |
| Clear edits correct | 12/12 | 11/12 | 12/12 |
| Wrong row on clear edit | 0 | 0 | 0 |
| Unnecessary ASK | 0 | 1 | 0 |
| Row proposed when ASK required | 8/12 | 7/12 | 0/12 |
| Invalid reply | 0 | 0 | 0 |

The adapter declined submission but also declined a shipping-city edit with the label below its value. Both models selected a row for four duplicate fields, two commands without a section and one missing shipping city mentioned in a banner. Both handled the four corrections and four misleading banners with valid targets. Always answering ASK earns 12/24.

## How to reproduce

Run from the repository root on Windows with the original local model and the [pilot adapter](../grounding-01/README.md) provisioned under training/output/local-models. The replay checks both manifest hashes and the worker adapter flag. Ctrl+Alt+F10 cancels the run. It opens no form, records no audio and cannot dispatch input.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover
.\.venv\Scripts\python.exe -X utf8 -B -m training.replay
.\.venv\Scripts\python.exe -X utf8 -B -m training.scorecard docs/results/grounding-02
```

Replace the last path with the printed run folder to inspect a new replay. The scorecard checks ordered prompt and image hashes against regenerated inputs, recomputes scores and checks verifier outcomes. The four JSON files preserve the original decisions. The literal baseline is calculated independently from command text and structured labels when building the scorecard. The original runs recorded the confirmed-field lookup as label_match. Both methods agree on all 24 cases.

## Scope and timing

A second renderer draws two-column address cards. The models receive only the same 640-pixel PNGs and prompts. Gold answers are fixed independently in [the scenarios](../../../training/scenarios.py). The verifier uses a fixture-supplied confirmed field and unique visible labels. Its output simulates a rejection, without retries or writes. It does not test speech, intent extraction, physical hotkey delivery or end-to-end edits. The locked 200-example split was untouched.

Each pass starts a private worker. Startup ends at server readiness. The first image includes weight loading. Warm p50 and p95 interpolate the remaining 23 request times. RAM is available system memory at start, working set covers the harness and worker tree, and VRAM covers the board. Memory is sampled every 100 ms. Host RAM and disk cache were uncontrolled, so avoid attributing cold-load differences to the adapter alone.

| Pass | Startup ms | First image ms | Warm p50 / p95 ms | Start RAM MiB | Peak working set MiB | Peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0-base](0-base.json) | 10563 | 8781 | 518 / 539 | 2454 | 1265 | 4085 |
| [1-adapter](1-adapter.json) | 5707 | 89261 | 563 / 605 | 2741 | 1323 | 4143 |
| [2-base](2-base.json) | 6316 | 8004 | 519 / 540 | 2566 | 1265 | 4085 |
| [3-adapter](3-adapter.json) | 6116 | 87460 | 569 / 607 | 2686 | 1308 | 4143 |
