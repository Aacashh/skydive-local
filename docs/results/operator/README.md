# AakashDive browser operator · 17 December 2026

[Mouse replay](mouse-demo.gif) · [Saved Mistral plan](sailboat.json) · [Rendered canvas](sailboat.png) · [Editable SVG](sailboat.svg)

Two supervised Qwen3.5-4B LoRA pilots ran on separate Colab T4 sessions. Both adapters were retrieved and the sessions terminated. Both used seed 42, FP16, final eight language MLP layers, rank 16, alpha 32, batch four and AdamW at 0.00005. The loss is over A/B/C/D/X next-token logits. X means ask or refuse. This is structured DOM selection. Neither adapter learned mouse motion or generated the recorded drawing.

The browser rendered owned JavaScript forms with 512 training prompts from five app families and 128 development prompts from three different families. A prompt contains four shuffled section/field pairs, a last verified edit and a request. Half require X. The development templates and task vocabulary overlap training. DOM layout differences are removed by serialization. The second run adds match and duplicate indicators derived from the visible labels and context, and increases training from one to four epochs. These two changes are confounded.

| Method | Overall /128 | Valid correct /64 | Wrong field | Unneeded ASK | Guessed on ASK /64 | Context correct /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 base | 30 | 27 | 37 | 0 | 61 | 19 |
| [V1 trained](dom-v1.json) | 67 | 3 | 1 | 60 | 0 | 3 |
| V2 base | 22 | 22 | 42 | 0 | 64 | 15 |
| [V2 trained](dom-v2.json) | 99 | 36 | 19 | 9 | 1 | 33 |
| V2 trained without memory | 79 | 16 | 7 | 41 | 1 | 10 |
| Template rules | 128 | 64 | 0 | 0 | 0 | 48 |

The rule is a control written for the known grammar. Its score cannot be extrapolated to free-form instructions. V2 got only 3/16 direct selections correct. Its 19 wrong targets and one guess on a missing field block deployment. The app uses validated structured operations and mouse trajectories. Run `python -m training.dom_scorecard` to recompute. For new datasets run `python -m training.dom_data` and repeat with `--relations` in a fresh checkout with Chrome. From WSL, `python3 training/dom_colab.py SESSION_NAME dom-v2` provisions a billable T4. Use a new unique session name. The download and teardown path is automatic.

The [workspace regression](../../../workspace_check.py) uses actual browser mouse events in a temporary Chrome profile and checks a painted pixel, preserved shapes, interruption and recovery, undo, cross-turn memory, steps across tabs, file erasure and SVG export. [Demo capture](../../../demo_capture.py) replays the stored synthetic planner response offline and samples every fourth mouse move. Playback speed is illustrative. The custom boat has imperfect proportions and a gap above the water. No ordinary Windows desktop or third-party browser tab was driven.
