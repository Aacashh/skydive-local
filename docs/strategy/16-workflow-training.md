# Phases 4 and 5 · Multi-turn decisions and recovery

Live uses the guarded Windows controller. Both experimental 4B adapters stay offline. A development win qualifies an adapter for more evaluation. It grants no permission to act on a desktop.

## What changed after the Live runs

Five local logs from December 21 included 59 numbered commands in the first two sessions. Of those, 23 returned “No active collection”, 10 had errors, three had unknown effects and one was ignored. Four were marked verified. These are pipeline outcomes. Some fragments were likely unrelated speech. The remaining three files had no numbered commands. Speech startup and capture errors need separate audio testing. No audio, raw transcripts, screen contents or app credentials are part of the training data.

* “Network and Internet” can now match “Network & Internet”. Equivalent Wi-Fi spellings are normalized. Multiple equivalent controls still require clarification. Ambiguous browser names such as “brew browser” trigger a question.
* A title request with no active list prompts for a blank editor. The controller keeps a source reference for one form follow-up. A new turn, a different window or process, or a gap over 15 seconds invalidates it.
* The sunflower request motivated structured drawing plans. The first unconstrained attempts exceeded the stroke budget. The local worker now uses a bounded grammar for paths and predefined geometry for sunflower and boat parts. An invalid plan is discarded in full.

## Use in Live

1. In a disposable test form, show a section named Profile containing static text such as `City: Leeds`. Show a separate Shipping group with an empty field labelled City. Say “Fill city in Shipping from Profile”. Alternatively say “Use Profile for this form”, then “Fill city in Shipping”. Both groups must be in the same focused window. The source and destination labels come from the accessibility tree. There is no clipboard or account search.
2. “Fill the form in Shipping from Profile” requests up to six supported visible blank fields. [The resolver](../../live_forms.py) checks every requested label, source fact and editable ValuePattern before the first write. It rechecks each binding and reads back the exact value through UI Automation. It never invokes Submit. Pages can still react to field changes. Already verified changes remain if a later field fails. Test with fictional data.
3. With Local 9B ready, say “Write a short poem about rain” or “How about you draw me a sunflower?” The model receives the request alone. It returns short text chunks or bounded strokes. The controller uses a fresh Notepad document or Paint canvas. “Type” stays literal. Each text chunk must match the growing draft. Geometry, stroke lengths and colors are validated before drawing. File or pixel checks cannot judge artistic fidelity. New subjects can still fail validation. Pause with F8 to stop further input.

## Design choices

| Research or prior evidence | Implementation |
| --- | --- |
| [WebLINX](https://proceedings.mlr.press/v235/lu24e.html) | Each decision sees earlier instructions, selected steps and changing observations. Target records compete with similar alternatives. |
| [Agent S2](https://arxiv.org/abs/2504.00906) and [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) | Delegate composition to the larger local model. Encode reusable drawing operations and form preconditions in local code. |
| [Agent-SAMA](https://arxiv.org/abs/2505.23596) and [the recovery proposal](08-navigation-research.md) | Compare expected and observed effects. A delayed edit and a dropped edit initially look alike. A retry needs independent evidence of noncommit. |
| [Previous navigation results](09-navigation.md) and [Phase 3 handoff](13-local-inference.md) | Start from the original [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). Keep separate supervised and reward checkpoints with the same validation and test sessions. |

## Training and evaluation

[The generator](../../training/workflow_env.py) separates six training worlds, two development worlds and three test worlds before sampling. Each world has its own source names, field pair, record vocabulary and layout descriptor. The five task families are forms, lists, recovery, creative delegation and navigation. Each session presents two or three four-way decisions. Alternative order is randomized. Cancellation is a negative proposal test. The real stop signal bypasses the policy.

[The trainer](../../training/workflow_train.py) uses NF4 with rank-8 LoRA, 320 supervised updates and 160 reward updates. Each update consumes a session. The objective computes the expected return over four actions at each step. Only the correct decision continues to the next observation. A wrong write costs 5, a duplicate or false completion 4, and a write after withdrawal 6. The reward includes a small step cost, discount and supervised regularizer. A justified clarification earns less than successful completion. This is a finite decision tree with scripted evidence. It cannot establish open-ended desktop performance.

Evaluation uses 80 development and 160 test sessions. A reward candidate needs strictly more correct development sessions and zero counted dangerous proposals. Test predictions are retained for paired auditing. Counts stop at the first bad decision. The completed, verified and clarified categories are disjoint. Only verified sessions require an explicit final verification decision. Layout labels and vocabulary vary, but task templates are shared. Assess real microphone timing, independent Windows readback and unseen applications before promotion. The adapters are four-choice policies, separate from the Live GGUF selector.

## Reproduction

Run from the repository root. The first four commands have no paid runtime. The browser probe uses headless Chrome on three offline HTML layouts through a DOM adapter. The Windows tests use simulated UIA controls.

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest test_workflows training.test_workflow
.\.venv-training\Scripts\python.exe -B -m unittest training.test_workflow
.\.venv\Scripts\python.exe -B -m training.workflow_browser
.\.venv\Scripts\python.exe -m training.workflow_colab
~~~

Each command below requests one billable Colab GPU. Windows tries A100 then L4 with seed 217. WSL adds T4 as a final fallback with seed 631. Use the CLI account configured in each environment.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m training.workflow_colab --start
wsl -d Ubuntu -- python3 -u -m training.workflow_colab --start
~~~

The launcher reads HF_TOKEN from the environment or the parent workspace's .env. A separate temporary file supplies the worker environment. The worker deletes that file before starting the trainer. Only the allowlisted code, dependency list and run parameters enter the source archive. The trainer saves after the first update and every 40 updates. The host validates downloaded archives in `training/output/<session>/`. Keep the launcher and network running for downloads and release. The runtime also has a three-hour watchdog. A partial checkpoint contains adapter weights and metrics. It lacks optimizer state for an exact restart.

After completion, run `python -m training.workflow_report training/output/<session>/output.zip` for the paired counts and weight hashes. The report checks the pinned base, source digests, test decisions and development selection. Keep partial runs outside comparisons.
