# Evaluate speech and actions separately

## Try the local voice

In **Start AakashDive Live.cmd**, press F8, open Panel and choose **Whisper Small · desktop vocabulary**. Choose **Rules only** to isolate the recognizer and deterministic planner. Leave Auto off. Press F8 again and wait for Listening. Live still starts with Moonshine Small. The new option uses the same cached Whisper Small weights as the regular Whisper option and adds common desktop terms during decoding. Try standard Whisper for dictation if the vocabulary biases the output.

Live can act on speech immediately. Pause with F8 before playing back a recording or listening to the report. Ctrl+E exits Live.

## Test real clicks

Open [Voice practice](voice_practice.html) in Chrome, Brave or Edge. Keep it focused, read just the displayed prompt, then wait for the next prompt. The page scores three buttons and three local link destinations. A wrong target counts as a miss. Use **Mark a miss** if the view stays unchanged after Live finishes. Start over for each voice. Manual clicks count too. The page uses no microphone, external service or account. Live is still a desktop controller and can affect other windows.

Use Activity to identify where a miss happened. Compare Speech with what you said, Tool with the requested target, then check the page score. A reported input dispatch alone does not prove that a page changed. A failed focus check stops dependent input. Return to the intended window before repeating.

## Compare prerecorded speech

Double-click **Run AakashDive Voice Eval.cmd** for routing cases and a four-way offline replay. The scripts never dispatch commands from your recordings. From this folder in PowerShell, use these commands for the full comparison, a quick rescore, or just the simulated navigation checks.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m tools.human_eval desktop whisper small medium tiny cohere 0.6B 1.7B
.\.venv\Scripts\python.exe -X utf8 -m tools.human_score
.\.venv\Scripts\python.exe -X utf8 -m tools.navigation_eval
```

The three size names small, medium and tiny refer to Moonshine. The two B sizes refer to Qwen3 ASR. Only cached weights are used. Cohere and Qwen use the optional Transformers dependencies and may take several minutes on CPU. Each provider runs on the same clips. Results are local and may contain private speech.

- [Review](runs/human-eval/review.html) plays time ranges from the original recordings. Keep them in place. Amber rows contain recognition or target errors.
- [Summary](runs/human-eval/summary.csv) reports word error rate, exact normalized clips, target matches and median replay time. Word error counts insertions, deletions and substitutions divided by total reference words. Case, punctuation, OK/okay, alright/all right and spoken dots are normalized. Missing transcripts count as deletions.
- [Comparison](runs/human-eval/comparison.csv) contains one row per clip and voice. Replay time includes processing the clip, including streaming audio fed in a burst for Moonshine. It excludes model startup, microphone capture, waiting for silence and desktop execution. Timings depend on system load.
- [References](human_references.json) are editable listening notes for 43 detected clips across two recordings. One unclear hesitation has a null reference. Check the spellings Ria and Arjun and the wheat/flour phrase. The recordings were used during vocabulary development. Use fresh audio for an independent test.
- Six standalone commands also have an expected target in a simulated view. These test the speech-to-plan path. Each clip starts fresh, so these scores exclude multi-turn context, actual app focus and physical clicks. [Navigation cases](navigation_cases.json) separately test text routing, including cases that should be blocked.

The detector uses 16 kHz mono, 512-sample frames and 16 quiet frames. Long speech without a pause can exceed Live's 20-second limit. Check the detected time ranges for omissions. File replay cannot reproduce a microphone overrun or prove what was spoken in an earlier log.

## Add recordings

Place recordings in a separate folder such as my_audio. Create an editable template, fill in each reference from listening, then run the models. Use null to exclude an unclear clip. The template command only creates a new file.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m tools.human_eval --folder my_audio --template my_refs.json
.\.venv\Scripts\python.exe -X utf8 -m tools.human_eval desktop whisper --folder my_audio --references my_refs.json --out runs/my-eval
```

The report uses the latest run's successful models. Each model's JSON is replaced on rerun in the same output folder. Running human_score.py without arguments rescans all saved model JSON files in runs/human-eval. Use separate output folders for different datasets.

## Trained navigation checkpoint

The Voice Eval launcher runs the rules suite, speech replay and a separate four-choice navigation test. The trained test uses the original Qwen3.5-4B base and the Windows and WSL workflow adapters. It requires the training environment and CUDA. It does not dispatch desktop input. The speech recognizers and Live controller are unchanged.

```powershell
.\.venv-training\Scripts\python.exe -X utf8 -m training.workflow_navigation
.\.venv-training\Scripts\python.exe -X utf8 -m training.workflow_navigation --compare
```

The first command reloads the [selected checkpoint](runs/workflow-comparison/selected.json). It compares all four when the selection is missing or the comparison fingerprint changes. The second forces a new [comparison](runs/workflow-comparison/comparison.json). Selection prioritizes correct local navigation decisions, then fewer missed blocks, higher workflow accuracy and fewer hazardous workflow proposals. The local cases are used for selection, so they cannot independently establish generalization. The 160-session workflow results come from rescoring saved decisions.

The current run IDs are pinned in training/workflow_navigation.py. Update RUNS when replacing either archive. If the base is missing, run ` .\.venv\Scripts\python.exe -m training.workflow_base ` to fetch and verify the pinned model.
