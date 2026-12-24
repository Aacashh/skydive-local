# Local 9B suggestions in Live

Run **Start AakashDive Live.cmd**. Activity shows when the local model is warming or ready. [Live now defaults to local speech](15-voice-switching.md). Local ranking needs no API key. The normal Windows launcher and typed preview do not start the model.

Say “Where can I read the messages I sent?” in a mail view. If the assistant suggests Sent, say “Show Sent” to navigate. The second request goes through ordinary exact matching on a fresh accessibility scan. Saying yes does not authorize a click. If the proposed name looks wrong, ignore it or name another target.

## Routing

- The [session](../../conversation.py) handles lists, draft review, cancellation and short split commands first. “Show” or “Find” can join a compatible fragment within 2.5 seconds in the same window and process.
- [Live routing](../../live_plan.py) keeps app launches, direct commands, pointer references, scrolling and exact names on the existing route. Questions beginning with “Where can I”, “How do I” and similar phrases return information only. The 9B model helps with unmatched multiword navigation requests. It does not plan arbitrary tasks, edit documents or send messages.
- A complete set of one to eight eligible visible navigation labels goes to the [local selector](../../local_suggestions.py). It skips risk terms, long or nonprintable labels and oversized candidate sets. It does not truncate away potential duplicates. It sends no screenshots, prior conversation or desktop handles. One constrained letter names a label or declines. A changed view, nonunique match or stop prevents a suggestion. Users may still need to point or name the control on dense screens.
- The [worker](../../local_llama.py) runs a private authenticated loopback server using the installed Ollama CUDA 12 llama-server binary. See [weights and measurements](13-local-inference.md). It uses one slot, Q8 KV, 4,096 context, no projector or reasoning, a short prompt and a one-token output. The readiness request exercises the same grammar. Ranking has a 1.2 second socket timeout and discards late answers. While warming, missing weights, low GPU headroom or worker failure leave deterministic commands available. F8 pauses and unloads weights. GUI-Owl disables Qwen until you deselect it and resume. Ctrl+E or normal exit closes the worker.

## Verification

Run from the project root. The first command uses synthetic control trees and the actual GPU model. Neither command starts listening or operates the desktop.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m training.live_replay
.\.venv\Scripts\python.exe -B -m unittest test_live_suggestions test_live_plan test_conversation test_review_integration test_activity test_contextual test_windows_direct test_operator test_local_voice test_shadow_rank training.test_phase3_choices
~~~

The final 14-clip replay suggested Sent, Calendar after a split request, and Bookmarks. It asked for clarification for duplicate Bookmarks and a missing cellular-usage control. A message draft could be reviewed, then disappeared after cancellation. Five local requests measured 153, 147, 129, 152 and 150 ms. Three follow-up exact routes took 0.10–0.19 ms with simulated UIA. These timings exclude audio, real accessibility scans, host actuation and cold startup. The earlier [48-case comparison](13-local-inference.md) still shows six wrong choices for 9B, which is why the model only proposes a label.
