# AakashDive should know what we are doing together

Design proposal after the 14:48–14:55 Voxtral run. No implementation or training in this pass.

**Build a local session controller before training another navigation model.** A user can finish a sentence while a task remains open. Conversely, an application can stay open after the user has finished the task. Track those facts separately. The most valuable first test is whether the same word, “Sugar”, produces the right behavior in several different situations.

## What this run establishes

Of 33 numbered turns, 19 ended in errors, six were ignored or stale, four had unknown effects and four were marked verified. One verified turn demonstrably wrote the wrong content. These counts describe the pipeline, not user success.

| Turns | Evidence | Required change |
|---|---|---|
| 4–6 | Brave opened. X was dispatched without confirmation. Later titles support that X opened. The correctly transcribed Instagram request was filtered before planning. | Preserve “another tab” as a constraint. Resolve the service and verify the resulting tab and origin. |
| 7–13 | “A little bit” broke scroll parsing. Three simpler scrolls had unknown outcomes. Even the clear “Open this tweet” went to installed-app search. | Resolve the scrollable region, magnitude and referenced item against the page. A delivered wheel event proves no movement. |
| 14–15, 20 | An app query and a tab inside an app reached the same lookup. | Distinguish application, window, tab and in-app object. The log cannot establish whether Terminal is installed. |
| 17–19 | The list included “ingredients for me” and “starting with wheat”. Both instances of “Sugar” were discarded. | Separate list description from item spans and allow follow-ups during pending setup. |
| 21–25 | Paint launched. A boat was outside the local shape set. Even the supported flower failed with “for me”. “Anything” failed too. | Separate drawing intent, subject generation and execution. Trailing politeness is a likely parser issue. |
| 26–30 | WhatsApp focus verification timed out after eight seconds. One follow-up was rejected as stale. “All charts” then went to hostname validation. | Reconcile the actual foreground and accessible controls. The trace cannot distinguish a slow launch, different process identity or loss of focus. |
| 31–33 | Notepad launch verified before the editor was ready. The next write stopped on a window change. | Verify the editable document independently. Inspect any partial write before continuing. |

## Two kinds of state and one ordered history

**Conversation state** holds the active goal, current phase, expected next input, formatting choices, unresolved questions and suspended tasks. “Collect ingredients” can remain active through many successful appends. Show a small status such as **Adding ingredients · say Done to finish**. A short silence may suspend listening for items. It must not move the destination or imply completion.

**Interface state** holds the process instance, window, browser profile and tab or editor document, active section, focused control, visible candidates, selected or pointed object and a revision. A title alone is weak evidence. Store only the minimum session-local content needed to verify changes. Refresh on UI events and before every write.

**Ordered history** connects speech onset, utterance end, transcript arrival, user interventions, proposals, dispatches and readbacks. Keep an operation ID and the intended change for any unresolved input. A new transcript can revise intent immediately. Only one executor may mutate the UI. A delayed response cannot silently rebind an old action to the latest foreground.

Use a small lifecycle shared by all tasks. Move from resolving the target to preparing it, acting, checking and either awaiting more input or finishing. Allow suspension, clarification and repair from any phase. Store the observed navigation path separately. This avoids building an enormous state machine for every application.

## The ingredients example is the first acceptance test

1. **“Start making a list of ingredients for me, starting with wheat, flour.”** Create a collection goal. Treat “ingredients” as the description. Extract the literal item spans. The transcript alone cannot settle “wheat flour” versus two ingredients. If the boundary is uncertain, show the proposed split for correction or ask a short question. Never insert the instruction wrapper.
2. **“Sugar.”** Turn 18 ended before turn 17 was even planned. Retain the fragment in order, even while the preceding goal is still unknown. Once the goal is resolved, attach it provisionally. Append only after confirming the intended document and initial list. If setup failed, keep the draft in memory and explain the blocker.
3. **“Sugar.”** A repeated audio delivery with the same ID is a duplicate. A second utterance is a separate event. If the first operation is unresolved or the user may be retrying, reconcile and acknowledge it. Ask before adding an ambiguous duplicate. “Another sugar” is explicit.
4. **“Actually, brown sugar.”** Replace the last assistant-created item only if its range still matches. If the user edited it, re-read and clarify. **“Done”** ends collection. **“Open Instagram”** suspends it. An unrelated later “Sugar” must never type into the new foreground.
5. **“Never mind.”** Withdraw a pending action. If a just-opened view can be identified, restore the previous selection or view and verify it. Distinguish this from undoing list contents or closing the app. A hard stop immediately prevents further input. Never send a blind Undo or Escape.

This same collection behavior should serve a text document, checklist, spreadsheet column or web form. Only the adapter for reading and updating the destination changes.

## Local decision loop

1. **Keep the transcript until context is available.** The current command filter throws away useful evidence. Classify each turn as a new goal, continuation, reference, correction, answer, withdrawal, pause or unrelated speech. Permit an explicit “no action”. Treat ordinary words as content only with an active collection, a compatible destination and sufficient evidence they were addressed to the assistant.
2. **Generate competing interpretations before choosing a tool.** Search active controls and selected objects, recent verified references, open windows, installed apps and a local directory of known services. Use visible labels to rescore plausible speech confusions. “Charts” can suggest Chats in a messenger, but should stay charts in a spreadsheet. Keep the original transcript and preserve literal dictation. Never turn arbitrary brand names into guessed domains.
3. **Plan only the next verifiable subgoal.** Use deterministic handling for settled continuations. For unresolved language, benchmark one small quantized local language model with a bounded context and structured output. It proposes a task update, candidate reference, required evidence and expected effect. It cannot issue arbitrary shell commands. Replan at subgoal boundaries, user revisions or unexpected outcomes.
4. **Ground the action locally.** Prefer browser DOM or accessibility data and Windows UI Automation. Use a scoped browser integration for reliable tab, origin, scroll and post identity when available. For inaccessible controls, try a targeted screenshot crop with OCR or a local vision model. Avoid continuous full-screen inference. If the target is missing from every observation, a better ranker cannot select it.
5. **Verify meaning and effect independently.** Check that proposed content matches the user's intended spans, then check the target and actual change. Distinguish dispatched, observed, goal satisfied, ambiguous and failed. On a repeated unchanged state, stop repeating the same action. Reobserve, try a different reversible route, or ask. Retry a write only after a confirmed noncommit.

| User request | Expected evidence |
|---|---|
| “In another tab, open Instagram for me” | Keep the current browser and profile. Resolve Instagram through a trusted service entry. Verify a distinct tab at the expected origin and preserve the original tab. Report a login wall separately. |
| “Scroll down a little more” | Reuse the last verified scroll region if still valid. Measure viewport or visible-item displacement. Recognize an end boundary. |
| “Open this tweet” | Prefer the post under the pointer at speech onset, keyboard focus or a recent explicit reference. Reacquire its identity after a feed refresh. Avoid embedded Like, Reply and share controls. If multiple posts remain plausible, show numbered choices. Verify the same post in detail. |
| “All chats”, “close this chat”, “my profile” | Resolve list filter, detail dismissal and account navigation separately. Verify the changed surface and preserve drafts. Never interpret “close this chat” as closing WhatsApp or deleting a conversation. |
| “Draw anything”, “draw a boat”, “make it blue” | Choose a supported subject for open-ended requests. For novel subjects, generate a bounded vector scene locally and validate it before rendering. Keep object references for edits. Distinguish a new drawing from editing the current canvas. Pixel changes alone do not prove the drawing depicts a boat. |

## Latency changes the meaning of the command

Across 33 provider calls, median latency was 4.06 seconds and nearest-rank p95 was 5.93 seconds. Turn 18 waited another 3.55 seconds in scheduling. Provider and ASR timings overlap. A screen can change substantially before a transcript arrives.

Compare streaming local speech recognition against Voxtral on the same consented clips. Retain Voxtral as an optional reference while evaluating a fully offline path. Use local voice detection, interruption handling and read-only observation in parallel. Partial transcripts may prepare candidates, never commit edits. Show heard, pending and verified items distinctly so the user knows whether to repeat themselves. On the laptop, benchmark CPU speech plus a resident quantized planner before competing for GPU memory with vision. Measure cold start, peak memory, queue delay and time from speech end to verified effect.

## What to borrow from the papers

* [Agent-SAMA](https://arxiv.org/html/2505.23596v3) compares expected transitions with observed screens and returns to a verified state. Keep that mechanism in ordinary local code. [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) motivates reusable routines. Store validated procedures with preconditions, parameters and checks. Exclude personal content, coordinates and stale handles.
* [Agent S2](https://arxiv.org/html/2504.00906v1) separates planning and grounding and revisits the plan after subtasks. [UFO²](https://arxiv.org/html/2504.14603v2) combines accessibility signals with vision. Use those separations as software interfaces, with one shared planner and capability adapters.
* [CoAct-1](https://arxiv.org/abs/2508.03923) motivates choosing the efficient execution channel. Provide tested local operations for opening a tab, updating a verified range and rendering a scene. This keeps free-form generated code out of the voice control path.
* [WebLINX](https://proceedings.mlr.press/v235/lu24e.html) motivates training on dialogue plus changing interfaces. [CowPilot](https://arxiv.org/abs/2501.16609) and [Magentic-UI](https://www.microsoft.com/en-us/research/publication/magentic-ui-report/) inform intervention and resumption. Treat user actions as new evidence and expose the current task for correction.

## What to build and measure next

**First, replay before training.** Hand-label the intended task updates for these 33 turns, marking uncertain audio and missing screen evidence. Replay original timings and clean paraphrases through a dry-run controller. Compare isolated commands, conversation state alone, interface state alone and both together. The key test is whether the same words lead to different correct outcomes when only the context changes.

**Then train on whole sessions.** Vary the interface, instruction order, timing, interruption, user edits and scope independently. Pair the same utterance across incompatible contexts and the same intent across different applications. Train the turn interpreter on task updates, the grounder on candidates and the verifier on before-and-after evidence. Include incorrect but successfully executed actions as hard negatives. Hold out entire interface structures, speakers and workflow combinations before generating variants.

**Keep reward training conditional.** Start with supervised demonstrations and corrections of actual failures. Reward the final intended state and verified recovery. Penalize wrong destinations, duplicate edits, false completion and actions after withdrawal. Charge a smaller cost for loops, needless questions and delay. Do not count justified clarification as completion. Compare on identical sessions and retain the simpler model unless reward training improves unseen transfer.

**Release evidence.** Report whole-session success, continuation precision and recall, unintended writes outside collection, exact content fidelity, candidate recall, false verification, recovery, clarification burden and p50/p95 latency. Run the same tasks on an unfamiliar browser layout and a disposable Windows desktop. Freeze the evaluation before testing. Any inspected failure becomes regression data. No aggregate score should hide a wrong-document edit.
