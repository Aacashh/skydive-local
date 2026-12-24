# Live speech handoff review

Run from 16:08:38 to 16:12:06, Voxtral Realtime 3, local planning only. Follow-up to [conversational workflows](10-conversational-workflows.md). Evidence comes from the activity log, current code and a read-only replay of the nonempty transcripts through Session.resolve. The replay used a synthetic editor identity, simulated the failed readback on #11 and skipped #15 as the panel did. No original audio, screen recording or document readback was available.

**The unit of work should be a user intention, which can span several audio clips or share one clip with another intention.** Live streams audio, then treats each final transcript as a standalone request unless it fits a narrow list grammar. Most failures in this run happened before any Windows tool ran. This trace covers speech to text (STT) and command handling. It contains no evidence about spoken output (TTS).

## Accounting for all 19 clips

| Last stage reached | Clips | Count |
|---|---|---:|
| No usable final text surfaced | 3–5 | 3 |
| Session returned a message without planning | 1, 2, 6, 8–10, 13, 16, 18 | 9 |
| Panel suppressed a queued command after an unverified effect | 15 | 1 |
| Planning or target checks failed before tool execution | 12, 17, 19 | 3 |
| Tool ran, effect unconfirmed | 11, 14 | 2 |
| Effect verified | 7 | 1 |

These are clip counts. Several clips appear to belong to the same request. The only verified effect was opening an app. This does not measure recognition accuracy or whole-task success.

## Turn-level findings and replay expectations

| Turns | Observed failure | Expected behavior |
|---|---|---|
| 1–2 | “Open” and “Notepad.” arrived separately. The verb was rejected and the noun reached the inactive-list fallback. #2 waited 2,419 ms for ordered consumption. | Retain a pending open intent with an empty target. Fill it once from a compatible next clip using speech timing. Never launch from an isolated noun. |
| 3–5 | “No supported command” with successful timing spans and no Speech text. The conversational callback suppresses that reason for nonempty finals, so this path indicates empty or whitespace results. | Record empty final separately from parser rejection. Without audio we cannot tell silence, a clipped utterance and recognition failure apart. |
| 6–7 | “Notepad, open Notepad” failed. “Open Notepad” succeeded. | Treat repeated target plus imperative as a possible self-repair. Preserve negation and quoted content. Execute once. |
| 8 | A gaming PC list request included a request for suggestions. No collection was started. | Preserve both intentions. Clarify what names the user wants if ambiguous. Keep suggested content separate from authorized edits. |
| 9–10 | “Let's start a list…” missed the anchored starter grammar. The next “Starting with weed flow…” had no task to continue. | Establish a collection and separate the item from the destination instruction. “Wheat flour” is a hypothesis from context. Clarify the sound-alike before writing. |
| 11 | “Start a new list in the open Notepad” produced the literal draft item “in the open Notepad”. Input was attempted and verification timed out after 2,056 ms. | Resolve the destination and prepare an empty list. There are zero dictated items. No text input is warranted. The log cannot establish whether the wrong text appeared. Reconcile any earlier attempt before resuming, including checking that its meaning is still authorized. |
| 12–13 | A title and bullet formatting request suspended the blocked list and fell through to the generic planner. “Below” then had no active collection. | Attach title, layout and placement to the unresolved list. Keep the prior write blocked until checked. Never insert “Below” as content. |
| 14–15 | WhatsApp focus verification expired after 8,052 ms. A correctly transcribed scroll was queued, then discarded. | Retain the dependency briefly. Reobserve the requested surface and check for intervening user changes. Execute once only with fresh evidence and a valid deadline. Otherwise explain the missing focus. |
| 16–18 | “Slow down on charts” failed. A chat request hit a focus guard. An app-prefixed new-chat request was rejected. Two different contact names appeared. | Consider “scroll down on chats” only with supporting UI evidence. Distinguish opening an existing conversation from starting a new one. Resolve the intended contact before drafting. |
| 19 | “Start typing a new message. Hello, everyone.” was routed to installed-app lookup. | Produce a draft-message intent with literal body “Hello, everyone.” Keep it pending until the recipient and composer are verified. No send authorization. |

## What actually reached the model

* [local_voice.py](../../local_voice.py) starts a separate streaming worker per locally detected clip. The default endpoint is 16 quiet frames of 32 ms each. A thinking pause can split a request. The exact silence lengths in this run are unknown.
* [mistral_realtime.py](../../mistral_realtime.py) sends English audio with a fixed vocabulary hint. Text deltas are consumed without being passed downstream. Only the final text reaches the ordered decoder. A new clip has no previous sentence or task context in its transcription session.
* [desktop_operator.py](../../desktop_operator.py) and [conversation.py](../../conversation.py) apply command checks and session rules before planning. Unrecognized phrases often return “No active collection” even when they are unrelated to lists. The replay reproduced all nine pre-planning outcomes. The session can suspend a task before establishing whether the new request modifies it.
* The log's “Mistral request” is speech recognition. Local-only mode passes an empty planning key. The paths in [windows_direct.py](../../windows_direct.py) and [native_plan.py](../../native_plan.py) use deterministic rules here. There is no general local language model interpreting these turns. Enabling cloud planning alone would still miss the early exits.

## Proposed handoff before the next training run

1. **Keep a short-lived utterance buffer.** Store clip IDs, monotonic speech times, raw finals, onset target and a revision. Use partials for display, preparing interpretations and pausing pending work. Require final text for ordinary execution. Keep emergency stop independent. Process a complete request immediately. For incomplete requests, use a short grace period based on speech onset and whether another clip is already in flight. Discard pending joins on cancellation, incompatible targets, unrelated instructions or expiry.
2. **Interpret before routing.** Handle clear local commands cheaply. Send unresolved, compound or conflicting turns to a bounded local semantic interpreter before rejection or suspension. Include the current raw text, compatible prior fragments, task phase, expected slots, unresolved effects, recent verified references and a small set of relevant UI candidates. Keep quoted text separate from proposed recognition corrections. Avoid uploading desktop context to STT.
3. **Return a structured task update.** Include source clip IDs, relation to the current task, intent, destination, literal content spans, formatting, missing evidence and proposed next step. Allow clarification and no action. Validate against the original words and current UI before dispatch. The interpreter cannot emit keystrokes or override a blocked write.
4. **Separate interpretation order from execution order.** New evidence can revise a pending proposal while an earlier operation is being verified. Keep one writer, invalidate stale revisions and reconcile uncertain effects. Check withdrawal and safety signals without waiting for older normal work to finish.

Example handoff for #11, abbreviated. The editor still needs independent validation.

```json
{
  "clips": [11],
  "raw": "Start a new list in the open Notepad.",
  "context": {"previous_topic": "ingredients", "verified_editor": false},
  "proposal": {
    "intent": "start_collection",
    "destination_phrase": "in the open Notepad",
    "literal_items": [],
    "next_step": "check_editor",
    "write_authorized": false
  }
}
```

## Timing and release checks

The 19 logged Provider spans had a median of **3,302 ms** and a maximum of **5,151 ms**. [ActivityTrace](../../activity_window.py) labels the beginning of that span “Mistral request started”. In this path the socket worker has already started. The span measures the ordered decoder waiting for the result, nested inside ASR. It excludes time already spent streaming and any earlier queue wait. The 480 ms setting is a streaming target. These measurements cannot establish end-to-end speedup or isolate network delay.

Record speech onset, last voiced frame, local endpoint, socket ready, first audio sent, first delta, final arrival, ordered release, interpreted revision, dispatch and verified effect using one monotonic clock. Correlate by clip and intent ID. Record categories and timings without storing private audio or message bodies by default.

Replay the cases above with split and joined speech, delayed finals, cancellation between fragments, an intervening window switch and partial edits. Include negative controls such as an isolated “Notepad”, literal dictation containing “open”, and “charts” in a spreadsheet. Score intended task updates, wrong merges, dropped continuations, unintended writes and speech-end-to-effect latency. Confirm #11 with a disposable editor and compare consented audio on identical clips before attributing remaining failures to the STT model.
