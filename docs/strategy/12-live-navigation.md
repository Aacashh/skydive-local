# Live speech and interface handoff

**Update** · [Live now uses a background 9B worker for read-only navigation suggestions](14-live-suggestions.md). The original measurements and behavior below predate that integration.

The Live and Windows voice paths now process split utterances and accessible controls. Typed previews retain the existing command planner. See [the trace review](11-live-speech-handoff.md) for the failure cases.

## Try it

1. Open Live. Say “Open”, pause briefly, then “Notepad”. A second clip must start within 2.5 seconds of the first endpoint in the same window and process. A cancellation or a separate complete command clears the incomplete verb.
2. With a blank supported editor focused, say “Let's start a list of ingredients”, “Make the title of the list, ingredients and then start bullet points”, “Below”, “Sugar”, “Actually, brown sugar”, “Done”. A destination phrase like “in the open Notepad” should produce zero items. A multi-sentence first item can prompt for repetition.
3. In a supported browser try “In another tab, open Instagram for me”. Check that the original tab is still available. Live checks tab count, an empty focused address control and the HTTPS host. A browser hiding the scheme can leave the result unconfirmed. Plain service requests use a small trusted directory and the system URL handler. Delivery alone remains unverified.
4. Point to a visible link, then say “Open this link”. Try “Show Reports” with one visible Reports link or tab. Duplicate names should stop. A verified exclusive selection may support “go back” for 12 seconds without intervening input. This is not a general browser history command.
5. Point inside a scrollable region. Say “Scroll down a little bit”. Verification needs a measurable accessibility scroll percentage change.
6. In a messaging view try “Open chat with” followed by a unique visible name. “Start typing a new message. Hello, everyone.” holds a preview in memory. Say “Show draft” to review. It does not type or send. Never mind and pausing clear the message preview.

## How it works

* Speech previews update display only. Ordered final clips own execution. A final stop can interrupt ordinary queued work. Activity reports time to first delta, local endpoint to worker result and result to ordered release. The provider span still measures the decoder's wait.
* The same accessibility reader covers native controls and browser content through Windows UI Automation. It bounds scans to 600 nodes, depth 22 and about three seconds between checks. It excludes password controls and suppresses edit values. A fresh scan checks identity, label, selection, bounds and scope before dispatch. Reference resolution uses the pointer at voice onset, focus, selection and the last verified navigation reference. A click without selection evidence remains unverified.
* Live no longer starts Ollama or uses Qwen for command interpretation. The retired CPU path took 23.35 seconds to warm and 8.79–10.97 seconds per test prompt. The 15-second speech expiry still applies. Session rules and visible-label matching handle commands such as “Show the row called Reports”. Unresolved instructions require clarification. Free-form suggestions are unavailable. Cloud speech and optional Auto planning retain their separate settings.

## Evidence and limits

Run the regression tests with `.venv/Scripts/python.exe -B -m unittest test_live_plan test_conversation test_review_integration`. They exercise synthetic control trees and mocked dispatch. A read-only native button fixture and an isolated offline Chrome page exposed the expected labels. A Tk widget exposed an empty name. The Chrome scan found 67 controls in about 0.34 seconds. These probes did not drive a real user session.

There is no general DOM attachment, OCR fallback, or guarantee that a site exposes posts, contacts, scroll state or the browser address bar. An unnamed control, an inaccessible custom canvas, an ambiguous match or a changed view can still block a request. The runtime has no general multi-step web search or automatic message sending capability. No training was run.
