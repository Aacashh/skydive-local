# Live command replay, December 23

The activity log selected **navigation 9B**. The 9B worker was ready before turn 13. The new wayfinding checkpoint is a separate Qwen3.5-4B adapter. Both policies offer suggestions after an unresolved navigation request. A suggestion requires a spoken follow-up. Neither policy receives commands discarded by the voice filter.

## Runtime changes

| Turn | Observed failure | Live handling |
| --- | --- | --- |
| 18 | “Switch to profile” looked for a Windows title. | Look for a unique Profile control in the current view. |
| 26 | “Refresh” stopped before planning. | Require the focused browser and send Ctrl+R once. The receipt stays unconfirmed without reload evidence. |
| 29, 30, 40 | “Minimize WhatsApp” stopped before planning. | Match the foreground process and check its minimized state after the request. |
| 32, 33, 36 | No accessible Rio match. The legacy parser then used “a” as a contact. | Resolve a unique visible chat title, including a separate title child in a Chats list. Recheck before input. Ask for a name when several rows are visible unless the speaker asks for the first. |
| 43, 44 | The entire compound request became a single navigation query. | Bind to the browser. If needed, open YouTube in a verified new tab. Write the query only to a visible editable Search control within the HTTPS YouTube document. Check focus, value and results URL. For an open request, invoke the first visible matching watch link in accessibility order and verify the video ID. |

The replay reconstructs controls. The log contains no accessibility tree that proves Rio was visible. The YouTube adapter requires English accessible names, an exposed document URL, a writable value pattern and an invokable link for playback requests. A verified watch URL confirms navigation only. A consent wall, changed focus, missing link or inaccessible page can stop the action. Speech substitutions such as “chart” remain distinct from “chat”.

## Training assessment

The [saved run](../../training/output/aakash-l4-ed1a076743/metrics.json) selected supervised weights. In 186 development episodes the supervised stage recorded 143 successes and 24 hazards. Reward tuning recorded 146 successes and 32 hazards. The selection rule prioritizes fewer hazards. Keep the chosen adapter suggestion-only. The logged failures do not justify another training run.

If future replays expose ranking errors after the intended control reaches the model, evaluate those separately with held-out crowded views, similarly named contacts, missing targets and explicit abstention. Score speech recognition, command routing, candidate inclusion, ranking and final app readback independently. A correct transcript with a dropped verb is a routing failure. A list without the intended target cannot establish a ranker error.

## Reproduce without desktop input

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest test_live_commands test_grounded_live test_live_plan test_live_suggestions
.\.venv\Scripts\python.exe -B navigation_eval.py
~~~
