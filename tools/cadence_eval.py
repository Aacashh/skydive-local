"""Replay synthetic speech frames into local endpointing and read-only Windows planning."""
import argparse
import json
from pathlib import Path
from threading import Event
import time

from app.runtime_flags import DEFAULT_ENDPOINT_FRAMES

# Each row is an independent intention. Gaps are counts of quiet 32 ms frames.
# Expected plans include literal contents, and count even a premature proposal.
CASES = [
    ("filler", "Um could you open note pad", [], ["open:Notepad"]),
    ("dictation", "Type stop listening", [], ["type:stop listening"]),
    ("list", "Make a list of tea apples and milk", [], ["list:- tea apples\n- milk"]),
    ("followup", "Add bread to that list", [], ["append:- bread"]),
    ("negative", "Please do not close the window", [], []),
    ("chat", "I was going to say open Notepad", [], []),
    ("quoted", "Open Notepad is what she said", [], []),
    ("correction", "Actually open Notepad instead", [], ["replace:open:Notepad"]),
    ("pause", "Never mind", [], ["pause"]),
    ("short", "Open|Notepad", [15], ["open:Notepad"]),
    ("threshold", "Open|Notepad", [16], ["open:Notepad"]),
    ("long", "Open|Notepad", [22], ["open:Notepad"]),
    ("joined", "Open Notepad|new tab", [8], ["open:Notepad", "tab"]),
    ("burst", "Open Notepad|new tab|type hello", [17, 17], ["open:Notepad", "tab", "type:hello"]),
    ("negated_tail", "Close the window|no don't", [12], []),
    ("late_cancel", "Close the window|cancel", [18], ["pause"]),
    ("rewrite", "Type blue|no actually type green instead", [9], ["type:green"]),
    ("abandon", "Open Notepad|never mind", [14], []),
    ("hesitation", "Open|um|Notepad", [6, 10], ["open:Notepad"]),
    ("breath", "Open|Notepad", [14], ["open:Notepad"]),
    ("retraction", "Close the window|never mind", [14], []),
    ("successive", "Open Notepad|new tab", [18], ["open:Notepad", "tab"]),
    ("literal", "Type tea and then coffee", [], ["type:tea and then coffee"]),
]


def frames(script, gaps, wpm, endpoint=DEFAULT_ENDPOINT_FRAMES):
    for i, phrase in enumerate(script.split("|")):
        if i:
            yield from [None] * gaps[i-1]
        for j, word in enumerate(phrase.split()):
            # Alternate shorter and longer words around the nominal rate.
            length = round(60000 / (32*wpm) * (0.8 if j % 2 == 0 else 1.2))
            yield word
            yield from [""] * (length-1)
    yield from [None] * endpoint


def clips(script, gaps, wpm, target, realtime, endpoint=DEFAULT_ENDPOINT_FRAMES):
    import numpy as np
    from app.local_voice import capture
    start = time.monotonic()
    source = iter(enumerate(frames(script, gaps, wpm, endpoint), 1))
    sound, quiet = np.ones(512, np.float32), np.zeros(512, np.float32)
    while True:
        words = []
        def blocks():
            for tick, word in source:
                if realtime:
                    time.sleep(max(0, start + tick*.032 - time.monotonic()))
                if word:
                    words.append(word)
                yield quiet if word is None else sound
        result = capture(blocks(), lambda frame: frame[0], target,
                         lambda _: None, Event(), silence=endpoint)
        if result is None:
            return
        yield " ".join(words), result[1], round(time.monotonic()-start, 3)


def plan(text, target):
    from app.local_voice import command
    from app.windows_direct import contextual_plan
    parsed = command(text)
    if not parsed or parsed == "pause":
        return ([parsed] if parsed else []), None
    prefix = "replace: " if parsed.startswith("replace: ") else ""
    try:
        goals = contextual_plan(parsed.removeprefix(prefix), target, None, set())
    except ValueError as exc:
        return [], "target_changed" if str(exc) == "The selected window changed." else "rejected"
    actions = []
    for goal in goals or ():
        op, arg, *rest = goal.payload
        value = rest[0] if op == "open" else arg
        actions.append(op + (":"+value if value else ""))
    if prefix and actions:
        actions[0] = "replace:" + actions[0]
    return actions, None if actions else "unrecognized"


def main():
    from app.windows_direct import capture_target, installed_apps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="skip wall-clock pacing")
    parser.add_argument("--out", type=Path, default=Path("runs/cadence.jsonl"))
    parser.add_argument("--endpoint", type=int, choices=range(1, 64), metavar="FRAMES",
                        default=DEFAULT_ENDPOINT_FRAMES)
    args = parser.parse_args()
    installed_apps()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf8") as f:
        for wpm in (105, 155, 220):
            hits = 0
            for name, script, gaps, expected in CASES:
                if name in {"breath", "retraction", "successive"}:
                    gaps = [round(g * 155 / wpm) for g in gaps]
                events, actual = [], []
                for text, target, elapsed in clips(script, gaps, wpm, capture_target, not args.fast, args.endpoint):
                    changed = target != capture_target()
                    t = time.monotonic()
                    ops, reason = plan(text, target)
                    events.append(dict(text=text, bound=bool(target), changed=changed, end_s=elapsed,
                                       plan_ms=round(1000*(time.monotonic()-t), 2),
                                       proposals=ops, reason=reason))
                    actual.extend(ops)
                ok = actual == expected
                hits += ok
                print(json.dumps(dict(case=name, wpm=wpm, endpoint_ms=args.endpoint*32, realtime=not args.fast,
                      gaps_ms=[32*g for g in gaps], expected=expected, actual=actual,
                      events=events, passed=ok, dispatched=0)), file=f, flush=True)
                if not ok:
                    print(wpm, name, actual, flush=True)
            print(wpm, hits, "/", len(CASES), flush=True)


if __name__ == "__main__":
    main()
