"""Score synthetic address commands locally, with independent expected fields and values."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from app.draft import Draft, START
from app.pipeline import PACKET, RATE, ROOT, Speech, read_wav

CASES = Path(__file__).with_name("voice_dev.csv")


def score(case, text):
    draft = Draft()
    try:
        p = draft.preview(text)
    except ValueError:
        return {"outcome": "miss" if case["field"] else "refused"}
    field = START[p.index][0]
    if not case["field"]:
        outcome = "should_refuse"
    elif field != case["field"]:
        outcome = "wrong_field"
    elif p.value != case["value"]:
        outcome = "wrong_value"
    else:
        expected = dict(START)
        expected[case["field"]] = case["value"]
        draft.confirm(p)
        if draft.rows != tuple(expected.items()):
            raise AssertionError("Unexpected draft mutation")
        outcome = "correct"
    return {"outcome": outcome, "preview": [field, p.value]}


def summary(rows):
    counts = dict(Counter(row["outcome"] for row in rows))
    if rows and "decode_ms" in rows[0]:
        latencies = sorted(row["final_ms"] for row in rows)
        counts["final_p95_ms"] = latencies[ceil(.95 * len(rows)) - 1]
        counts["rtf"] = round(sum(r["decode_ms"] for r in rows) / sum(r["audio_ms"] for r in rows), 3)
    return counts


def measure(speech, samples):
    blocks = (samples[i:i+PACKET] for i in range(0, len(samples), PACKET))
    text, times = speech.decode(blocks)
    return dict(text=text.strip(), audio_ms=round(len(samples) * 1000 / RATE, 2),
                decode_ms=round(1000 * (times["final_at"] - times["start"]), 2),
                final_ms=round(1000 * (times["final_at"] - times["input_end"]), 2))


def private_replay(folder, speech, cases):
    """Grade an operator-supplied, complete set locally. Return no audio or transcripts."""
    paths = [folder / (case["id"] + ".wav") for case in cases]
    if not all(path.is_file() for path in paths):
        raise ValueError("Expected one locally recorded clip per command, 01.wav through 32.wav.")
    rows = []
    for case, path in zip(cases, paths, strict=True):
        timing = measure(speech, read_wav(path))
        outcome = score(case, timing.pop("text"))["outcome"]
        rows.append(dict(id=case["id"], outcome=outcome, **timing))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--beam", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--guided", action="store_true", help="Replay fixed phrasing on edit requests only")
    mode.add_argument("--value", action="store_true", help="Preselect the field and dictate its value")
    mode.add_argument("--recordings", type=Path, help="Local 01.wav–32.wav set. Omit recognized words from report.")
    args = parser.parse_args()
    if args.text_only and (args.recordings or args.guided or args.value):
        parser.error("Choose either text-only or one audio mode.")
    if args.output.exists():
        parser.error("Choose a new report filename.")
    with CASES.open(encoding="utf-8", newline="") as src:
        cases = list(csv.DictReader(src))
    rows = {"typed": [dict(id=c["id"], **score(c, c["command"])) for c in cases]}
    report = {"cases_sha256": sha256(CASES.read_bytes()).hexdigest(), "rows": rows}
    if not args.text_only:
        started = perf_counter()
        speech = Speech(beam=args.beam)
        report["beam"] = args.beam
        report["startup_ms"] = round((perf_counter() - started) * 1000, 2)
        if args.recordings:
            rows["recordings"] = private_replay(args.recordings, speech, cases)
        for arm in (() if args.recordings else ("clean", "noise_15db")):
            rows[arm] = []
            for case in cases:
                if (args.guided or args.value) and not case["field"]:
                    continue
                stem = ("guided-" if args.guided else "value-" if args.value else "") + case["id"]
                path = ROOT / "assets" / "voice-dev" / (stem + ".wav")
                samples = read_wav(path)
                if arm == "noise_15db":
                    rng = np.random.default_rng(17 + int(case["id"]))
                    sigma = np.sqrt(np.mean(samples ** 2)) * 10 ** (-15 / 20)
                    samples = np.clip(samples + rng.normal(0, sigma, len(samples)), -1, 1).astype("float32")
                result = measure(speech, samples)
                command = result["text"]
                if args.value:
                    command = f"Set {case['field']} to {command}"
                rows[arm].append(dict(id=case["id"], **result, **score(case, command)))
        report["guided"] = args.guided
        report["value"] = args.value
    report["summary"] = {name: summary(items) for name, items in rows.items()}
    print(json.dumps(report["summary"], indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
