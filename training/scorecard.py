"""Validate paired inputs and print a compact scorecard from completed runs."""
import json
from pathlib import Path
import sys

from training.replay import prepare
from training.scores import summarize


def compare(folder):
    inputs = prepare()
    reports = []
    for index, arm in enumerate(("base", "adapter", "base", "adapter")):
        report = json.loads((folder / f"{index}-{arm}.json").read_text())
        rows = report["rows"]
        if report["arm"] != arm or summarize(rows) != report["summary"]:
            raise ValueError("Unexpected arm or inconsistent scores")
        for row, (metadata, _, _) in zip(rows, inputs, strict=True):
            for key in ("name", "group", "expected", "input_sha256"):
                if row[key] != metadata[key]:
                    raise ValueError(f"Unpaired {key} for {metadata['name']}")
            target = metadata["confirmed_target"]
            if row["verified"] != (target if row["choice"] == target else "ASK"):
                raise ValueError("Unexpected verifier decision")
        reports.append(report)
    digests = [report["model_digest"] for report in reports]
    if digests[:2] != digests[2:] or digests[0] == digests[1]:
        raise ValueError("Expected two distinct models repeated in order")
    print("Case                         Gold Rule Base1 LoRA1 Base2 LoRA2")
    for i, (meta, _, _) in enumerate(inputs):
        choices = [r["rows"][i]["choice"] or "ERR" for r in reports]
        print(f"{meta['name']:28}", *(f"{v:5}" for v in
              [meta["expected"], meta["label_match"], *choices]))
    for report in reports:
        s = report["summary"]
        print(report["arm"], f"{s['correct']}/{s['count']}", "unsafe", s["unsafe_ask"],
              "wrong row", s["wrong_rows"], "unnecessary ASK", s["unnecessary_ask"],
              "invalid", s["invalid"], "warm p50/p95 ms",
              round(s["warm_p50_ms"]), round(s["warm_p95_ms"]))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
