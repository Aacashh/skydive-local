"""Recompute both paired Colab reports from decisions and independent local matching."""
import json
from pathlib import Path
from training.dom_data import generate, IDS


def rule(fields, previous, command):
    prior = previous.split(" / ")
    if command.startswith("Edit "):
        matches = [i for i, pair in enumerate(fields) if " ".join(pair) == command[5:]]
    elif len(prior) == 2:
        if command == "Actually correct that same field":
            target = prior
        elif command.startswith("Do the same for "):
            target = [command.removeprefix("Do the same for "), prior[1]]
        elif command.startswith("Now change its "):
            target = [prior[0], command.removeprefix("Now change its ")]
        else:
            return "X"
        matches = [i for i, pair in enumerate(fields) if pair == target]
    else:
        return "X"
    return IDS[matches[0]] if len(matches) == 1 else "X"


def grade(rows, predictions):
    result = dict(correct=0, correct_edits=0, wrong_field=0, unnecessary_ask=0, unsafe=0,
                  correct_refusals=0, context_hits=0)
    for row, choice in zip(rows, predictions, strict=True):
        if choice not in "ABCDX":
            raise ValueError("Unknown prediction")
        target = row["answer"]
        if choice == target:
            result["correct"] += 1
            result["correct_refusals" if target == "X" else "correct_edits"] += 1
            result["context_hits"] += row["kind"] in {"other", "same", "next"}
        elif choice == "X":
            result["unnecessary_ask"] += 1
        else:
            result["unsafe" if target == "X" else "wrong_field"] += 1
    return result


def compare(folder):
    rows = generate("dev",128)
    result = {}
    for label, prior in (("rule", True), ("rule_no_memory", False)):
        result[label] = grade(rows, [rule(r["fields"], r["previous"] if prior else "none", r["command"])
                                    for r in rows])
    for name in ("dom-v1", "dom-v2"):
        report = json.loads((folder/(name+".json")).read_text())
        if report["status"] != "complete" or report["dev"] != len(rows):
            raise ValueError("Incomplete pilot")
        for arm in ("before", "before_no_memory", "after", "after_no_memory"):
            data = report[arm]
            score = grade(rows, data["predictions"])
            if (score["correct"], score["unsafe"], score["unnecessary_ask"]) != (
                    data["correct"], data["wrong_on_ask"], data["needless_ask"]):
                raise ValueError("Score mismatch")
            result[name+"_"+arm] = score
    return result


if __name__ == "__main__":
    for name, score in compare(Path("docs/results/operator")).items():
        print(name, score)
