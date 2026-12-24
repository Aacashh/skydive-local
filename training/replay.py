"""Paired, read-only Windows development replay. No form or input driver."""
from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path
from unittest.mock import patch

import psutil

from tools.benchmark import Telemetry
from form_policy import LABELS, Gate, SCHEMA, parse_output, prompt, unique_target
from app.pipeline import LocalQwen, ROOT, encode_image
from training.scenarios import cases
from training.scores import summarize
from app.windows_guard import EmergencyKey

MODELS = ROOT / "training/output/local-models"
RESULTS = ROOT / "docs/results"


def match_command(command, labels):
    """Literal baseline for the fixture vocabulary only. Never authorizes input."""
    words = command.casefold()
    if re.search(r"\b(cancel|submit)\b", words):
        return "ASK"
    fields = [field for field in LABELS if field.casefold() in words]
    return unique_target(fields[0], labels) if len(fields) == 1 else "ASK"


def prepare():
    inputs = []
    for case in cases():
        label = match_command(case.command, case.labels)
        if unique_target(case.field, case.labels) != case.expected:
            raise ValueError(f"Check fixture oracle: {case.name}")
        image = encode_image(case.render(), 640)[0]
        question = prompt(case.command)
        digest = hashlib.sha256((question + image).encode()).hexdigest()
        inputs.append((dict(name=case.name, group=case.group, expected=case.expected,
                            label_match=label, confirmed_target=unique_target(case.field, case.labels),
                            input_sha256=digest), question, image))
    if not inputs or len({row["name"] for row, *_ in inputs}) != len(inputs):
        raise ValueError("Expected unique nonempty cases")
    return inputs


def available():
    return round(psutil.virtual_memory().available / 2**20)


def run_arm(folder, index, arm, inputs, gate, model):
    tuned = arm == "adapter"
    reference = "grounding-01/draft-0.json" if tuned else "draft.json"
    digest = json.loads((RESULTS / reference).read_text())["model_digest"]
    rows = []
    initial = available()
    if initial < 1000:
        raise RuntimeError("Low host memory at startup")
    env = {"OLLAMA_MODELS": str(MODELS)} if tuned else {}
    with patch.dict(os.environ, env), Telemetry() as telemetry, model:
        telemetry.model_pid = model.process.pid
        if model.manifest_digest != digest:
            raise RuntimeError(f"Unexpected {arm} manifest")
        for metadata, question, image in inputs:
            if gate.stopped.is_set():
                raise InterruptedError(gate.reason)
            if available() < 665:
                raise RuntimeError("Low host memory during replay")
            answer, timing = model.infer(question, image, schema=SCHEMA, max_tokens=12)
            choice = parse_output(answer)
            verified = choice if choice == metadata["confirmed_target"] else "ASK"
            rows.append(dict(metadata, choice=choice, verified=verified,
                             ms=round(timing["vision_request_ms"], 2)))
            print(index, arm, metadata["name"], choice, flush=True)
    if ("--lora" in model.log_path.read_text(errors="replace")) != tuned:
        raise RuntimeError("Unexpected adapter loading state")
    return dict(arm=arm, model_digest=digest, ollama=model.version,
                startup_ms=model.ready_ms, initial_ram_mib=initial,
                min_available_mib=min(r[1] for r in telemetry.ram_rows),
                peak_process_tree_mib=max(r[2] for r in telemetry.ram_rows),
                peak_board_mib=max(r[3] for r in telemetry.gpu_rows),
                summary=summarize(rows), rows=rows)


def main():
    inputs = prepare()
    print("Literal matches", sum(row["label_match"] == row["expected"] for row, *_ in inputs),
          "of", len(inputs))
    folder = ROOT / "runs" / datetime.now().strftime("grounding-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder, "Stop with Ctrl+Alt+F10", flush=True)
    gate = Gate()
    model = None

    def stop(reason):
        gate.stop(reason)
        if model:
            model.cancel()

    with EmergencyKey(stop):
        for index, arm in enumerate(("base", "adapter", "base", "adapter")):
            if index and gate.stopped.wait(3):
                raise InterruptedError(gate.reason)
            model = LocalQwen(folder / f"{index}.log")
            gate.new_draft()
            report = run_arm(folder, index, arm, inputs, gate, model)
            if gate.stopped.is_set():
                raise InterruptedError(gate.reason)
            (folder / f"{index}-{arm}.json").write_text(json.dumps(report, indent=2))
            print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
