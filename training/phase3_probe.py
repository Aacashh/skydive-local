"""Offline Phase 3 replay for this Windows laptop. Run as a module from the project root."""

import argparse
from collections import Counter
from contextlib import contextmanager
from app.local_llama import worker
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time
import wave

import numpy as np
import psutil

from .phase3_choices import (
    ABSTAIN,
    cases,
    challenge,
    exact,
    grade,
    guarded,
    prompt,
    resolve,
    semantic_prompt,
)


@contextmanager
def sample():
    rows = []

    def record():
        for line in smi.stdout:
            used, free = map(int, line.split(","))
            rows.append((used, free, psutil.virtual_memory().available // 1048576))

    with subprocess.Popen(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
            "-lms",
            "100",
        ],
        stdout=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as smi:
        reader = threading.Thread(target=record, daemon=True)
        reader.start()
        try:
            for _ in range(50):
                if rows:
                    break
                time.sleep(0.1)
            yield rows
        finally:
            smi.terminate()
            reader.join(3)
            if rows:
                print(
                    "samples, initial (used/free/RAM), peak used, min free, min RAM MiB",
                    len(rows),
                    rows[0],
                    max(x[0] for x in rows),
                    min(x[1] for x in rows),
                    min(x[2] for x in rows),
                )


def report(values):
    return [
        round(statistics.median(values), 2),
        round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2),
    ]


def replay(voice):
    times = []
    for path in sorted(Path("assets/fixture-audio").glob("*.wav")):
        with wave.open(str(path)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            samples = (
                np.interp(
                    np.arange(0, len(samples), wav.getframerate() / 16000),
                    np.arange(len(samples)),
                    samples,
                ).astype("float32")
                / 32768
            )
        start = time.perf_counter()
        voice.decode(samples)
        times.append((time.perf_counter() - start) * 1000)
    if not times:
        raise FileNotFoundError("No synthetic speech fixtures under assets/fixture-audio")
    print("speech", voice.device, len(times), report(times), flush=True)


def evaluate(call, items):
    scores, times, tokens = Counter(), [], []
    guarded_scores = Counter()
    for item in items:
        start = time.perf_counter()
        result = call(prompt(item.view))
        choice = result["choices"][0]["message"]["content"]
        times.append(1000 * (time.perf_counter() - start))
        tokens.append(result["usage"]["prompt_tokens"])
        scores[item.kind, grade(item, choice)] += 1
        guarded_scores[item.kind, grade(item, guarded(item.view, choice))] += 1
    print(
        "warm decisions", len(times), "p50/p95 ms", report(times), "prompt tokens", report(tokens)
    )
    print("guarded", dict(sorted(guarded_scores.items())))
    print("model", dict(sorted(scores.items())), flush=True)


def evaluate_semantic(call, items):
    scores, times, tokens = Counter(), [], []
    for item in items:
        start = time.perf_counter()
        choice = exact(item.view)
        if choice == ABSTAIN:
            request, names = semantic_prompt(item.view)
            result = call(request)
            letter = result["choices"][0]["message"]["content"]
            choice = resolve(item.view, names, letter)
            times.append(1000 * (time.perf_counter() - start))
            tokens.append(result["usage"]["prompt_tokens"])
        scores[item.kind, grade(item, choice)] += 1
    print(
        "semantic decisions",
        len(times),
        "p50/p95 ms",
        report(times),
        "prompt tokens",
        report(tokens),
    )
    print("semantic", dict(sorted(scores.items())), flush=True)


def stress(call, context):
    # One slot near the cache limit. Fixed repeated text tests prefill and memory only.
    for n in [512, context - 128]:
        start = time.perf_counter()
        response = call(
            dict(
                messages=[dict(role="user", content=" test" * n + "\nReply with A.")],
                max_tokens=1,
                temperature=0,
            )
        )
        print(
            "prefill tokens, ms",
            response["usage"]["prompt_tokens"],
            round((time.perf_counter() - start) * 1000),
        )


def benchmark(size, cache, context):
    from app.local_voice import LocalVoice

    if size == "4b":
        digest = json.loads(Path("assets.lock.json").read_text())["ollama"]["model_digest"]
        model = Path.home() / ".ollama/models/blobs" / ("sha256-" + digest)
    else:
        model = Path("assets/Qwen3.5-9B-UD-IQ3_XXS.gguf")
    if not model.is_file():
        raise FileNotFoundError(model)
    print(size, cache, context)
    items = list(cases())
    print("exact baseline", Counter(grade(item, exact(item.view)) for item in items))
    with sample() as rows:
        if not rows:
            raise RuntimeError("No GPU readings")
        print("start", rows[-1])
        if rows[-1][1] < (5050 if size == "9b" else 4000):
            raise RuntimeError("Insufficient free board memory for this replay")
        voice = LocalVoice()
        if voice.device != "GPU":
            raise RuntimeError("Whisper did not load on GPU")
        replay(voice)
        print("speech only", rows[-1])
        before = rows[-1][0]
        with worker(model, context, cache) as call:
            start = time.perf_counter()
            print(
                "first",
                call(
                    dict(
                        messages=[dict(role="user", content="Reply A")], max_tokens=1, temperature=0
                    )
                )["timings"],
            )
            print("first ms", round((time.perf_counter() - start) * 1000, 2))
            time.sleep(0.2)
            print("resident", rows[-1])
            if rows[-1][0] - before < model.stat().st_size / 2**20 * 0.75:
                raise RuntimeError("GPU allocation below expected range. Check CUDA offload.")
            if rows[-1][1] < 768:
                raise RuntimeError("Less than 768 MiB left")
            replay(voice)
            evaluate(call, items)
            evaluate_semantic(call, items)
            evaluate_semantic(call, list(challenge()))
            stress(call, context)
            print("end", rows[-1])


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["4b", "9b"], default="4b")
    parser.add_argument("--cache", choices=["f16", "q8_0"], default="f16")
    parser.add_argument("--context", type=int, choices=[2048, 4096, 8192], default=4096)
    benchmark(**vars(parser.parse_args()))
