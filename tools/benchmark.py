"""Benchmark real Windows captures using an owned UI and paced synthetic speech."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
from random import Random
import statistics
import subprocess
from threading import Event, Thread
import tkinter as tk

import numpy as np
import psutil

from app.pipeline import (CLOCK, CREATE_HIDDEN, ROOT, LocalQwen, Speech, WindowCapture,
                      encode_image, find_window, ms, read_wav, replay, settings)

WORDS = ("River", "Ocean", "Apple", "Lemon", "Garden", "Guitar", "Coffee", "Silver")
CHOICES = {"type": "string", "enum": ["A", "B", "UNSURE"]}
OBJECT = {
    "type": "object",
    "properties": {"operation": {"const": "locate"}, "target": CHOICES},
    "required": ["operation", "target"],
    "additionalProperties": False,
}
ARMS = ("crop384-choice", "window640-choice", "crop384-object")


def marker(index):
    """A different paint witness per render, including initial frame and warmups."""
    return (48 + index % 160, 67 + index // 160, 138)


class Fixture:
    def __init__(self):
        self.title = "Skydive local benchmark — synthetic targets"
        self.root = tk.Tk()
        self.root.title(self.title)
        self.root.geometry("640x440+36+80")
        self.root.resizable(False, False)
        self.canvas = tk.Canvas(self.root, background="#f4f6f9", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.commands = Queue()
        self.cancelled = Event()
        self.model = None
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)
        self.paint_time = None
        self.root.after(10, self._handle_commands)

    def show(self, top, bottom, color):
        if self.cancelled.is_set():
            raise InterruptedError("Benchmark cancelled")
        ready = Event()
        self.commands.put((top, bottom, color, ready))
        if not ready.wait(6):
            raise TimeoutError("Synthetic window did not render.")
        return self.paint_time

    def finish(self):
        self.commands.put(None)

    def cancel(self):
        self.cancelled.set()
        if self.model:
            self.model.cancel()

    def _handle_commands(self):
        try:
            message = self.commands.get_nowait()
        except Empty:
            self.root.after(10, self._handle_commands)
            return
        if message is None:
            self.root.destroy()
            return
        top, bottom, color, ready = message
        canvas = self.canvas
        canvas.delete("all")
        canvas.create_text(320, 48, text="Find the matching label", fill="#323f52",
                           font=("Segoe UI", 18, "bold"))
        canvas.create_rectangle(18, 15, 48, 45, fill="#%02x%02x%02x" % color, width=0)
        for row, word, y in (("A", top, 145), ("B", bottom, 310)):
            canvas.create_rectangle(95, y - 55, 545, y + 55, fill="white",
                                    outline="#31455c", width=3)
            canvas.create_text(153, y, text=row, fill="#233447", font=("Segoe UI", 27, "bold"))
            canvas.create_text(350, y, text=word, fill="#112639", font=("Segoe UI", 37, "bold"))
        self.root.update_idletasks()
        self.paint_time = CLOCK()
        ready.set()
        self.root.after(10, self._handle_commands)


class Telemetry:
    def __init__(self):
        self.start = CLOCK()
        self.stopped = Event()
        self.gpu_rows = []
        self.ram_rows = []
        self.model_pid = None
        self.process = None
        self.threads = []

    def __enter__(self):
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits", "--id=0", "-lms", "100"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=CREATE_HIDDEN,
        )
        self.threads = [Thread(target=target, daemon=True) for target in
                        (self._gpu_samples, self._ram_samples)]
        for thread in self.threads:
            thread.start()
        return self

    def _gpu_samples(self):
        with self.process.stdout as pipe:
            for line in pipe:
                fields = [field.strip() for field in line.split(",")]
                if len(fields) == 4 and all(field.isdigit() for field in fields[1:]):
                    name, total, used, free = fields
                    self.gpu_rows.append([ms(CLOCK() - self.start), name,
                                          int(total), int(used), int(free)])

    def _ram_samples(self):
        base = psutil.Process()
        while not self.stopped.is_set():
            working_set = base.memory_info().rss
            if self.model_pid is not None:
                try:
                    model = psutil.Process(self.model_pid)
                    for proc in [model, *model.children(recursive=True)]:
                        try:
                            working_set += proc.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.ram_rows.append([ms(CLOCK() - self.start),
                                  round(psutil.virtual_memory().available / 2**20, 2),
                                  round(working_set / 2**20, 2)])
            self.stopped.wait(.1)

    def __exit__(self, *exc):
        self.stopped.set()
        self.process.terminate()
        self.process.wait(timeout=5)
        for thread in self.threads:
            thread.join(timeout=2)


def frame_for_case(capture, painted, color):
    frame = capture.frame_after(painted)
    for _ in range(4):
        pixels = np.asarray(frame.image)
        if np.count_nonzero(np.all(pixels[:120, :130] == color, axis=2)) >= 100:
            return frame
        frame = capture.frame_after(frame.started + .001)
    raise RuntimeError("The captured window did not contain the current fixture marker.")


def relative_crop(image):
    w, h = image.size
    return (round(w * .12), round(h * .20), round(w * .88), round(h * .85))


def other_speech(speech, clip, stop):
    spans = []
    while not stop.is_set():
        spans.extend(speech.decode(replay(clip, cancel=stop))[1]["decode_spans"])
    return spans


def run_inference(model, speech, background, pool, *args, **kwargs):
    stop = Event()
    active = pool.submit(other_speech, speech, background, stop)
    try:
        output, stats = model.infer(*args, **kwargs)
    finally:
        stop.set()
        spans = active.result(timeout=4)
    start, end = stats["request_start"], stats["request_end"]
    overlap = [min(end, right) - max(start, left) for left, right in spans
               if right > start and left < end]
    stats["overlapping_asr_steps"] = len(overlap)
    stats["overlapping_asr_compute_ms"] = ms(sum(overlap))
    return output, stats


def cases(seed, trials):
    rng = Random(seed)
    for index in range(trials):
        target, distractor = rng.sample(WORDS, 2)
        expected = ("A", "B")[index % 2]
        top, bottom = (target, distractor) if expected == "A" else (distractor, target)
        order = list(ARMS)
        rng.shuffle(order)
        yield top, bottom, target, expected, order


def parse_choice(output, arm):
    def unique_pairs(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Repeated response key")
        return obj

    try:
        answer = json.loads(output, object_pairs_hook=unique_pairs)
    except ValueError:
        return None
    if arm.endswith("object"):
        if (not isinstance(answer, dict) or set(answer) != {"target", "operation"}
                or answer["operation"] != "locate"):
            return None
        answer = answer["target"]
    return answer if answer in CHOICES["enum"] else None


def exercise(fixture, capture, model, speech, audio, pool, output_dir, data, args):
    background = audio["Coffee"]
    width, height = capture.frame_after(0).image.size
    data["capture_size"] = [width, height]
    _, cold = run_inference(model, speech, background, pool, "Reply only OK.", max_tokens=4)
    data["cold_text"] = cold
    data["ollama_residency"] = model.get("ps").get("models", [])
    print(f"Cold text {cold['vision_request_ms'] / 1000:.2f}s. Starting vision warmup.", flush=True)
    start = CLOCK()
    for serial, arm in enumerate(("crop384-choice", "window640-choice"), start=1):
        painted = fixture.show("Apple", "River", marker(serial))
        frame = frame_for_case(capture, painted, marker(serial))
        crop = relative_crop(frame.image) if arm.startswith("crop") else None
        image, dims, size, encode_ms = encode_image(frame.image, 384 if crop else 640, crop)
        reply, stats = run_inference(
            model, speech, background, pool,
            'Which row contains Apple? Return "A" for the top row, "B" for the bottom, or "UNSURE".',
            image=image, schema=CHOICES, max_tokens=16,
        )
        data["vision_warmup"][arm] = dict(
            stats, dimensions=dims, png_bytes=size, encode_ms=encode_ms, answer=reply,
        )
        if parse_choice(reply, arm) != "A":
            raise RuntimeError(f"Vision warmup could not read the fixture in {arm}: {reply!r}")
        print(f"Vision warmup {arm} {stats['vision_request_ms']:.0f}ms.", flush=True)
    data["warm_frames_start"] = CLOCK()
    for index, (top, bottom, target, expected, order) in enumerate(cases(args.seed, args.trials)):
        for arm in order:
            data["pending"] = {"case": index, "arm": arm, "start": CLOCK()}
            ram_mib = psutil.virtual_memory().available / 2**20
            if ram_mib < args.min_ram_mib:
                raise RuntimeError(f"Available RAM dropped to {ram_mib:.0f} MiB before trial.")
            color = marker(3 + len(data["trials"]))
            painted = fixture.show(top, bottom, color)
            verified = frame_for_case(capture, painted, color)
            if not data["trials"]:
                verified.image.save(output_dir / "synthetic-window.png")
            transcript, voice = speech.decode(replay(audio[target], cancel=fixture.cancelled))
            frame = frame_for_case(capture, voice["final_at"], color)
            crop = relative_crop(frame.image) if arm.startswith("crop") else None
            image, dims, size, encode_ms = encode_image(frame.image, 384 if crop else 640, crop)
            reply_form = ('Return a JSON object with operation "locate" and target A, B or UNSURE.'
                          if arm.endswith("object") else 'Return a JSON string "A", "B" or "UNSURE".')
            prompt = (f"Spoken task: {transcript}\n"
                      'Match the requested word to the label in row A (top) or B (bottom). '
                      f'If no word matches exactly, choose UNSURE. {reply_form}')
            output, stats = run_inference(model, speech, background, pool, prompt, image=image,
                                          schema=OBJECT if arm.endswith("object") else CHOICES,
                                          max_tokens=32 if arm.endswith("object") else 16)
            answer = parse_choice(output, arm)
            trial = dict(
                stats, case=index, arm=arm, expected=expected, answer=answer, raw_answer=output,
                target=target, transcript=transcript, dimensions=dims, png_bytes=size,
                target_in_transcript=target.lower() in transcript.lower().split(),
                capture_ms=ms(frame.finished - frame.started),
                frame_wait_ms=ms(frame.finished - voice["final_at"]),
                image_encode_ms=encode_ms, frame_number=frame.number,
                stt_decode_ms=ms(sum(right - left for left, right in voice["decode_spans"])),
                asr_flush_ms=ms(voice["final_at"] - voice["input_end"]),
                first_partial_ms=(ms(voice["first_partial_at"] - voice["start"])
                                  if voice["first_partial_at"] else None),
                audio_ms=ms(len(audio[target]) / 16_000),
                audio_end_to_first_content_ms=round(ms(stats["request_start"] - voice["input_end"])
                                                    + stats["first_content_ms"], 3),
                audio_end_to_answer_ms=ms(stats["request_end"] - voice["input_end"]),
                audio_start_to_answer_ms=ms(stats["request_end"] - voice["start"]),
            )
            data["trials"].append(trial)
            del data["pending"]
            print(f"{index + 1:2d}  {arm:17}  {answer or 'INVALID':7} expected {expected}  "
                  f"{trial['audio_end_to_answer_ms']:.0f}ms  overlap "
                  f"{stats['overlapping_asr_steps']} ASR steps", flush=True)
    data["vision_and_trials_ms"] = ms(CLOCK() - start)


def run(fixture, user32, output, data, args):
    available = psutil.virtual_memory().available / 2**20
    if available < max(1400, args.min_ram_mib):
        raise RuntimeError(f"Available RAM is {available:.0f} MiB. The benchmark needs 1,400 MiB to start.")
    audio = {word: read_wav(ROOT / "assets" / "fixture-audio" / f"{word}.wav") for word in WORDS}
    painted = fixture.show("Apple", "River", marker(0))
    hwnd = find_window(user32, fixture.title, os.getpid())
    telemetry = Telemetry()
    try:
        with telemetry, WindowCapture(user32, hwnd, hz=args.hz, title=fixture.title) as capture:
            frame_for_case(capture, painted, marker(0))
            started = CLOCK()
            speech = Speech()
            data["asr_load_ms"] = ms(CLOCK() - started)
            speech.decode(replay(audio["River"][:3200]))
            try:
                fixture.model = LocalQwen(output / "ollama.log", timeout=args.timeout)
                if fixture.cancelled.is_set():
                    raise InterruptedError("Benchmark cancelled")
                with fixture.model as model:
                    telemetry.model_pid = model.process.pid
                    data["ollama_server_ready_ms"] = model.ready_ms
                    data["ollama_version"] = model.version
                    data["model_manifest_digest"] = model.manifest_digest
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        exercise(fixture, capture, model, speech, audio, pool, output, data, args)
            finally:
                warm_start = data.get("warm_frames_start")
                if warm_start is None and data["trials"]:
                    warm_start = data["trials"][0]["request_start"]
                with capture.changed:
                    data["capture_samples_ms"] = [
                        ms(end - start) for start, end in capture.timings if warm_start and start >= warm_start
                    ]
                telemetry.model_pid = None
                data["unloaded_at_ms"] = ms(CLOCK() - telemetry.start)
                telemetry.stopped.wait(.4)
    finally:
        data["gpu_samples"] = telemetry.gpu_rows
        data["ram_samples"] = telemetry.ram_rows
        data["clock_origin"] = telemetry.start


def summary(data):
    timing_keys = ("first_partial_ms", "asr_flush_ms", "stt_decode_ms", "frame_wait_ms",
                   "capture_ms", "image_encode_ms", "first_content_ms", "ollama_prompt_ms",
                   "vision_request_ms", "audio_end_to_first_content_ms",
                   "audio_end_to_answer_ms", "audio_start_to_answer_ms")
    result = {}
    for arm in ARMS:
        rows = [row for row in data["trials"] if row["arm"] == arm]
        failures = [row for row in data.get("failures", []) if row["arm"] == arm]
        if not rows and not failures:
            continue
        result[arm] = {
            "trials": len(rows), "correct": sum(row["answer"] == row["expected"] for row in rows),
            "attempted": len(rows) + len(failures), "failed": len(failures),
            "stt_exact_target": sum(row["target_in_transcript"] for row in rows),
            "asr_overlap_trials": sum(row["overlapping_asr_steps"] > 0 for row in rows),
        }
        for key in timing_keys:
            values = sorted(row[key] for row in rows if row[key] is not None)
            if values:
                result[arm][key] = {
                    "p50": round(statistics.median(values), 2),
                    "p95": values[math.ceil(len(values) * .95) - 1],
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12, help="Paired trials per arm.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hz", type=float, default=10)
    parser.add_argument("--min-ram-mib", type=int, default=665)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.trials <= 100 or not 1 <= args.hz <= 30 or args.min_ram_mib < 512:
        parser.error("Use 1–100 trials, 1–30 capture Hz and at least 512 MiB RAM guard.")
    output = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    data = {"config": vars(args) | {"output": str(output)}, "trials": [], "vision_warmup": {}}
    user32 = settings()
    fixture = Fixture()

    def worker():
        try:
            run(fixture, user32, output, data, args)
        except Exception as exc:
            data["error"] = f"{type(exc).__name__}: {exc}"
            if "pending" in data:
                pending = data.pop("pending")
                data["failures"] = [dict(pending, error=data["error"],
                                         elapsed_through_cleanup_ms=ms(CLOCK() - pending["start"]))]
            print(data["error"], flush=True)
        finally:
            try:
                data["summary"] = summary(data)
                report = output / "metrics.json"
                report.write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"Report: {report.resolve()}", flush=True)
            except Exception as exc:
                data["error"] = f"Report failure: {exc}"
                print(data["error"], flush=True)
            finally:
                fixture.finish()

    # Keep the Tk message pump responsive throughout capture and inference.
    task = Thread(target=worker, name="benchmark")
    task.start()
    try:
        fixture.root.mainloop()
    except KeyboardInterrupt:
        fixture.cancel()
        fixture.root.mainloop()
    task.join()
    return 1 if "error" in data else 0


if __name__ == "__main__":
    raise SystemExit(main())
