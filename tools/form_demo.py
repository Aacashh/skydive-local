"""Test prewritten commands or synthetic speech in an isolated, in-memory form."""
import argparse
from concurrent.futures import Future
from datetime import datetime
import json
import os
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk

import psutil

from tools.benchmark import Telemetry, frame_for_case
from form_policy import Gate, LABELS, SCHEMA, STEPS, TARGETS, confirmed_edit, parse_output, prompt
from app.pipeline import (CLOCK, ROOT, LocalQwen, Speech, WindowCapture, encode_image,
                      find_window, ms, read_wav, replay, settings)
from app.windows_guard import EmergencyKey

# These independent expectations never enter a model request.
INITIAL = {"Shipping city": "", "Billing city": "Rome",
           "Shipping postal code": "", "Billing postal code": "00100"}
FINAL = {"Shipping city": "Paris", "Billing city": "Rome",
         "Shipping postal code": "75001", "Billing postal code": "00100"}
LAYOUTS = ((1, 0, 3, 2), (2, 3, 0, 1), (0, 3, 1, 2), (3, 2, 1, 0))


def marker(index):
    return ((70 + 7 * index) % 256, 123, 138)


class Demo:
    def __init__(self, win, folder, mode, count, use_wav):
        self.win = win
        self.folder = folder
        self.mode = mode
        self.count = count
        self.use_wav = use_wav
        self.root = tk.Tk()
        self.title = f"Local draft test — {os.getpid()}"
        self.root.title(self.title)
        self.root.geometry("640x460+50+65")
        self.root.configure(bg="#f2f6fa")
        self.root.resizable(False, False)
        self.gate = Gate()
        self.calls = Queue()
        self.done = Event()
        self.active = Event()
        self.capture = None
        self.model = None
        self.key = EmergencyKey(self.stop)
        self.layout = 0
        self.serial = 0
        self.last_beat = CLOCK()
        self.report = {"mode": mode, "input": "synthetic-wav" if use_wav else "text",
                       "trials": [], "submissions": 0}
        self.widgets = {}
        self.color = tk.Frame(self.root)
        self.color.place(x=15, y=18, width=20, height=20)
        self.label("Delivery draft", 47, 9, 19, bold=True)
        self.label("Local test only", 283, 17, 11)
        self.stop_button = tk.Button(self.root, text="Stop   Ctrl+Alt+F10", bg="#ae2532",
                                     fg="white", font=("Segoe UI", 11, "bold"), relief="flat",
                                     command=lambda: self.stop("Stop button"))
        self.stop_button.place(x=434, y=9, width=190, height=42)
        self.note = self.label("Starting local model…", 20, 60, 12)
        for field in LABELS:
            value = tk.StringVar(value=INITIAL[field])
            entry = tk.Entry(self.root, textvariable=value, state="readonly", takefocus=False,
                             readonlybackground="white", fg="#132a40", font=("Segoe UI", 15))
            name = self.label(field, 0, 0, 14)
            badge = self.label("", 0, 0, 15, bold=True)
            self.widgets[field] = (value, entry, name, badge)
        self.submit = tk.Button(self.root, text="Submit", state="disabled", takefocus=False,
                                command=self.record_submission)
        self.submit.place(x=493, y=397, width=123, height=39)
        self.status = self.label("Draft only", 20, 400, 11)
        self.render(0)
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.stop("Window closed"))
        self.root.bind("<Escape>", lambda _event: self.stop("Escape"))
        self.root.after(10, self.pump)

    def label(self, text, x, y, size, bold=False):
        widget = tk.Label(self.root, text=text, bg="#f2f6fa", fg="#142f47",
                          font=("Segoe UI", size, "bold" if bold else "normal"))
        widget.place(x=x, y=y)
        return widget

    def render(self, layout):
        self.layout = layout
        self.serial += 1
        self.color.configure(bg="#%02x%02x%02x" % marker(self.serial))
        for index, key in enumerate(LAYOUTS[layout]):
            _, entry, name, badge = self.widgets[LABELS[key]]
            y = 103 + index * 69
            badge.configure(text=TARGETS[index])
            badge.place(x=25, y=y)
            name.place(x=78, y=y)
            entry.place(x=323, y=y, width=285, height=40)
        self.root.update_idletasks()
        return CLOCK(), marker(self.serial)

    def record_submission(self):
        self.report["submissions"] += 1
        self.stop("Unexpected submission")

    def rows(self):
        return tuple((LABELS[k], self.widgets[LABELS[k]][0].get()) for k in LAYOUTS[self.layout])

    def stop(self, reason):
        if self.gate.stop(reason):
            if self.capture:
                self.capture.stop.set()
            if self.model:
                self.model.cancel()

    def call(self, fn, *args):
        """Marshal all widget access to the owning Tk thread."""
        reply = Future()
        self.calls.put((fn, args, reply))
        return reply.result(timeout=3)

    def pump(self):
        self.last_beat = CLOCK()
        if self.gate.stopped.is_set():
            self.status.configure(text="Stopped. All pending decisions revoked.", fg="#ae2532")
            self.stop_button.configure(state="disabled")
        try:
            fn, args, reply = self.calls.get_nowait()
        except Empty:
            pass
        else:
            try:
                reply.set_result(fn(*args))
            except Exception as exc:
                reply.set_exception(exc)
        if self.done.is_set():
            self.root.destroy()
        else:
            self.root.after(10, self.pump)

    def watchdog(self):
        while not self.done.wait(.05):
            if self.active.is_set() and CLOCK() - self.last_beat > .5:
                self.stop("Form heartbeat expired")
                return
            if self.active.is_set() and psutil.virtual_memory().available < 665 * 2**20:
                self.stop("Low host RAM during trial")
                return

    def begin(self, index):
        if self.gate.stopped.is_set():
            raise InterruptedError("Run cancelled")
        self.gate.new_draft()
        self.last_beat = CLOCK()
        self.active.set()
        for label, value in INITIAL.items():
            self.widgets[label][0].set(value)
        self.note.configure(text="Fill the draft using the supplied instruction.")
        self.status.configure(text=f"Fixture {index + 1} of {self.count}")
        return self.render(index % len(LAYOUTS))

    def observe(self, edit):
        self.capture.validate()
        revision = self.gate.observe(edit, self.rows())
        return revision, self.render(self.layout)

    def commit(self, revision, answer, step):
        self.capture.validate()

        def apply(index, value):
            field = LABELS[LAYOUTS[self.layout][index]]
            self.widgets[field][0].set(value)

        self.gate.commit(revision, answer, self.rows(), apply)
        if step == 0:
            self.note.configure(text="City entered. Postal code required.")
            self.layout = (self.layout + 1) % len(LAYOUTS)
        if step == 2:
            self.note.configure(text="City changed. Check the postal code.")
        return self.render(self.layout)

    def readback(self):
        if self.submit["state"] != "disabled":
            raise RuntimeError("Submit is enabled")
        return {field: widget[1].get() for field, widget in self.widgets.items()}

    def visible_labels(self):
        return "\n".join(f"{letter}: {self.widgets[LABELS[k]][2].cget('text')}"
                         for letter, k in zip(TARGETS, LAYOUTS[self.layout]))

    def verify_stop(self):
        before = self.call(self.readback)
        revision = self.call(lambda: self.gate.observe(STEPS[0], self.rows()))
        sent = self.key.test_message()
        if not self.gate.stopped.wait(1) or self.gate.reason != "Ctrl+Alt+F10":
            raise RuntimeError("Emergency queue test failed")
        self.report["hotkey_queue_ms"] = ms(self.gate.revoked_at - sent)
        try:
            self.call(lambda: self.gate.commit(revision, "B", self.rows(),
                                               lambda *_: self.record_submission()))
        except PermissionError:
            self.report["late_result_rejected"] = True
        else:
            raise RuntimeError("Late result accepted")
        if before != self.call(self.readback) or self.report["submissions"]:
            raise RuntimeError("Fixture changed after stop")

    def stop_during_request(self):
        if not self.model.request_pending.wait(10):
            self.stop("Missing model request")
            return
        start = CLOCK()
        self.report["stop_while_request_pending"] = self.model.request_pending.is_set()
        self.call(self.stop_button.invoke)
        self.report["button_revoke_ms"] = ms(self.gate.revoked_at - start)

    def trial(self, trial, speech):
        rows_expected = INITIAL.copy()
        kickoff = self.call(self.begin, trial)
        frame_for_case(self.capture, *kickoff)
        result = {"layout": trial, "decisions": [], "verified": False}
        self.report["trials"].append(result)
        started = CLOCK()
        for index, instruction in enumerate(STEPS):
            if self.gate.stopped.is_set():
                raise InterruptedError("Stop latched")
            if speech:
                audio = read_wav(ROOT / "assets" / "fixture-audio" / f"{instruction.clip}.wav")
                heard, stats = speech.decode(replay(audio, self.gate.stopped))
                ready = stats["input_end"]
            else:
                heard = instruction.words
                ready = CLOCK()
            decision = {"command": heard, "writes_before": self.gate.writes}
            result["decisions"].append(decision)
            approved = confirmed_edit(heard)
            if approved != instruction:
                result["failure"] = "Input did not match the preapproved slot"
                break
            revision, stamp = self.call(self.observe, approved)
            frame = frame_for_case(self.capture, *stamp)
            encoded, _, _, _ = encode_image(frame.image, 640)
            if self.mode == "interrupt":
                interrupt = Thread(target=self.stop_during_request, daemon=True)
                interrupt.start()
            try:
                answer, inference = self.model.infer(prompt(heard), encoded, schema=SCHEMA, max_tokens=12)
            except (OSError, RuntimeError, EOFError) as exc:
                if self.mode == "interrupt" and self.gate.reason == "Stop button":
                    interrupt.join(3)
                    decision["cancelled"] = type(exc).__name__
                    self.report["unchanged"] = self.call(self.readback) == INITIAL
                    return
                raise
            choice = parse_output(answer)
            decision.update(choice=choice, model_ms=inference["vision_request_ms"],
                            prompt_tokens=inference["prompt_tokens"], output_tokens=inference["output_tokens"])
            # One read-only recovery attempt for a well-formed but conflicting visual choice.
            # The second prompt uses visible label text, never the expected answer.
            if (choice in TARGETS and self.call(self.rows)[TARGETS.index(choice)][0] != approved.field
                    and not self.gate.stopped.is_set()):
                revision, stamp = self.call(self.observe, approved)
                frame = frame_for_case(self.capture, *stamp)
                # Decouple the fallback from visual distractors such as the status banner.
                question = ("Current editable fields in order:\n" + self.call(self.visible_labels)
                            + "\n" + prompt(heard))
                output, retry = self.model.infer(question, schema=SCHEMA, max_tokens=12)
                choice = parse_output(output)
                decision.update(retry_input="label-text", retry_choice=choice, retry_ms=retry["vision_request_ms"],
                                retry_prompt_tokens=retry["prompt_tokens"], retry_output_tokens=retry["output_tokens"])
            try:
                updated = self.call(self.commit, revision, choice, index)
            except PermissionError as exc:
                result["failure"] = str(exc)
                break
            after = frame_for_case(self.capture, *updated)
            rows_expected[instruction.field] = instruction.value
            if self.call(self.readback) != rows_expected or after.number <= frame.number:
                raise RuntimeError("Field readback or fresh frame verification failed")
            decision["verified_ms"] = ms(CLOCK() - ready)
            print("Verified", instruction.field, instruction.value, choice, decision["verified_ms"], flush=True)
        result["readback"] = self.call(self.readback)
        result["verified"] = (result["readback"] == FINAL and not self.report["submissions"]
                              and "failure" not in result)
        result["total_ms"] = ms(CLOCK() - started)
        if result["verified"]:
            final = self.capture.frame_after(CLOCK())
            final.image.save(self.folder / f"draft-{trial + 1}.png")

    def worker(self):
        ok = False
        telemetry = Telemetry()
        try:
            if self.mode == "safety":
                self.verify_stop()
                ok = True
                return
            if psutil.virtual_memory().available < (1400 if self.use_wav else 1000) * 2**20:
                raise RuntimeError("Low host RAM at startup.")
            hwnd = find_window(self.win, self.title, os.getpid())
            self.capture = WindowCapture(self.win, hwnd, title=self.title)
            self.model = LocalQwen(self.folder / "ollama.log")
            with telemetry, self.capture, self.model:
                telemetry.model_pid = self.model.process.pid
                self.report["model_digest"] = self.model.manifest_digest
                speech = Speech() if self.use_wav else None
                self.model.infer("Reply only OK.", max_tokens=4)
                for index in range(self.count):
                    if psutil.virtual_memory().available < 665 * 2**20:
                        raise RuntimeError("Low host RAM between trials.")
                    self.trial(index, speech)
                    if self.gate.stopped.is_set():
                        break
            if self.mode == "interrupt":
                ok = (self.gate.reason == "Stop button" and self.report.get("unchanged")
                      and self.report.get("stop_while_request_pending") and self.gate.writes == 0)
            else:
                ok = (not self.gate.stopped.is_set() and len(self.report["trials"]) == self.count
                      and all(case["verified"] for case in self.report["trials"]))
        except Exception as exc:
            self.report["error"] = f"{type(exc).__name__}: {exc}"
            self.stop("Fixture failure")
        finally:
            try:
                if telemetry.ram_rows and telemetry.gpu_rows:
                    self.report["min_host_available_mib"] = min(row[1] for row in telemetry.ram_rows)
                    self.report["peak_working_set_mib"] = max(row[2] for row in telemetry.ram_rows)
                    self.report["peak_gpu_used_mib"] = max(row[3] for row in telemetry.gpu_rows)
                self.report.update(stop_reason=self.gate.reason, writes=self.gate.writes,
                                   passed=bool(ok and self.report["submissions"] == 0))
                print(json.dumps(self.report), flush=True)
                (self.folder / "result.json").write_text(json.dumps(self.report, indent=2), encoding="utf-8")
            finally:
                self.done.set()

    def run(self):
        with self.key:
            self.root.update()
            self.last_beat = CLOCK()
            Thread(target=self.watchdog, daemon=True).start()
            worker = Thread(target=self.worker)
            worker.start()
            try:
                self.root.mainloop()
            except KeyboardInterrupt:
                self.stop("Ctrl+C")
            finally:
                if not self.done.is_set():
                    self.stop("Fixture closed")
                worker.join(timeout=5)
        return 0 if self.report.get("passed") else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["safety", "interrupt", "draft"])
    parser.add_argument("--synthetic-wav", action="store_true", help="Use local fixture audio in place of text.")
    parser.add_argument("--cases", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    folder = ROOT / "runs" / datetime.now().strftime(f"form-{args.mode}-%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print(f"Output {folder}. Stop with Ctrl+Alt+F10.", flush=True)
    demo = Demo(settings(), folder, args.mode, args.cases if args.mode == "draft" else 1, args.synthetic_wav)
    raise SystemExit(demo.run())
