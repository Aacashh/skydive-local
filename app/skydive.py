"""AakashDive • compact address draft for Windows."""
from queue import Empty, Queue
from threading import Event, Lock, Thread
from math import ceil
import tkinter as tk
from tkinter import messagebox, simpledialog
from app.mistral_voice import SpeechError, configured_key, transcribe

from app.draft import Draft
from app.windows_guard import EmergencyKey

INK, TEAL, PAPER, WHITE = "#172e39", "#06675f", "#eef3f3", "#ffffff"
MUTED, RED, MINT = "#476370", "#aa3040", "#d5f5e9"


class Voice:
    def __init__(self):
        self.lock = Lock()
        self.speech = None

    def listen(self, cancel, events, finish, key, stopped):
        try:
            with self.lock:
                if cancel.is_set() or stopped.is_set():
                    return
                result = self.capture(cancel, events, finish, key, stopped)
            if cancel.is_set() or stopped.is_set():
                return
            if key is not None:
                events.put(("sending", "Transcribing with Mistral…"))
                result = transcribe(result, key, CancelSignal(cancel, stopped))
            if not cancel.is_set() and not stopped.is_set():
                events.put(("heard", result.strip()))
        except SpeechError as exc:
            events.put(("error", str(exc)))
        except Exception:
            events.put(("error", "Voice unavailable. Check microphone access and speech files, or type instead."))

    def capture(self, cancel, events, finish, key, stopped):
        import numpy as np
        from app.pipeline import Speech, microphone
        if key is None and self.speech is None:
            self.speech = Speech(beam=True)
        if cancel.is_set() or stopped.is_set():
            return

        def blocks():
            for index, block in enumerate(microphone(10)):
                if cancel.is_set() or stopped.is_set() or finish.is_set():
                    return
                if index % 50 == 0:
                    events.put(("loading", f"Listening…  {10 - index // 50} s left. Click Done when finished."))
                yield block

        if key is None:
            heard, _ = self.speech.decode(blocks(), on_partial=lambda t: events.put(("partial", t.strip())))
            return heard
        samples = list(blocks())
        if not samples:
            raise SpeechError("No recording. Wait for Listening, then speak.")
        return np.concatenate(samples)


class CancelSignal:
    def __init__(self, cancel, stopped):
        self.cancel, self.stopped = cancel, stopped

    def is_set(self):
        return self.cancel.is_set() or self.stopped.is_set()


class App:
    def __init__(self, root, draft):
        self.root, self.draft = root, draft
        self.proposal = self.recording = None
        self.recognizer = Voice()
        self.events = Queue()
        root.title("AakashDive  •  Address draft")
        root.configure(bg=PAPER)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda e: draft.stop())
        root.bind("<FocusOut>", lambda e: root.after_idle(self.check_focus))
        top = tk.Frame(root, bg=INK, padx=24, pady=15)
        top.pack(fill="x")
        self.label(top, "AakashDive", 18, WHITE, True).pack(side="left")
        self.button(top, "Stop   Ctrl+Alt+F10", draft.stop, RED).pack(side="right")
        body = tk.Frame(root, bg=PAPER, padx=24, pady=16)
        body.pack(fill="both")
        heading = tk.Frame(body, bg=PAPER)
        heading.pack(fill="x")
        self.label(heading, "Address draft", 16, INK, True).pack(side="left")
        self.undo = self.button(heading, "Undo last edit", self.preview_undo, WHITE, TEAL)
        self.undo.pack(side="right")
        self.undo.configure(state="disabled")
        self.label(body, "Choose a field to type a replacement. Closing clears this draft.").pack(anchor="w")
        grid = tk.Frame(body, bg=PAPER)
        grid.pack(fill="x", pady=12)
        self.cards = []
        self.shortcuts = []
        for i, (field, value) in enumerate(draft.rows):
            card = tk.Frame(grid, bg=WHITE, padx=14, pady=9)
            card.grid(row=i//2, column=i%2, sticky="ew", padx=(0, 6) if i%2==0 else (6, 0), pady=4)
            name = self.label(card, field)
            edit = self.button(card, "Edit", lambda index=i: self.edit_field(index), PAPER, TEAL)
            edit.pack(side="right", padx=(8, 0))
            self.shortcuts.append(edit)
            name.pack(anchor="w")
            data = self.label(card, value, 14, INK, True)
            data.configure(wraplength=270, justify="left")
            data.pack(anchor="w")
            self.cards.append((card, name, data))
        grid.columnconfigure((0, 1), weight=1, uniform="fields")
        providers = tk.Frame(body, bg=PAPER)
        providers.pack(fill="x")
        self.cloud = tk.BooleanVar(value=False)
        self.key = configured_key()
        self.options = []
        for title, enabled in (("Local", False), ("Mistral", True)):
            option = tk.Radiobutton(providers, text=title, variable=self.cloud, value=enabled,
                                    bg=PAPER, fg=INK, font=("Segoe UI", 10, "bold"),
                                    command=self.provider_changed)
            option.pack(side="left")
            self.options.append(option)
        self.key_button = self.button(providers, "API key…", self.enter_key, WHITE, INK)
        self.key_button.pack(side="right")
        self.options.append(self.key_button)
        self.privacy = self.label(body, "Local speech • Audio stays on this computer.")
        self.privacy.pack(anchor="w", pady=(2, 8))
        self.label(body, "Your command", 11, INK, True).pack(anchor="w")
        self.label(body, "Try “Set shipping city to York”. Check spoken names and digits carefully.").pack(anchor="w")
        line = tk.Frame(body, bg=PAPER)
        line.pack(fill="x", pady=9)
        self.text = tk.StringVar()
        self.entry = tk.Entry(line, textvariable=self.text, width=49, font=("Segoe UI", 12),
                              relief="flat", highlightthickness=1, highlightcolor=TEAL, fg=INK)
        self.entry.pack(side="left", fill="x", expand=True, ipady=7)
        self.entry.bind("<Return>", lambda e: self.preview())
        self.voice = self.button(line, "Speak", self.speak, INK)
        self.voice.pack(side="left", padx=(8, 0))
        self.review = self.button(line, "Preview", self.preview)
        self.review.pack(side="left", padx=(8, 0))
        self.inputs = (self.entry, self.voice, self.review, *self.options, *self.shortcuts, self.undo)
        panel = tk.Frame(body, bg=WHITE, padx=14, pady=12)
        panel.pack(fill="x", pady=(6, 0))
        self.status = self.label(panel, "Preview a change, then confirm it here.", 11, INK, True)
        self.status.configure(wraplength=610, justify="left", anchor="w")
        self.status.pack(fill="x")
        self.apply = self.button(panel, "Confirm edit", self.confirm)
        self.apply.pack(side="right")
        self.cancel = self.button(panel, "Cancel", self.discard, PAPER, INK)
        self.cancel.pack(side="right", padx=8)
        self.note = self.label(panel, "Esc stops the session.")
        self.note.pack(side="left")
        self.apply.configure(state="disabled")
        self.cancel.configure(state="disabled")
        self.text.trace_add("write", self.changed)
        self.entry.focus_set()
        self.tick()

    @staticmethod
    def label(parent, text, size=10, color=MUTED, bold=False):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color,
                        font=("Segoe UI", size, "bold" if bold else "normal"))

    @staticmethod
    def button(parent, text, fn, bg=TEAL, fg=WHITE):
        return tk.Button(parent, text=text, command=fn, bg=bg, fg=fg, relief="flat",
                         activebackground=MINT, activeforeground=INK, padx=12, pady=6,
                         disabledforeground="#899da4", font=("Segoe UI", 10, "bold"))

    def paint(self, selected=None):
        for i, widgets in enumerate(self.cards):
            for widget in widgets:
                widget.configure(bg=MINT if i == selected else WHITE)

    def changed(self, *_):
        if self.proposal:
            self.discard("Command changed. Preview again.")
        elif not self.recording:
            self.status.configure(text="Press Enter to preview.", fg=INK)

    def active(self):
        widget = self.root.focus_displayof()
        return widget is not None and widget.winfo_toplevel() == self.root

    def check_focus(self):
        if (self.proposal or self.recording) and not self.active():
            self.discard("Window lost focus. Start again.")

    def discard(self, message="Cancelled. No fields changed.", color=MUTED):
        if self.recording:
            self.recording.set()
            self.recording = None
        self.draft.cancel()
        self.proposal = None
        self.paint()
        self.status.configure(text=message, fg=color)
        self.note.configure(text="Esc stops the session.")
        self.apply.configure(state="disabled")
        self.cancel.configure(state="disabled")
        self.voice.configure(text="Speak")
        for control in self.inputs:
            control.configure(state="normal")
        self.undo.configure(state="normal" if self.draft.last_edit else "disabled")

    def edit_field(self, index):
        if self.recording or self.draft.stopped.is_set():
            return
        field, old = self.draft.rows[index]
        value = self.proposal.value if self.proposal and self.proposal.index == index else old
        self.discard()
        prefix = f"Set {field.lower()} to "
        self.text.set(prefix + value)
        self.entry.focus_set()
        self.entry.selection_range(len(prefix), "end")
        self.entry.icursor("end")
        self.entry.xview_moveto(1)
        self.status.configure(text="Type the replacement, then press Enter to preview.")

    def preview_undo(self):
        if self.recording or self.draft.stopped.is_set():
            return
        self.text.set("")
        self.preview(undo=True)

    def preview(self, *, undo=False, spoken=False):
        if self.recording:
            return
        try:
            p = self.draft.preview_undo() if undo else self.draft.preview(self.text.get())
        except (ValueError, PermissionError) as err:
            self.discard(str(err), RED)
            return
        self.proposal = p
        field, old = p.rows[p.index]
        self.paint(p.index)
        prefix = "Undo  •  " if p.undo else "Check speech  •  " if spoken else ""
        self.status.configure(text=f"{prefix}{field}     {old}   →   {p.value}", fg=TEAL)
        self.apply.configure(state="normal")
        self.cancel.configure(state="normal")

    def readback(self):
        return tuple((name["text"], value["text"]) for _, name, value in self.cards)

    def confirm(self):
        p = self.proposal
        if not p or not self.active():
            self.discard("Preview again in the active window.", RED)
            return
        if self.readback() != p.rows:
            self.draft.stop("Readback mismatch")
            return
        try:
            self.draft.confirm(p)
        except PermissionError as err:
            self.discard(str(err), RED)
            return
        field = p.rows[p.index][0]
        self.cards[p.index][2].configure(text=p.value)
        expected = list(p.rows)
        expected[p.index] = (field, p.value)
        if self.readback() != tuple(expected) or self.draft.rows != tuple(expected):
            self.draft.stop("Readback mismatch")
            return
        self.text.set("")
        self.discard(f"Verified   •   {field} changed to {p.value}.", TEAL)
        self.entry.focus_set()

    def enter_key(self):
        self.discard()
        key = simpledialog.askstring("Mistral API key", "Paste your key for this session only.\n"
                                     "Leave blank to restore the configured key.", show="*", parent=self.root)
        if key is not None and not self.draft.stopped.is_set():
            self.key = key.strip() or configured_key()
            self.provider_changed()

    def provider_changed(self):
        self.discard("Ready. Click Speak or type a command.")
        if self.cloud.get():
            state = "Key ready" if self.key else "API key needed"
            self.privacy.configure(text=f"{state} • Speak sends audio to Mistral. API charges may apply.")
        else:
            self.privacy.configure(text="Local speech • Audio stays on this computer.")

    def speak(self):
        if self.draft.stopped.is_set():
            return
        if self.recording:
            self.finish.set()
            self.voice.configure(state="disabled")
            return
        if self.cloud.get() and not self.key:
            self.enter_key()
            return
        cold = not self.cloud.get() and self.recognizer.speech is None
        self.discard("Loading local speech… Wait for Listening, or cancel to type." if cold
                     else "Preparing microphone…")
        self.recording = Event()
        self.finish = Event()
        self.events = Queue()
        for control in self.inputs:
            control.configure(state="disabled")
        self.cancel.configure(state="normal")
        key = self.key if self.cloud.get() else None
        Thread(target=self.recognizer.listen, args=(self.recording, self.events, self.finish,
                                                    key, self.draft.stopped), daemon=True).start()

    def tick(self):
        if self.draft.stopped.is_set():
            self.discard(self.draft.reason + "  •  Session stopped. Reopen AakashDive to start again.", RED)
            for control in self.inputs:
                control.configure(state="disabled")
            self.note.configure(text="Close to clear this draft.")
            return
        if self.recording:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                pass
            else:
                if kind == "loading":
                    if not self.finish.is_set():
                        self.voice.configure(text="Done", state="normal")
                    self.status.configure(text=value)
                elif kind == "partial":
                    # Never parse partials or put them in the command entry.
                    self.status.configure(text=f"Listening…  {value[-75:]}")
                elif kind == "sending":
                    self.voice.configure(state="disabled")
                    self.status.configure(text=value)
                elif kind == "heard" and value:
                    self.discard()
                    self.text.set(value)
                    self.entry.xview_moveto(1)
                    self.preview(spoken=True)
                else:
                    self.discard(value or "No speech detected. Try again.", RED)
        if self.proposal:
            left = self.proposal.expires - self.draft.clock()
            if left <= 0:
                self.discard("Preview expired. Preview again to confirm.")
            else:
                self.note.configure(text=f"Confirm within {ceil(left)} s")
        self.root.after(50, self.tick)

    def close(self):
        self.draft.stop()
        if self.recording:
            self.recording.set()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    draft = Draft()
    try:
        with EmergencyKey(draft.stop):
            App(root, draft)
            root.deiconify()
            root.mainloop()
    except RuntimeError as exc:
        messagebox.showerror("AakashDive could not start", str(exc), parent=root)
        raise SystemExit(1)
