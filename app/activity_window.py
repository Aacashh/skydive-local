"""Optional, capture-invisible, non-killable live debug activity window. Only the Tk thread touches widgets."""
import tkinter as tk
from tkinter import ttk
from app.turn_trace import Trace
from app.live_history import SessionLog
from app.window_cloak import cloak_tk_window, exclude_from_capture

BG = "#0f151e"
SURFACE = "#16202d"
FG = "#eaf2fb"
MUTED = "#8ea4ba"
MINT = "#3ee6b8"
COLORS = {"Speech": "#91d5ff", "Command": MINT, "Route": "#c7a6ff",
          "Tool": "#ffd484", "Result": MINT, "Error": "#ff948f",
          "Ignored": "#ffbb91", "Timing": MUTED, "Ask": "#91d5ff"}


class ActivityTrace(Trace):
    def __init__(self, emit):
        self.emit = emit
        super().__init__(sink=self.report)

    def _begin(self, turn_id, name, start):
        super()._begin(turn_id, name, start)
        if name == "provider":
            self.emit("Route", "Mistral request · awaiting result", turn_id)

    def report(self, event):
        name = event["span"]
        if name != "capture" and (name != "scheduling" or event["duration"] > .05):
            ms = round(1000 * event["duration"])
            self.emit("Timing", f"{name.upper() if name == 'asr' else name.title()}  {ms} ms  ·  {event['outcome']}",
                      event["turn_id"])


class Activity:
    hwnd = 0
    capture_excluded = False

    def __init__(self, root, toggle, quit_app=None, *, session_log=None, trace=None):
        self.root = root
        self._quit_app = quit_app
        self.trace = trace
        win = self.win = tk.Toplevel(root, bg=BG)
        win.title("AakashDive  ·  Debug activity")
        win.geometry("480x460-18+36")
        win.minsize(360, 220)
        win.attributes("-topmost", True)
        # Never killable via WM_DELETE_WINDOW: at best minimize.
        win.protocol("WM_DELETE_WINDOW", self.minimize)
        self.hwnd, self.capture_excluded = cloak_tk_window(win, role="debug", rounded=True)

        bar = tk.Frame(win, bg=BG)
        bar.pack(fill="x", padx=10, pady=8)
        self.state = tk.Label(bar, bg=BG, fg=MINT, font=("Segoe UI", 10, "bold"), anchor="w")
        self.state.pack(side="left", fill="x", expand=True)

        def _show_hud():
            try:
                root.deiconify()
                root.lift()
            except tk.TclError:
                pass

        for label, fn in [("HUD", _show_hud), ("Min", self.minimize), ("Clear", self.clear), ("Latest ↓", self.latest)]:
            tk.Button(bar, text=label, command=fn, relief="flat", bg="#1e2c3e",
                      fg=FG, padx=7, font=("Segoe UI", 8)).pack(side="left", padx=2)

        if self.capture_excluded:
            tk.Label(
                win,
                text="● Hidden from model  ·  Minimize only",
                bg=BG,
                fg=MUTED,
                font=("Segoe UI", 8),
                anchor="w",
                padx=12,
            ).pack(fill="x")

        self.workflow = tk.Label(win, bg=BG, fg=MINT, anchor="w", justify="left",
                                 wraplength=355, font=("Segoe UI", 9))
        self.workflow.pack(fill="x", padx=12)

        footer = tk.Frame(win, bg=BG)
        footer.pack(side="bottom", fill="x", padx=10, pady=8)
        self.toggle = tk.Button(footer, command=toggle, bg="#14352c", fg=MINT, relief="flat")
        self.toggle.pack(side="left", expand=True, fill="x")
        self.entries = []
        self.copy_reset = None
        self.copy_button = tk.Button(footer, text="Copy logs", command=self.copy_logs,
                                     bg="#1e2c3e", fg=FG, relief="flat", width=10)
        self.copy_button.pack(side="right", padx=(6, 0))

        scroll = ttk.Scrollbar(win)
        log = self.log = tk.Text(
            win,
            bg=SURFACE,
            fg=FG,
            font=("Segoe UI", 10),
            wrap="word",
            bd=0,
            padx=10,
            pady=6,
            spacing1=5,
            spacing3=3,
            state="disabled",
            yscrollcommand=scroll.set,
            cursor="arrow",
        )
        scroll.config(command=log.yview)
        scroll.pack(side="right", fill="y")
        log.pack(fill="both", expand=True)
        log.tag_configure("time", foreground=MUTED, font=("Consolas", 9))
        for tag, color in COLORS.items():
            log.tag_configure(tag, foreground=color, font=("Segoe UI", 9, "bold"))
        self.latest()
        self._owns_history = session_log is None
        self.history = session_log if session_log is not None else SessionLog()
        self.metrics = tk.Label(win, bg=BG, fg=MUTED, anchor="w", font=("Segoe UI", 9))
        self.metrics.pack(before=self.workflow, fill="x", padx=12)
        self.models = tk.Label(win, bg=BG, fg=FG, anchor="w", font=("Segoe UI", 9))
        self.models.pack(before=self.workflow, fill="x", padx=12)
        self.cost = tk.Label(
            win,
            bg=BG,
            fg=MINT,
            text="Mistral API $0.0000 (0 calls)",
            anchor="w",
            justify="left",
            wraplength=440,
            font=("Consolas", 8),
        )
        self.cost.pack(before=self.workflow, fill="x", padx=12)
        self.memory = tk.Canvas(win, bg=BG, height=48, highlightthickness=0)
        self.memory.pack(before=self.workflow, fill="x", padx=12)
        self.last_bars = None
        self.timer = None
        self.refresh_metrics()
        win.bind("<Destroy>", self.finish_history, add="+")

    def minimize(self):
        """Minimize the debug window without ever destroying or killing it."""
        try:
            self.win.iconify()
        except tk.TclError:
            pass

    def show(self):
        """Restore the debug window and re-assert model capture exclusion."""
        try:
            self.win.deiconify()
            self.win.lift()
        except tk.TclError:
            return
        if self.hwnd:
            exclude_from_capture(self.hwnd)

    def refresh_metrics(self):
        try:
            viewable = bool(self.win.winfo_viewable())
        except tk.TclError:
            return
        if viewable:
            self.metrics.config(text=f"{self.history.status}  ·  System memory used / total")
            width = self.memory.winfo_width()
            bars = self.history.bars
            if (bars, width) != self.last_bars:
                self.last_bars = (bars, width)
                self.memory.delete("all")
                for y, label, reading in [(11, "RAM", bars[0]), (35, "VRAM", bars[1])]:
                    text = label + " unavailable"
                    if reading:
                        used, total = reading
                        fraction = used / total
                        color = MINT if fraction < .75 else "#ffd484" if fraction < .9 else "#ff948f"
                        text = f"{label}  {used/2**30:.2f}/{total/2**30:.2f} GiB  {fraction:.0%}"
                        left = min(210, width * .67)
                        self.memory.create_rectangle(left, y - 5, width, y + 5, fill="#253447", outline="")
                        self.memory.create_rectangle(left, y - 5, left + (width - left) * fraction, y + 5,
                                                     fill=color, outline="")
                    self.memory.create_text(0, y, text=text, anchor="w", fill=FG, font=("Segoe UI", 9))
        self.timer = self.win.after(2500, self.refresh_metrics)

    def finish_history(self, event):
        if event.widget == self.win:
            if self.timer is not None:
                try:
                    self.win.after_cancel(self.timer)
                except tk.TclError:
                    pass
                self.timer = None
            self.history.close()

    def set_cost(self, text):
        try:
            self.cost.config(text=str(text))
        except tk.TclError:
            pass

    def status(self, label, active):
        self.win.title("AakashDive  ·  Debug activity  ·  " + label)
        self.state.config(text="●  " + label, fg=MINT if active else "#ffd484")
        self.toggle.config(text="Pause   F8" if active else "Resume   F8")

    def latest(self):
        self.log.yview_moveto(1)

    def copy_logs(self):
        feedback = "No logs"
        if self.entries:
            try:
                self.win.clipboard_clear()
                self.win.clipboard_append("".join(self.entries))
                feedback = "Copied!"
            except tk.TclError:
                feedback = "Try again"
        if self.copy_reset is not None:
            self.win.after_cancel(self.copy_reset)
        self.copy_button.config(text=feedback)
        self.copy_reset = self.win.after(1500, lambda: self.copy_button.config(text="Copy logs"))

    def clear(self):
        self.entries.clear()
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")

    def add_batch(self, items):
        """Insert multiple (stamp, kind, message, turn_id) entries in one Tk Text mutation."""
        if not items:
            return
        log = self.log
        follow = log.yview()[1] >= .999
        log.config(state="normal")
        for stamp, kind, message, turn_id in items:
            number = " #" + turn_id.removeprefix("turn-") if turn_id else ""
            prefix = stamp + number + "  "
            clean_msg = " ".join(message.split())
            self.entries.append(prefix + kind + "  " + clean_msg + "\n")
            log.insert("end", prefix, "time", kind + "  ", kind, clean_msg[:600] + "\n", ())
        excess = int(log.index("end-1c").split(".")[0]) - 501
        if excess > 0:
            log.delete("1.0", f"{excess + 1}.0")
        log.config(state="disabled")
        if follow:
            self.latest()

    def add(self, stamp, kind, message, turn_id):
        self.add_batch(((stamp, kind, message, turn_id),))
