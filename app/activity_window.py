"""Live activity window. Only the Tk thread touches widgets."""
import tkinter as tk
from tkinter import ttk
from app.turn_trace import Trace
from app.live_history import SessionLog

BG = "#111923"
FG = "#e5eef7"
MUTED = "#97adbf"
MINT = "#65e6be"
COLORS = {"Speech": "#91d5ff", "Command": MINT, "Route": "#c7a6ff",
          "Tool": "#ffd484", "Result": MINT, "Error": "#ff948f",
          "Ignored": "#ffbb91", "Timing": MUTED}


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
    def __init__(self, root, toggle, quit_app):
        win = self.win = tk.Toplevel(root, bg=BG)
        win.title("AakashDive  ·  Live activity")
        win.geometry("458x460-18+36")
        win.minsize(320, 210)
        win.attributes("-topmost", True)
        win.protocol("WM_DELETE_WINDOW", win.withdraw)
        bar = tk.Frame(win, bg=BG)
        bar.pack(fill="x", padx=10, pady=8)
        self.state = tk.Label(bar, bg=BG, fg=MINT, font=("Segoe UI", 10, "bold"), anchor="w")
        self.state.pack(side="left", fill="x", expand=True)
        self.workflow = tk.Label(win, bg=BG, fg=MINT, anchor="w", justify="left",
                                 wraplength=355, font=("Segoe UI", 9))
        self.workflow.pack(fill="x", padx=12)
        for label, fn in [("Panel", root.deiconify), ("Clear", self.clear), ("Latest ↓", self.latest)]:
            tk.Button(bar, text=label, command=fn, relief="flat", bg="#253549",
                      fg=FG, padx=7, font=("Segoe UI", 9)).pack(side="left", padx=2)
        footer = tk.Frame(win, bg=BG)
        footer.pack(side="bottom", fill="x", padx=10, pady=8)
        self.toggle = tk.Button(footer, command=toggle, bg="#204339", fg=MINT, relief="flat")
        self.toggle.pack(side="left", expand=True, fill="x")
        tk.Button(footer, text="Exit   Ctrl+E", command=quit_app, bg="#492b35",
                  fg="#ffb5af", relief="flat").pack(side="right", padx=(6,0))
        self.entries = []
        self.copy_reset = None
        self.copy_button = tk.Button(footer, text="Copy logs", command=self.copy_logs,
                                     bg="#253549", fg=FG, relief="flat", width=10)
        self.copy_button.pack(side="right", padx=(6,0))
        scroll = ttk.Scrollbar(win)
        log = self.log = tk.Text(win, bg="#172331", fg=FG, font=("Segoe UI", 10),
            wrap="word", bd=0, padx=10, pady=6, spacing1=5, spacing3=3,
            state="disabled", yscrollcommand=scroll.set, cursor="arrow")
        scroll.config(command=log.yview)
        scroll.pack(side="right", fill="y")
        log.pack(fill="both", expand=True)
        log.tag_configure("time", foreground=MUTED, font=("Consolas", 9))
        for tag, color in COLORS.items():
            log.tag_configure(tag, foreground=color, font=("Segoe UI", 9, "bold"))
        self.latest()
        self.history = SessionLog()
        self.metrics = tk.Label(win, bg=BG, fg=MUTED, anchor="w", font=("Segoe UI", 9))
        self.metrics.pack(before=self.workflow, fill="x", padx=12)
        self.models = tk.Label(win,bg=BG,fg=FG,anchor="w",font=("Segoe UI",9))
        self.models.pack(before=self.workflow,fill="x",padx=12)
        self.memory = tk.Canvas(win,bg=BG,height=48,highlightthickness=0)
        self.memory.pack(before=self.workflow, fill="x", padx=12)
        self.last_bars = None
        self.refresh_metrics()
        win.bind("<Destroy>", self.finish_history, add="+")

    def refresh_metrics(self):
        self.metrics.config(text=f"{self.history.status}  ·  System memory used / total")
        width = self.memory.winfo_width()
        bars = self.history.bars
        if (bars,width) != self.last_bars:
            self.last_bars = (bars,width)
            self.memory.delete("all")
            for y,label,reading in [(11,"RAM",bars[0]),(35,"VRAM",bars[1])]:
                text = label+" unavailable"
                if reading:
                    used,total = reading
                    fraction = used/total
                    color = MINT if fraction < .75 else "#ffd484" if fraction < .9 else "#ff948f"
                    text = f"{label}  {used/2**30:.2f}/{total/2**30:.2f} GiB  {fraction:.0%}"
                    left = min(210,width*.67)
                    self.memory.create_rectangle(left,y-5,width,y+5,fill="#35455a",outline="")
                    self.memory.create_rectangle(left,y-5,left+(width-left)*fraction,y+5,
                                                 fill=color,outline="")
                self.memory.create_text(0,y,text=text,anchor="w",fill=FG,font=("Segoe UI",9))
        self.timer = self.win.after(2000, self.refresh_metrics)

    def finish_history(self, event):
        if event.widget == self.win:
            self.win.after_cancel(self.timer)
            self.history.close()

    def status(self, label, active):
        self.win.title("AakashDive  ·  Live activity  ·  " + label)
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

    def add(self, stamp, kind, message, turn_id):
        log = self.log
        follow = log.yview()[1] >= .999
        log.config(state="normal")
        number = " #" + turn_id.removeprefix("turn-") if turn_id else ""
        prefix = stamp + number + "  "
        message = " ".join(message.split())
        # Keep the complete session for copying while rendering only the latest 500.
        self.entries.append(prefix + kind + "  " + message + "\n")
        log.insert("end", prefix, "time", kind + "  ", kind, message[:600] + "\n", ())
        excess = int(log.index("end-1c").split(".")[0]) - 501
        if excess > 0:
            log.delete("1.0", f"{excess+1}.0")
        log.config(state="disabled")
        if follow:
            self.latest()
