"""AakashDive native Windows task panel. Spoken commands run automatically. Typed tasks use preview."""
import queue
from collections import deque
import threading
import time
import tkinter as tk
from tkinter import ttk

import uiautomation as u

from app.local_voice import listen, command
from app.voice_models import CHOICES, DESKTOP, REALTIME, WHISPER, load_voice
from app.conversation import Session, Speech, Utterances
from app import live_plan
from app.windows_collection import capture_speech, current_target
from app.mistral_voice import configured_key
from app.native_plan import Goal, desktop_plan
from app.windows_apps import run_goals
from app.windows_guard import EmergencyKey
from app.windows_direct import capture_target, contextual_plan, run_routed, run_window_command
from app.windows_observer import WindowObserver
from app.runtime_flags import Flags
from windows_vision import installed, WORKFLOW, Verifier
from app.agent_cursor import AgentCursor
from app.desktop_perception import API_TARGET_SIZE, LOCAL_TARGET_SIZE, enable_dpi_awareness

# Ensure Win32, UIA, screen capture and SendInput share one physical DPI space.
enable_dpi_awareness()

MODE_MISTRAL = "Mistral Realtime CUA"
MODE_LOCAL_CUA = "Local 9B CUA"
MODE_LEGACY = "Rules Legacy"
RUNTIME_MODES = (MODE_MISTRAL, MODE_LOCAL_CUA, MODE_LEGACY)

BG = "#f5f6f2"
INK = "#142f34"
ACCENT = "#006958"
SWATCH = {"Indigo":"#3d49cb","Rose":"#ed6990","Turquoise":"#00a5d4"}
EXAMPLE = "Calculate 42 * 7 then note Total = {result} then draw a house and add a tree"


class Panel:
    suggestions = None
    audio_thread = None
    activity = None
    inverse = None
    recent = None
    retry_focus = None

    def __init__(self,root,*,flags=None,trace=None,debug=False,trained=False,mode=None):
        enable_dpi_awareness()
        self.root = root
        root.title("AakashDive   /   Windows")
        root.configure(bg=BG,padx=22,pady=16)
        root.geometry("660x690")
        root.minsize(520,520)
        resolved_mode = mode if mode in RUNTIME_MODES else MODE_LEGACY
        self.mode_name = tk.StringVar(value=resolved_mode)
        self.cloud = tk.BooleanVar(value=(resolved_mode == MODE_MISTRAL) or (not debug and bool(configured_key())))
        self.independent = tk.BooleanVar(value=True)
        self.pointer = AgentCursor(root)
        self.vision = tk.BooleanVar()
        self.verifier = None
        self.idle_until = 0
        self.busy = False
        self.preview = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.executor = None
        self.killed = threading.Event()
        self.target = None
        self.selectors = []
        self.trace = trace
        self.flags = flags or Flags.default()
        self.turn = None
        self.epoch = 0
        self.approved_targets = {}
        self.speech_deadline = None
        if resolved_mode == MODE_MISTRAL:
            default_voice = REALTIME
        elif resolved_mode == MODE_LOCAL_CUA:
            default_voice = DESKTOP
        elif debug:
            default_voice = CHOICES[0]
        else:
            default_voice = REALTIME if configured_key() else DESKTOP
        self.voice_name = tk.StringVar(value=default_voice)
        self.policy_name = tk.StringVar(value=("Trained" if trained else "9B") if debug else "Rules only")
        self.audio_stop = threading.Event()
        self.mic_gate = threading.Event()
        self._voice_lock = threading.Lock()
        self._cua_lock = threading.Lock()
        self._closed_voice_ids = set()
        self._warm_voice = None
        self._warm_voice_name = None
        self._cua_backend = None
        self._cua_backend_mode = None
        self._cua_perception = None
        self._cua_runner = None
        self._tts = None
        self.pending = deque()
        self.session = Session()
        self.utterances = Utterances()
        self.working = False
        self.last_window = None
        self.ignore_before = 0.
        self.hands_free = False
        self.label("Voice commands run immediately · F8 pauses or resumes · Ctrl+E exits",10,True)
        self.label("AakashDive    /    Windows",18,True)

        self.last = self.label("Try saying “Open Notepad”",10)
        self.request = tk.Text(root,font=("Segoe UI",12),height=3,wrap="word",padx=10,pady=8,
                               borderwidth=1,relief="solid",fg=INK,undo=True)
        self.request.pack(fill="x",pady=7)

        self.request.edit_modified(False)
        self.request.bind("<<Modified>>",self.changed)
        self.options = []
        models = tk.Frame(root,bg=BG)
        models.pack(fill="x")
        for label,var,values,width in [("Voice", self.voice_name, CHOICES, 30),
                                      ("Mode", self.mode_name, RUNTIME_MODES, 19),
                                      ("Local", self.policy_name, ("9B","4B","Trained","Rules only"), 10)]:
            if label=="Local" and not debug:
                continue
            tk.Label(models,text=label,bg=BG,fg=INK).pack(side="left")
            box = ttk.Combobox(models,textvariable=var,values=values,width=width,state="readonly")
            box.pack(side="left",padx=4)
            if label == "Mode":
                box.bind("<<ComboboxSelected>>", self._on_mode_selected)
            self.selectors.append(box)
        self.label("Pause with F8 to switch. Cloud voices send detected audio to Mistral.",9)
        for var,label in [(self.independent,"Offset Dive pointer · uses the Windows mouse for clicks"),
                          (self.cloud,"Auto · Mistral 5 Flash may receive the full request for complex tasks"),
                          (self.vision,"GUI-Owl v3 · local visual veto for native buttons (experimental)")]:
            opt = tk.Checkbutton(root,bg=BG,fg=INK,text=label,variable=var,command=self.reset_preview)
            opt.pack(anchor="w")
            self.options.append(opt)
        self.vision_option = self.options[-1]
        self.check_model()
        row = tk.Frame(root,bg=BG)
        row.pack(fill="x",pady=9)
        self.voice = ttk.Button(row,text="Start listening",command=self.speak)
        self.voice.pack(side="left",padx=(0,8))
        self.review = ttk.Button(row,text="Preview",command=self.prepare)
        self.review.pack(side="left")
        self.run = tk.Button(row,text="Run on Windows",fg="white",bg=ACCENT,relief="flat",
                             padx=12,pady=5,command=self.approve,state="disabled")
        self.run.pack(side="left",padx=10)
        self.cancel = tk.Button(row,text="Stop",command=self.abort,
                                bg="#ffe3d7",fg="#842a14",padx=12,pady=5,relief="flat")
        self.cancel.pack(side="right")
        if debug:
            from app.activity_window import Activity, ActivityTrace
            self.activity = Activity(root, self.speak, lambda: self.kill("Exit"))
            self.trace = trace or ActivityTrace(self.log)
            ttk.Button(row, text="Activity", command=self.activity.win.deiconify).pack(side="left")
        self.status = self.label("Preparing speech…",10,True)
        self.sheet = tk.Text(root,height=7,font=("Segoe UI",10),wrap="word",bg=BG,fg=INK,
                             bd=0,state="disabled",cursor="arrow")
        self.sheet.pack(fill="x",pady=6)
        self.art = tk.Canvas(root,bg="white",highlightthickness=0,height=170)
        self.art.pack(fill="both",expand=True)
        self.art.bind("<Configure>",lambda _:self.render())
        self.goals = ()
        self.complete = 0
        root.bind("<Escape>",lambda _:self.abort())
        self.hotkeys = EmergencyKey(self.kill, voice=self.voice_key)
        self.hotkeys.__enter__()
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.closing = False
        self.poll()
        self.speak()
        def warm_apps():
            from app.windows_direct import installed_apps
            try:
                installed_apps()
            except Exception:
                pass
        threading.Thread(target=warm_apps,daemon=True).start()

    def log(self, kind, message, turn=None):
        if self.activity:
            ident = getattr(turn, "id", turn)
            entry = (time.strftime("%H:%M:%S"), kind, message, ident)
            self.activity.history.queue.put(entry)
            self.events.put(("debug", entry))

    def _cua_mode(self):
        mode_var = getattr(self, "mode_name", None)
        return mode_var is not None and mode_var.get() in (MODE_MISTRAL, MODE_LOCAL_CUA)

    def _on_mode_selected(self, _event=None):
        mode_var = getattr(self, "mode_name", None)
        mode = mode_var.get() if mode_var is not None else MODE_LEGACY
        if mode == MODE_MISTRAL:
            self.voice_name.set(REALTIME)
        elif mode == MODE_LOCAL_CUA:
            self.voice_name.set(DESKTOP)
        if getattr(self, "_cua_backend_mode", None) and self._cua_backend_mode != mode:
            self.release_cua_workers()
        self.reset_preview()

    def _cancel_cua(self):
        runner = getattr(self, "_cua_runner", None)
        if runner is not None:
            try:
                runner.cancel()
            except Exception:
                pass
        backend = getattr(self, "_cua_backend", None)
        if backend is not None:
            try:
                backend.cancel_inflight()
            except Exception:
                pass
        tts = getattr(self, "_tts", None)
        if tts is not None:
            try:
                tts.stop()
            except Exception:
                pass

    def _close_voice_once(self, engine):
        if engine is None:
            return
        voice_lock = getattr(self, "_voice_lock", None)
        should_close = False
        if voice_lock is None:
            should_close = True
        else:
            with voice_lock:
                eid = id(engine)
                if engine is getattr(self, "_warm_voice", None):
                    self._warm_voice = None
                    self._warm_voice_name = None
                closed = getattr(self, "_closed_voice_ids", None)
                if closed is None or eid not in closed:
                    if closed is not None:
                        closed.add(eid)
                    should_close = True
        if should_close and hasattr(engine, "close"):
            try:
                engine.close()
            except Exception:
                pass

    def _release_warm_voice(self):
        voice_lock = getattr(self, "_voice_lock", None)
        if voice_lock is None:
            engine = getattr(self, "_warm_voice", None)
            self._warm_voice = None
            self._warm_voice_name = None
        else:
            with voice_lock:
                engine = getattr(self, "_warm_voice", None)
                self._warm_voice = None
                self._warm_voice_name = None
        self._close_voice_once(engine)

    def release_cua_workers(self):
        self._cancel_cua()
        cua_lock = getattr(self, "_cua_lock", None)
        if cua_lock is None:
            backend, self._cua_backend, self._cua_backend_mode = getattr(self, "_cua_backend", None), None, None
            perception, self._cua_perception = getattr(self, "_cua_perception", None), None
            self._cua_runner = None
            self._tts = None
        else:
            with cua_lock:
                backend, self._cua_backend, self._cua_backend_mode = getattr(self, "_cua_backend", None), None, None
                perception, self._cua_perception = getattr(self, "_cua_perception", None), None
                self._cua_runner = None
                self._tts = None
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        if perception is not None:
            try:
                perception.close()
            except Exception:
                pass

    def _ensure_cua_runner(self, mode, stop, pointer):
        from app.cua_loop import CuaRunner
        from app.desktop_actuator import DesktopActuator
        from app.desktop_perception import DesktopPerception

        stale_backend = stale_perception = None
        with self._cua_lock:
            if self._cua_backend is not None and self._cua_backend_mode != mode:
                stale_backend, self._cua_backend, self._cua_backend_mode = self._cua_backend, None, None
                stale_perception, self._cua_perception = self._cua_perception, None
                self._cua_runner = None
                self._tts = None
            if self._cua_backend is None:
                if mode == MODE_MISTRAL:
                    from backends.mistral_cua import MistralRealtimePolicy, MistralRealtimeTTS
                    key = configured_key()
                    backend = MistralRealtimePolicy(api_key=key)
                    tts = MistralRealtimeTTS(api_key=key, mic_gate=self.mic_gate) if key else None
                    target_size = API_TARGET_SIZE
                else:
                    from backends.local_9b_cua import Local9BPolicy
                    backend = Local9BPolicy()
                    tts = None
                    target_size = LOCAL_TARGET_SIZE
                backend.warm(stop)
                self._cua_backend = backend
                self._cua_backend_mode = mode
                self._tts = tts
                self._cua_perception = DesktopPerception(target_size=target_size)
            actuator = DesktopActuator(
                pointer_callback=pointer,
                quick_frame_fn=self._cua_perception.quick_frame,
            )
            def on_step(step_num, obs, receipt):
                self.events.put(("cua_step", (step_num, receipt)))
            self._cua_runner = CuaRunner(
                self._cua_perception,
                actuator,
                self._cua_backend,
                on_step=on_step,
            )
            runner = self._cua_runner
        if stale_backend is not None:
            try:
                stale_backend.close()
            except Exception:
                pass
        if stale_perception is not None:
            try:
                stale_perception.close()
            except Exception:
                pass
        return runner

    def kill(self, reason):
        self.killed.set()
        self.audio_stop.set()
        self.stop.set()
        self._cancel_cua()

    def voice_key(self):
        self.events.put(("voice_key", None))

    def check_model(self):
        ready = installed(WORKFLOW)
        self.vision_option.config(state="normal" if ready else "disabled",
            text="GUI-Owl v3 · local visual veto for native buttons (experimental)" if ready
            else "GUI-Owl v3 unavailable · checking for local weights")
        if not ready:
            self.vision.set(False)
            self.root.after(5000,self.refresh_model)

    def refresh_model(self):
        if self.busy:
            self.root.after(5000,self.refresh_model)
        else:
            self.check_model()

    def label(self,text,size,bold=False):
        label = tk.Label(self.root,text=text,font=("Segoe UI",size,"bold" if bold else "normal"),
                         bg=BG,fg=INK,anchor="w",wraplength=550,justify="left")
        label.pack(fill="x")
        return label

    def changed(self,_):
        if self.request.edit_modified():
            self.request.edit_modified(False)
            self.clear()
            self.status.config(text="Preview to review the new task.")

    def release_model(self):
        if self.verifier:
            verifier,self.verifier = self.verifier,None
            verifier.close()

    def reset_preview(self):
        if not self.vision.get():
            self.release_model()
        self.clear()
        self.status.config(text="Options changed. Preview again to continue.")

    def clear(self):
        self.preview = None
        self.run.config(state="disabled")
        self.goals = ()
        self.complete = 0
        self.render()

    def render(self):
        self.sheet.config(state="normal")
        self.sheet.delete("1.0","end")
        for i,g in enumerate(self.goals):
            self.sheet.insert("end",f"{'✓' if i<self.complete else i+1}   {g.app}    {g.title}\n")
        if self.complete:
            self.sheet.see(f"{min(self.complete+1,len(self.goals))}.0")
        self.sheet.config(state="disabled")
        self.art.delete("all")
        paintings = [g for g in self.goals if g.app=="Paint"]
        width = self.art.winfo_width()/max(len(paintings),1)
        height = self.art.winfo_height()
        scale = min(width/640,height/400)
        for i,g in enumerate(paintings):
            for _,color,points in g.payload:
                coords = [(width*(i+.5)+(x-320)*scale,height/2+(y-200)*scale) for x,y in points]
                self.art.create_line(*coords,fill=SWATCH.get(color,color),width=2)
        if not paintings:
            self.art.create_text(width/2,height/2,text="Try “note Buy milk” or “draw a sun in Paint”",
                                 font=("Segoe UI",10),fill=ACCENT)

    def controls(self,busy):
        self.busy = busy
        for box in self.selectors:
            box.config(state="disabled" if busy else "readonly")
        for control in [self.voice,self.review,self.request,*self.options]:
            control.config(state="disabled" if busy else "normal")
        if not busy and not installed(WORKFLOW):
            self.vision_option.config(state="disabled")
        self.run.config(state="normal" if self.preview and not busy else "disabled")
        if self.hands_free:
            self.voice.config(text="Pause (F8)",state="normal")

    def speak(self):
        if self.hands_free:
            self.abort()
        elif not self.busy and not self.killed.is_set() and not self.closing:
            self.hands_free = True
            self.start_audio()

    def start_audio(self):
        if self.killed.is_set() or self.closing or not self.hands_free:
            return
        self.clear()
        self.controls(True)
        self.voice.config(text="Pause (F8)",state="normal")
        self.stop = threading.Event()
        self.audio_stop = stop = threading.Event()
        name = self.voice_name.get()
        mode = self.mode_name.get()
        is_cua = mode in (MODE_MISTRAL, MODE_LOCAL_CUA)
        policy = "Rules only" if (self.vision.get() or is_cua) else self.policy_name.get()
        previous = self.audio_thread
        if self.activity:
            self.activity.status("Starting", True)
            self.activity.models.config(text=name+" · "+(mode if is_cua else policy))
            source = mode if is_cua else {"9B":"9B (base)", "4B":"4B (base)", "Trained":"Trained (4B adapter)"}.get(policy,policy)
            self.log("Route", name+" · "+source +
                     (" · Auto planning enabled" if self.cloud.get() else " · Local planning only"))
        def report(raw, why, turn):
            if not stop.is_set():
                if raw:
                    self.log("Speech", raw, turn)
                if why:
                    self.log("Ignored", why, turn)
        self.status.config(text="Starting "+name+"…")
        def post(kind,data):
            if not stop.is_set():
                self.events.put(("audio",(stop,kind,data)))
        def worker():
            if previous:
                previous.join()
            if stop.is_set():
                return
            engine = selector = None
            reused_voice = False
            try:
                started = time.monotonic()
                with self._voice_lock:
                    can_reuse = (is_cua and self._warm_voice is not None
                                 and self._warm_voice_name == name
                                 and id(self._warm_voice) not in self._closed_voice_ids)
                    cached_engine = self._warm_voice if can_reuse else None
                if cached_engine is not None:
                    engine = cached_engine
                    if hasattr(engine, "stop"):
                        engine.stop = stop
                    reused_voice = True
                    self.log("Timing", f"{engine.device} · warm resume 0 ms")
                else:
                    if is_cua:
                        self._release_warm_voice()
                    engine = load_voice(name,stop)
                    if is_cua:
                        with self._voice_lock:
                            self._warm_voice = engine
                            self._warm_voice_name = name
                    self.log("Timing",f"{engine.device} · load {(time.monotonic()-started)*1000:.0f} ms")
                if stop.is_set():
                    return
                if is_cua:
                    # Pre-warm the CUA backend asynchronously once; stays warm across F8 pause/resume.
                    if self._cua_backend is None or self._cua_backend_mode != mode:
                        def warm_cua():
                            try:
                                self._ensure_cua_runner(mode, self.killed, None)
                                self.log("Route", f"{mode} ready")
                            except Exception as exc:
                                self.log("Error", f"{mode} warm failed · {exc}")
                        threading.Thread(target=warm_cua, name="cua-warm", daemon=True).start()
                elif policy != "Rules only":
                    def report_route(msg):
                        self.log("Route",msg)
                    if policy=="Trained":
                        from app.wayfind_advisor import Advisor
                        selector = Advisor(report_route)
                    else:
                        from app.local_suggestions import LocalSuggestions
                        selector = LocalSuggestions(report_route,policy)
                    self.suggestions = selector
                listen_kwargs = dict(trace=self.trace, conversational=True,
                                     report=report if self.activity else None,
                                     endpoint_frames=self.flags.endpoint_frames)
                if is_cua:
                    listen_kwargs["raw_mode"] = True
                    listen_kwargs["mic_gate"] = self.mic_gate
                listen(engine,stop,capture_speech,post,**listen_kwargs)
            except Exception as exc:
                self.log("Error",name+" · "+type(exc).__name__)
                post("mic_error",str(exc) or "Speech model unavailable")
            finally:
                started = time.monotonic()
                self.suggestions = None
                try:
                    if selector:
                        selector.close()
                finally:
                    # CRITICAL F8 FIX: in CUA modes keep voice engine warm across F8 pause/resume;
                    # only close on explicit model switch, fatal error, or app exit/Ctrl+E.
                    with self._voice_lock:
                        keep_warm = (is_cua and not self.killed.is_set() and not self.closing
                                     and self._warm_voice is engine
                                     and id(engine) not in self._closed_voice_ids)
                    if not keep_warm:
                        self._close_voice_once(engine)
                        self.log("Timing",f"{name} · {policy} · released {(time.monotonic()-started)*1000:.0f} ms")
                    else:
                        self.log("Timing",f"{name} · {mode} · paused warm")
        self.audio_thread = threading.Thread(target=worker,daemon=True)
        self.audio_thread.start()

    def audio_event(self, event):
        stop,kind,data = event
        if stop is not self.audio_stop or stop.is_set() or not self.hands_free:
            return
        if kind=="voice_status":
            if self.activity:
                self.activity.status("Listening" if data.startswith("Listening") else "Hearing speech", True)
                self.log("Speech", data.split(" · F8")[0])
            if not self.working:
                self.status.config(text=self.session.status() or data)
            return
        if kind=="emergency_pause":
            self.abort()
            return
        if kind=="barge_in":
            self.pending.clear()
            if self.working:
                self.stop.set()
                self._cancel_cua()
                self.status.config(text="Stopping current step…")
            return
        if kind=="mic_error":
            self.log("Error", data)
            self.abort()
            self.status.config(text="Voice paused. "+data[:160])
            return
        if kind=="partial":
            if not self.working:
                self.last.config(text="Hearing · "+data[:100])
            return
        if kind=="stream_timing":
            turn,timing = data
            self.log("Timing",timing,turn)
            if self.activity:
                self.activity.models.config(text=timing.split(" · ")[0]+" · "+timing.rsplit(" · ",1)[-1])
            return
        text,target,end,*traced = data
        speech = traced[1] if len(traced)>1 else Speech(end,None)
        if "session" not in self.__dict__:
            self.session = Session()
        arrival = time.monotonic()
        turn = traced[0] if traced else None
        if not self.session.received(end,speech,arrival,getattr(turn,"id",None)):
            return
        parsed = command(text)
        if parsed in ("pause","never mind") or parsed.startswith("replace: "):
            text = parsed
        if getattr(self,"activity",None):
            self.log("Command", text, traced[0] if traced else None)
            if len(self.pending)>=4:
                self.log("Error", "Queue full")
            elif self.working and text != "pause":
                self.log("Route", "Replacing current request" if text.startswith("replace: ") else "Queued")
        if text=="pause" or len(self.pending)>=4:
            self.abort()
            return
        if text=="never mind":
            self.pending.clear()
            if self.working:
                self.stop.set()
                self._cancel_cua()
        if text.startswith("replace: "):
            self.pending.clear()
            text = text.removeprefix("replace: ")
            if self.working:
                self.stop.set()
                self._cancel_cua()
                self.status.config(text="Stopping the old request…")
        elif self._cua_mode() and self.working:
            # Immediate voice barge-in steering in CUA mode.
            self.pending.clear()
            self.stop.set()
            self._cancel_cua()
        self.pending.append((text,target,end,speech,turn,arrival))
        self.next_turn()

    def next_turn(self):
        if self.working or not self.hands_free or self.closing or self.killed.is_set():
            return
        if not self.pending:
            self.controls(True)
            self.root.title("AakashDive   /   Listening")
            if self.activity:
                self.activity.workflow.config(text=self.session.status())
            self.status.config(text=self.session.status() or "Listening · F8 pauses · Ctrl+E exits")
            return
        text,target,end,speech,turn,enqueued = self.pending.popleft()
        now = time.monotonic()
        if turn is not None:
            turn.begin("scheduling",start=enqueued)
            turn.end("scheduling",outcome="expired" if now-end>15 else "ok",end=now)
        if now-end>15:
            self.abort()
            self.status.config(text="Queued speech expired. F8 to resume.")
            return
        if self._cua_mode():
            # In CUA modes, bypass legacy regex Session.resolve so arbitrary
            # natural-language voice goals route straight to CuaRunner.
            goal_text = text.strip()
            if not goal_text or goal_text.lower() == "never mind":
                message = "Withdrawn · existing edits left intact"
                self.log("Result", message, turn)
                self.last.config(text=message)
                self.next_turn()
                return
            self.target = target
            self.controls(False)
            self.request.delete("1.0", "end")
            self.request.insert("1.0", goal_text)
            self.request.edit_modified(False)
            self.last.config(text="Heard · " + goal_text[:110])
            self.speech_deadline = end + 15
            self.prepare(turn=turn)
            return
        if not hasattr(self,"utterances"):
            self.utterances = Utterances()
        raw = text
        text = self.utterances.accept(raw,target,speech,end)
        if not text:
            if self.utterances.form_source:
                self.session.suspend()
                message = "Source selected · say Fill email in Shipping or name another field"
            else:
                message = "Waiting for the target"
            self.log("Route",message,turn)
            self.last.config(text=message)
            self.next_turn()
            return
        retry = (self.retry_focus if end < self.ignore_before and now-end<8
                 and text.lower().startswith("scroll ") else None)
        if end < self.ignore_before and command(text) and text!="never mind" and not retry:
            self.session.suspend()
            self.log("Ignored","Previous effect unconfirmed. Repeat the command.",turn)
            self.next_turn()
            return
        self.session.window_title = target[1][1] if target else ""
        decision = self.session.resolve(text,speech,end)
        self.live_context = speech,retry
        if len(self.utterances.sources)>1:
            self.log("Route","Joined speech · "+text,turn)
        if decision.edit or self.session.active:
            self.inverse = None
        if decision.command=="never mind" and not self.inverse:
            message = ("No verified previous selection." if decision.message=="restore"
                       else "Withdrawn · existing edits left intact")
            self.log("Result",message,turn)
            self.last.config(text=message)
            self.next_turn()
            return
        if not decision.command and not decision.edit:
            self.log("Result",decision.message,turn)
            self.last.config(text=decision.message)
            self.next_turn()
            return
        if decision.edit:
            self.log("Route","List draft · "+decision.message,turn)
        self.target = target
        self.controls(False)
        self.request.delete("1.0","end")
        self.request.insert("1.0",decision.command or text)
        self.request.edit_modified(False)
        self.last.config(text="Heard · "+text[:110])
        self.speech_deadline = end + 15
        self.prepare(turn=turn,edit=decision.edit)

    def prepare(self, *, turn=None, edit=None):
        if self.busy or self.killed.is_set():
            return
        if not self.hands_free:
            self.speech_deadline = None
        target = self.target if self.hands_free else capture_target()
        text = self.request.get("1.0","end-1c")
        live = getattr(self,"live_context",None) if self.hands_free else None
        self.retry_focus = None
        inverse,self.inverse = self.inverse,None
        cloud = self.cloud.get()
        self.clear()
        self.controls(True)
        self.stop = stop = threading.Event()
        self.epoch += 1
        epoch = self.epoch
        self.turn = turn = turn or (self.trace.begin_turn() if self.trace else None)
        self.working = True
        if self._cua_mode():
            if not text.strip():
                self.working = False
                self.controls(False)
                return
            self.status.config(text=f"Running {self.mode_name.get()} · Ctrl+E exits")
            mode = self.mode_name.get()
            typed = not self.hands_free
            pointer = (lambda kind,data:self.events.put(("cursor",(kind,data)))) if self.independent.get() else None
            def cua_worker():
                try:
                    from app.cua_loop import RunResult
                    started = time.monotonic()
                    message = run_window_command(text, target, stop, turn=turn, epoch=epoch, typed=typed)
                    if message is not None:
                        result = RunResult("done", text, 1, (), message, epoch=epoch,
                                           elapsed_ms=(time.monotonic()-started)*1000)
                    else:
                        runner = self._ensure_cua_runner(mode, stop, pointer)
                        result = runner.run(text, stop=stop, trace=self.trace, turn=turn)
                    self.events.put(("cua_done", result))
                except Exception as exc:
                    self.events.put(("error", str(exc) or type(exc).__name__))
            self.executor = threading.Thread(target=cua_worker, daemon=True)
            self.executor.start()
            return
        self.status.config(text="Preparing command…" if self.hands_free else "Preparing your preview…")
        def worker():
            try:
                key = configured_key() if cloud else ""
                routes = set()
                self.log("Route", "Checking Windows commands locally", turn)
                with u.UIAutomationInitializerInThread():
                    observer = WindowObserver()
                    bound = current_target(edit) if edit else target
                    onset = observer.snapshot(bound[0], epoch=epoch) if bound else None
                    if edit:
                        goals = (Goal("Windows","Check list and apply edit",("collection",edit,*bound)),)
                    elif text=="never mind":
                        if not inverse or not onset or onset.target_tag!=inverse.target_tag or not onset.focused:
                            raise ValueError("No verified selection to restore in this window.")
                        goals = (Goal("Windows","Restore previous selection",("restore_selection",inverse,*target)),)
                    else:
                        goals = None
                        if live:
                            speech,retry = live
                            if retry and (not target or live_plan.executable(target[1])!=retry):
                                raise live_plan.Reply("Requested app focus still unconfirmed.")
                            goals = live_plan.route(text,target,speech,onset,stop,self.recent,suggestions=self.suggestions)
                        if goals is None:
                            try:
                                goals = contextual_plan(text,target,key,routes,turn=turn)
                            except ValueError as exc:
                                if not live or "No confident installed app match" not in str(exc):
                                    raise
                                goals = live_plan.route(text,target,speech,onset,stop,self.recent,visible_only=True,suggestions=self.suggestions)
                    targets = {}
                    for i, goal in enumerate(goals or ()):
                        if goal.app=="Windows" and goal.payload[0] not in ("open","visit") and goal.payload[2]:
                            hwnd = goal.payload[2]
                            snap = onset if onset and onset.hwnd == hwnd else observer.snapshot(hwnd, epoch=epoch)
                            targets[i] = snap.target_tag
                if stop.is_set():
                    raise RuntimeError("Stopped.")
                if goals is None:
                    self.log("Route", "Workflow planner", turn)
                    goals = desktop_plan(text,key,routes=routes,cancelled=stop.is_set,turn=turn)
                self.events.put(("plan",(goals,"Mistral 5 Flash" if routes else "Local",targets)))
            except live_plan.Reply as exc:
                self.events.put(("reply",str(exc)))
            except Exception as exc:
                self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def approve(self):
        if self.killed.is_set() or self.stop.is_set() or not self.preview or self.busy or time.monotonic()>self.preview:
            self.clear()
            self.status.config(text="Please preview the task again.")
            return
        self.preview = None
        self.controls(True)
        self.status.config(text="Keep the app focused. Ctrl+E exits." if self.independent.get()
                           else "Keep the pointer still. Ctrl+E exits.")
        goals,vision = self.goals,self.vision.get()
        immediate = self.hands_free
        stop, turn, epoch, targets = self.stop, self.turn, self.epoch, self.approved_targets
        deadline = self.speech_deadline
        if immediate:
            self.session.dispatched()
            self.root.title("AakashDive   /   Running")
            self.status.config(text="Running voice command · Ctrl+E exits")
        pointer = (lambda kind,data:self.events.put(("cursor",(kind,data)))) if self.independent.get() else None
        def progress(index,app,value):
            if value is None:
                self.log("Tool", f"{index+1}/{len(goals)}  {app} · {goals[index].title}", turn)
            self.events.put(("step",(index,app,value is not None)))
        def worker():
            try:
                with u.UIAutomationInitializerInThread():
                    if stop.wait(.08 if immediate else .6):
                        raise RuntimeError("Stopped.")
                    if immediate and deadline is not None and time.monotonic() > deadline:
                        raise RuntimeError("Speech request expired during planning. Repeat the request.")
                    verifier = None
                    if vision and any(g.app=="Calculator" or (g.app=="Paint" and not pointer) for g in goals):
                        if self.verifier is None:
                            self.events.put(("loading",None))
                            self.verifier = Verifier(stop,WORKFLOW,vision_fallback=self.flags.vision_fallback).__enter__()
                        verifier = self.verifier
                        verifier.stop = stop
                    if immediate and deadline is not None and time.monotonic() > deadline:
                        raise RuntimeError("Speech request expired before execution. Repeat the request.")
                    if goals[0].app=="Windows" or pointer is None:
                        self.events.put(("cursor",("follow",None)))
                    if goals[0].app=="Windows":
                        inverses = []
                        window, receipts = run_routed(goals,stop,progress,turn=turn,epoch=epoch,
                                                      approved_targets=targets,inverses=inverses)
                        if inverses:
                            self.events.put(("inverse",inverses[-1]))
                        if self.activity and len(receipts)>1:
                            for i, receipt in enumerate(receipts):
                                self.log("Result", f"Step {i+1} · {receipt.status}", turn)
                        self.events.put(("direct_done",(window,receipts[-1].status)))
                        return
                    run_goals(goals,stop,progress,None,verifier,pointer)
                    if verifier:
                        verifier.reset_task()
                        self.idle_until = time.monotonic()+180
                self.events.put(("done",None))
            except Exception as exc:
                self.release_model()
                self.events.put(("error",str(exc)))
        self.executor = threading.Thread(target=worker,daemon=True)
        self.working = True
        self.executor.start()

    def abort(self):
        self.session.message_draft = ""
        self.utterances = Utterances()
        self.recent = self.retry_focus = None
        self.inverse = None
        self.session.settle(False)
        self.session.suspend()
        if self.activity:
            self.activity.status("Paused", False)
            self.activity.models.config(text="Paused · Panel to switch models")
            self.log("Result", "Paused · pending commands cleared")
        self.hands_free = False
        self.audio_stop.set()
        self.pending.clear()
        self.last_window = None
        if not self.working:
            self.controls(False)
        self.root.title("AakashDive   /   Paused")
        self.stop.set()
        self._cancel_cua()
        self.target = None
        self.voice.config(text="Start listening",state="disabled" if self.busy else "normal")
        self.clear()
        self.pointer.hide()
        self.run.config(state="disabled")
        self.status.config(text="Paused · F8 resumes hands-free control · Ctrl+E exits")

    def close(self):
        self.closing = True
        self.abort()
        self.release_cua_workers()
        self._release_warm_voice()

    def poll(self):
        if self.killed.is_set():
            self.stop.set()
            self.pointer.hide()
            self.root.withdraw()
            if (self.executor and self.executor.is_alive()) or (self.audio_thread and self.audio_thread.is_alive()):
                self.root.after(20,self.poll)
                return
            self.root.destroy()
            return
        if self.preview and time.monotonic()>=self.preview:
            self.clear()
            self.status.config(text="Preview expired. Preview again to continue.")
        while not self.events.empty():
            kind,data = self.events.get_nowait()
            if kind=="inverse":
                if not self.stop.is_set():
                    self.inverse = data
                continue
            if kind=="debug":
                self.activity.add(*data)
                continue
            if kind=="voice_key":
                self.speak()
                continue
            if kind=="audio":
                self.audio_event(data)
                continue
            if kind=="loading":
                if not self.stop.is_set():
                    self.status.config(text="Loading GUI-Owl on the GPU… Ctrl+E exits.")
                continue
            if kind=="cursor":
                if not self.stop.is_set():
                    self.pointer.update(*data)
                continue
            if kind=="cua_step":
                if self.stop.is_set():
                    continue
                step_num, receipt = data
                self.log("Tool", f"Step {step_num} · {receipt.action.op} ({receipt.status})", self.turn)
                self.status.config(text=f"Step {step_num} · {receipt.action.op} · {receipt.status}")
                continue
            if kind=="step":
                if self.stop.is_set():
                    continue
                i,app,done = data
                if done and self.hands_free:
                    self.session.mark("checking")
                self.complete = i+int(done)
                self.render()
                self.status.config(text=f"{i+1} / {len(self.goals)}    {app}    "+("Done" if done else "Working…"))
                continue
            self.working = False
            if self.stop.is_set():
                self.session.settle(False)
                if self.hands_free and self.pending:
                    self.pointer.hide()
                    self.clear()
                    self.last_window = None
                    self.next_turn()
                    continue
                self.abort()
            elif kind=="cua_done":
                result = data
                summary = f"{result.status} ({result.steps} steps, {result.elapsed_ms:.0f} ms) · {result.message}"
                self.log("Result", summary, self.turn)
                self.last.config(text=(result.message or result.status)[:350])
                self.pointer.hide()
                self.clear()
                self.request.config(state="normal")
                self.request.delete("1.0","end")
                self.request.edit_reset()
                self.request.edit_modified(False)
                self.status.config(text=(result.message or f"CUA {result.status}")[:200])
                if self._tts is not None and result.status in ("ask", "done") and result.message:
                    self._tts.speak(result.message[:180])
            elif kind=="reply":
                self.log("Result",data,self.turn)
                self.last.config(text=data[:350])
                self.clear()
            elif kind=="plan":
                self.goals,route,self.approved_targets = data
                self.log("Route", f"{route} · {len(self.goals)} planned step(s)", self.turn)
                self.preview = time.monotonic()+90
                self.status.config(text=route+" · Review all steps. "+("Drawings create PNGs in runs/windows." if self.independent.get()
                                        else "Physical mouse will move."))
                self.render()
                if self.goals[0].app=="Windows":
                    self.status.config(text="Review the app and action. Direct input can change existing work.")
            elif kind in ("done","direct_done"):
                if (kind=="direct_done" and data[1]=="verified" and getattr(self,"goals",())
                        and self.goals[-1].payload[0]=="navigate"):
                    self.recent = self.goals[-1].payload[1]
                if self.hands_free:
                    self.session.settle(kind=="done" or data[1]=="verified")
                    if self.session.active:
                        self.log("Result",self.session.status(),self.turn)
                result = data[1] if kind=="direct_done" else "Workflow finished"
                if result=="unknown" and self.goals and self.goals[-1].payload[0]=="refresh":
                    result = "Refresh shortcut sent · page reload unconfirmed"
                self.log("Result", result, self.turn)
                self.last_window = data[0] if kind=="direct_done" else None
                if kind=="direct_done" and data[1] != "verified":
                    self.ignore_before = time.monotonic()
                self.clear()
                self.pointer.hide()
                self.request.config(state="normal")
                self.request.delete("1.0","end")
                self.request.edit_reset()
                self.request.edit_modified(False)
                self.target = None
                self.status.config(text="Action sent. Check the result in the app."
                                   if kind=="direct_done" else "Verified. Your work is open in the apps. Save what you want to keep.")
            else:
                self.log("Error", data, self.turn)
                if self.goals and self.goals[-1].payload[0]=="open" and "didn't focus" in data:
                    from app.windows_direct import KNOWN_EXES
                    self.retry_focus = KNOWN_EXES.get(self.goals[-1].payload[2].lower())
                if self.hands_free:
                    self.session.settle(False)
                    if self.session.active:
                        self.log("Result",self.session.status(),self.turn)
                self.ignore_before = time.monotonic()
                self.last_window = None
                self.target = None
                self.clear()
                self.pointer.hide()
                self.status.config(text=data[:200] or "I stopped. Please check the active window.")
            self.voice.config(text="Start listening")
            self.controls(False)
            if self.hands_free and not self.stop.is_set() and not self.closing:
                if kind=="plan":
                    self.approve()
                else:
                    if kind=="error":
                        self.last.config(text="Skipped · "+data[:120])
                    self.next_turn()
        if self.stop.is_set():
            if self.working:
                self.pointer.hide()
        else:
            self.pointer.refresh()
        if not self.busy and (self.closing or time.monotonic()>=self.idle_until):
            self.release_model()
        if self.closing and not self.busy and not (self.audio_thread and self.audio_thread.is_alive()):
            self.root.destroy()
        else:
            self.root.after(20,self.poll)


if __name__=="__main__":
    enable_dpi_awareness()
    root = tk.Tk()
    try:
        import sys
        mode = None
        if "--mistral-realtime" in sys.argv:
            mode = MODE_MISTRAL
        elif "--local-cua" in sys.argv:
            mode = MODE_LOCAL_CUA
        panel = Panel(root, debug="--debug" in sys.argv, trained="--trained" in sys.argv, mode=mode)
        if panel.activity:
            root.after(350, root.iconify)
    except RuntimeError as exc:
        from tkinter import messagebox
        messagebox.showerror("AakashDive unavailable", f"Cannot reserve Ctrl+E and F8. {exc}")
        raise SystemExit(1)
    try:
        root.mainloop()
    finally:
        panel.audio_stop.set()
        panel.release_cua_workers()
        panel._release_warm_voice()
        if panel.audio_thread:
            panel.audio_thread.join()
        panel.hotkeys.__exit__()
        panel.release_model()
