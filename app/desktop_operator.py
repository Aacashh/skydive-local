"""AakashDive native Windows task panel. Spoken commands run automatically. Typed tasks use preview."""
import queue
from collections import deque
from contextlib import nullcontext
from ctypes import wintypes as w
import inspect
import os
import secrets
import sys
import threading
import time
import tkinter as tk
import weakref
from tkinter import ttk

import uiautomation as u
from cua_protocol import format_ril_subaction

from app.local_voice import listen, command
from app.voice_models import CHOICES, DESKTOP, REALTIME, WHISPER, available_voice_models, load_voice
from app.conversation import Session, Speech, Utterances
from app.live_history import SessionLog
from app.turn_trace import Trace
from app.escalation import build_stuck_fallback_decision, classify_escalation
from app.api_cost import SessionCostTracker, set_cost_tracker
from app.preemption import PreemptionController, PriorityCommand, is_stop_only_command
from app.scroll_context import (
    ScrollSession,
    is_mic_pause_command,
    is_scroll_stop_command,
    matches_scroll_target,
    parse_scroll_command,
    resolve_scroll_target,
)
from app.composition import (
    CompositionSession,
    DEFAULT_DRAFT_MODEL,
    classify_followup,
    detect_composition_start,
    generate_composed_text,
)
from app.resume_context import Resume, attachment_task, configured_resume_path, draft_request
from app import live_plan
from app.windows_collection import capture_speech, current_target
from app.mistral_voice import configured_key
from app.native_plan import Goal, desktop_plan
from app.windows_apps import run_goals
from app.windows_guard import EmergencyKey, api, user
from app.windows_direct import (
    capture_target,
    contextual_plan,
    execute_scroll_burst,
    run_routed,
    run_window_command,
)
from app.windows_observer import WindowObserver, is_visible, is_minimized
from app.windows_focus import focus_window, safe_identity
from app.windows_mouse import foreground, metric
from app.runtime_flags import Flags
from app.clarifier import Clarification, PendingClarification, assess_command, resolve_clarification
from windows_vision import installed, WORKFLOW, Verifier
from app.agent_cursor import AgentCursor, clamp_bubble_text, get_parent
from app.window_cloak import cloak_tk_window, top_level_hwnd
from app.desktop_perception import (
    API_TARGET_SIZE,
    DESKFORGE_CPU_VIT_PROFILE,
    DESKFORGE_VISION_PROFILE,
    LOCAL_9B_VISION_PROFILE,
    LOCAL_TARGET_SIZE,
    MISTRAL_VISION_PROFILE,
    enable_dpi_awareness,
    primary_monitor_rect,
)
from app.vram_budget import plan_stt_device, query_vram_mib

# Ensure Win32, UIA, screen capture and SendInput share one physical DPI space.
enable_dpi_awareness()
show_window = api(user, "ShowWindow", w.BOOL, w.HWND, w.INT)

MODE_MISTRAL = "Mistral Realtime CUA"
MODE_LOCAL_CUA = "Local 9B CUA"
MODE_LEGACY = "Rules Legacy"
MODE_DESKFORGE = "DeskForge-Qwen3.5-4B"
LOCAL_MODES = (MODE_LOCAL_CUA, MODE_DESKFORGE)
RUNTIME_MODES = (MODE_MISTRAL, *LOCAL_MODES, MODE_LEGACY)
LOCAL_CHOICES = {
    MODE_DESKFORGE: MODE_DESKFORGE,
    "Qwen3.5-9B · Vision": MODE_LOCAL_CUA,
    "Qwen3.5-9B · Suggestions": "9B",
    "Qwen3.5-4B · Suggestions": "4B",
    "Qwen3.5-4B · Trained adapter": "Trained",
    "Rules only": "Rules only",
}

BG = "#f5f6f2"
INK = "#142f34"
ACCENT = "#006958"
HUD_BG = "#0f151e"
HUD_SURFACE = "#16202d"
HUD_BORDER = "#243244"
HUD_FG = "#eaf2fb"
HUD_MUTED = "#8ea4ba"
HUD_MINT = "#3ee6b8"
HUD_AMBER = "#f4b961"
HUD_RED = "#ff8580"
SWATCH = {"Indigo":"#3d49cb","Rose":"#ed6990","Turquoise":"#00a5d4"}
EXAMPLE = "Calculate 42 * 7 then note Total = {result} then draw a house and add a tree"


class Panel:
    suggestions = None
    audio_thread = None
    activity = None
    inverse = None
    recent = None
    retry_focus = None
    hud_hwnd = 0
    hud_capture_excluded = False
    _drawer_open = False
    _pending_clarification = None
    _request_focused = False
    debug_mode = False
    _cloud_enabled_cached = False
    _turn_counter = 0
    _escalated_backend = None
    _escalated_perception = None
    _escalated_tts = None
    _active_cua_runner = None
    _approved_risky_once = False
    _last_risky_reason = ""
    _last_risky_action = None
    session_log = None
    _preempt = None
    _composition = None
    _scroll_session = None
    _last_scroll_stop_at = 0.0
    cost_tracker = None
    cost_label = None
    cost_detail = None
    _cost_listener = None
    restart_btn = None
    restart_drawer_btn = None

    def __init__(self,root,*,flags=None,trace=None,debug=False,trained=False,mode=None,show_bubble=True,cloud_escalate=None):
        enable_dpi_awareness()
        self.root = root
        self.debug_mode = bool(debug)
        self._drawer_open = False
        self._drag_origin = None
        root.title("AakashDive")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.96)
        except tk.TclError:
            pass
        root.configure(bg=HUD_BORDER, padx=1, pady=1)

        resolved_mode = mode if mode in RUNTIME_MODES else MODE_LEGACY
        self.mode_name = tk.StringVar(master=root, value=resolved_mode)
        default_cloud = (
            bool(cloud_escalate)
            if cloud_escalate is not None
            else ((resolved_mode == MODE_MISTRAL) or (not debug and bool(configured_key())))
        )
        self.cloud = tk.BooleanVar(master=root, value=default_cloud)
        self._cloud_enabled_cached = default_cloud
        self.cloud.trace_add(
            "write",
            lambda *_: setattr(self, "_cloud_enabled_cached", bool(self.cloud.get())),
        )
        self.independent = tk.BooleanVar(master=root, value=True)
        self.cursor_bubble = tk.BooleanVar(master=root, value=bool(show_bubble))
        try:
            self.pointer = AgentCursor(root, show_bubble=bool(show_bubble))
        except TypeError:
            self.pointer = AgentCursor(root)
        self.vision = tk.BooleanVar(master=root)
        self.som = tk.BooleanVar(master=root, value=False)
        self.memory_enabled = tk.BooleanVar(master=root, value=True)
        self._memory_enabled_cached = True
        self.memory_enabled.trace_add(
            "write",
            lambda *_: setattr(self, "_memory_enabled_cached", bool(self.memory_enabled.get())),
        )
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
        self._turn_lock = threading.Lock()
        self._turn_counter = 0
        _aw_mod = sys.modules.get("app.activity_window")
        _aw_slog = getattr(_aw_mod, "SessionLog", None) if _aw_mod is not None else None
        _slog_cls = _aw_slog if (_aw_slog is not None and _aw_slog is not SessionLog) else SessionLog
        self.session_log = _slog_cls()
        self.trace = trace if trace is not None else Trace(
            sink=self._on_trace_span,
            id_factory=iter(self._next_turn_num, None),
        )
        self.flags = flags or Flags.default()
        self.turn = None
        self.epoch = 0
        self._preempt = PreemptionController()
        self._resume = None
        self._composition = CompositionSession()
        self._scroll_session = ScrollSession()
        self.cost_tracker = SessionCostTracker()
        set_cost_tracker(self.cost_tracker)
        self._cost_listener = lambda snap: self.events.put(("cost_update", snap))
        self.cost_tracker.add_listener(self._cost_listener)
        self.approved_targets = {}
        self.speech_deadline = None
        if resolved_mode == MODE_MISTRAL:
            default_voice = REALTIME
        elif resolved_mode in LOCAL_MODES:
            default_voice = DESKTOP
        elif debug:
            default_voice = DESKTOP
        else:
            default_voice = REALTIME if configured_key() else DESKTOP
        self.voice_name = tk.StringVar(master=root, value=default_voice)
        self.policy_name = tk.StringVar(master=root, value="Trained" if trained else ("9B" if debug else "Rules only"))
        self.audio_stop = threading.Event()
        self.mic_gate = threading.Event()
        self._voice_lock = threading.Lock()
        self._cua_lock = threading.Lock()
        # Only model builders wait for server startup. Tk and audio use _cua_lock.
        self._cua_init_lock = threading.Lock()
        self._cua_generation = 0
        self._closed_voice_ids = weakref.WeakSet()
        self._warm_voice = None
        self._warm_voice_name = None
        self._warm_voice_device = None
        self._last_ctx_push = (0.0, "", ())
        self._last_partial_prewarm = 0.0
        self._cua_backend = None
        self._cua_backend_mode = None
        self._cua_perception = None
        self._cua_runner = None
        self._active_cua_runner = None
        self._escalated_backend = None
        self._escalated_perception = None
        self._escalated_tts = None
        self._approved_risky_once = False
        self._last_risky_reason = ""
        self._last_risky_action = None
        self._cua_warm_mode = None
        self._cua_warm_stop = threading.Event()
        self._cua_warm_thread = None
        self._tts = None
        self._memory_store = None
        self._memory_retriever = None
        self._memory_consolidator = None
        self._init_memory()
        self._pending_clarification = None
        self._request_focused = False
        self.pending = deque()
        self.session = Session()
        self.utterances = Utterances()
        self.working = False
        self.last_window = None
        self.ignore_before = 0.
        self.hands_free = False

        # Dark sleek combobox styling for the minimalistic floating HUD.
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Hud.TCombobox",
            fieldbackground=HUD_SURFACE,
            background=HUD_SURFACE,
            foreground=HUD_FG,
            arrowcolor=HUD_MUTED,
            bordercolor=HUD_BORDER,
            lightcolor=HUD_SURFACE,
            darkcolor=HUD_SURFACE,
            selectbackground=HUD_SURFACE,
            selectforeground=HUD_FG,
            padding=(6, 2),
        )
        style.map(
            "Hud.TCombobox",
            fieldbackground=[("readonly", HUD_SURFACE), ("disabled", "#121a24")],
            foreground=[("readonly", HUD_FG), ("disabled", "#55687d")],
            background=[("active", "#1d2a3b"), ("readonly", HUD_SURFACE)],
        )

        card = self._card = tk.Frame(root, bg=HUD_BG, padx=10, pady=7)
        card.pack(fill="both", expand=True)

        # Row 1: Draggable minimalistic control bar (grip + status dot + Mic toggle + Mode + icons).
        header = self._header = tk.Frame(card, bg=HUD_BG)
        header.pack(fill="x")
        grip = tk.Label(header, text="⋮⋮", bg=HUD_BG, fg="#536880", font=("Segoe UI", 9, "bold"),
                        cursor="fleur", padx=2)
        grip.pack(side="left")
        self._dot = tk.Label(header, text="●", bg=HUD_BG, fg=HUD_MUTED, font=("Segoe UI", 9), padx=3)
        self._dot.pack(side="left")
        self.voice = tk.Button(
            header,
            text="○ Mic Off",
            command=self.speak,
            bg=HUD_SURFACE,
            fg=HUD_MUTED,
            activebackground="#1d2b3b",
            activeforeground=HUD_FG,
            relief="flat",
            bd=0,
            padx=9,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        self.voice.pack(side="left", padx=(2, 6))

        mode_box = ttk.Combobox(
            header,
            textvariable=self.mode_name,
            values=RUNTIME_MODES,
            width=21,
            state="readonly",
            style="Hud.TCombobox",
            font=("Segoe UI", 8),
        )
        mode_box.pack(side="left", fill="x", expand=True, padx=(0, 6))
        mode_box.bind("<<ComboboxSelected>>", self._on_mode_selected)

        exit_btn = tk.Button(
            header,
            text="×",
            command=lambda: self.kill("Exit"),
            bg=HUD_BG,
            fg=HUD_MUTED,
            activebackground="#3a1d24",
            activeforeground=HUD_RED,
            relief="flat",
            bd=0,
            padx=6,
            pady=1,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        exit_btn.pack(side="right")

        self._drawer_btn = tk.Button(
            header,
            text="⚙",
            command=self.toggle_drawer,
            bg=HUD_BG,
            fg=HUD_MUTED,
            activebackground=HUD_SURFACE,
            activeforeground=HUD_FG,
            relief="flat",
            bd=0,
            padx=5,
            pady=1,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        self._drawer_btn.pack(side="right", padx=(0, 2))

        self.debug_btn = tk.Button(
            header,
            text="DBG",
            command=self.toggle_debug,
            bg=HUD_BG,
            fg="#5f748c",
            activebackground=HUD_SURFACE,
            activeforeground=HUD_MINT,
            relief="flat",
            bd=0,
            padx=5,
            pady=2,
            font=("Consolas", 8, "bold"),
            cursor="hand2",
        )
        self.debug_btn.pack(side="right", padx=(0, 2))

        self.cancel = tk.Button(
            header,
            text="■",
            command=self.abort,
            bg="#2b1920",
            fg=HUD_RED,
            activebackground="#44222c",
            activeforeground="#ffb5af",
            relief="flat",
            bd=0,
            padx=6,
            pady=1,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        self.cancel.pack(side="right", padx=(0, 3))

        self.restart_btn = tk.Button(
            header,
            text="↻",
            command=self.restart_session,
            bg="#162638",
            fg="#91d5ff",
            activebackground="#213852",
            activeforeground=HUD_FG,
            relief="flat",
            bd=0,
            padx=6,
            pady=1,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.restart_btn.pack(side="right", padx=(0, 3))

        # Collapsible clarification banner (hidden unless agent asks a question).
        clar_frame = self._clar_frame = tk.Frame(
            card,
            bg="#1a2636",
            highlightbackground=HUD_AMBER,
            highlightthickness=1,
            padx=8,
            pady=6,
        )
        clar_top = tk.Frame(clar_frame, bg="#1a2636")
        clar_top.pack(fill="x")
        tk.Label(
            clar_top,
            text="?",
            bg=HUD_AMBER,
            fg=HUD_BG,
            font=("Segoe UI", 8, "bold"),
            width=2,
        ).pack(side="left", anchor="n", padx=(0, 6), pady=(1, 0))
        self.clar_label = tk.Label(
            clar_top,
            text="",
            bg="#1a2636",
            fg=HUD_FG,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=370,
        )
        self.clar_label.pack(side="left", fill="x", expand=True)
        self._clar_dismiss_btn = tk.Button(
            clar_top,
            text="×",
            command=self._dismiss_clarification,
            bg="#1a2636",
            fg=HUD_MUTED,
            activebackground="#3a1d24",
            activeforeground=HUD_RED,
            relief="flat",
            bd=0,
            padx=4,
            pady=0,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self._clar_dismiss_btn.pack(side="right", anchor="n", padx=(4, 0))
        self._clar_buttons = tk.Frame(clar_frame, bg="#1a2636")

        # Row 2: Floating input textbox (untouchable by the agent) + submit button.
        input_wrap = self._input_wrap = tk.Frame(
            card,
            bg=HUD_SURFACE,
            highlightbackground=HUD_BORDER,
            highlightcolor=HUD_MINT,
            highlightthickness=1,
        )
        input_wrap.pack(fill="x", pady=(6, 3))
        self.request = tk.Text(
            input_wrap,
            font=("Segoe UI", 10),
            height=1,
            width=38,
            wrap="none",
            bg=HUD_SURFACE,
            fg=HUD_FG,
            insertbackground=HUD_MINT,
            selectbackground="#23485c",
            selectforeground=HUD_FG,
            borderwidth=0,
            relief="flat",
            padx=8,
            pady=5,
            undo=True,
        )
        self.request.pack(side="left", fill="x", expand=True)
        self._placeholder = tk.Label(
            input_wrap,
            text="Type a command and press Enter…",
            bg=HUD_SURFACE,
            fg="#5f748c",
            font=("Segoe UI", 10),
            anchor="w",
            cursor="xterm",
        )
        self._placeholder.bind("<Button-1>", self._focus_request)
        self.request.bind("<Button-1>", self._focus_request, add="+")
        self.request.bind("<FocusIn>", self._on_request_focus_in, add="+")
        self.request.bind("<FocusOut>", self._on_request_focus_out, add="+")
        self.request.bind("<KeyPress>", self._on_request_key_press, add="+")
        self.request.bind("<KeyRelease>", self._schedule_placeholder_refresh, add="+")
        self.request.bind("<<Paste>>", self._schedule_placeholder_refresh, add="+")
        self.request.bind("<<Cut>>", self._schedule_placeholder_refresh, add="+")
        self.request.bind("<<Clear>>", self._schedule_placeholder_refresh, add="+")
        self.request.bind("<Return>", self._on_request_return)
        self.request.edit_modified(False)
        self.request.bind("<<Modified>>", self.changed)

        self._send_btn = tk.Button(
            input_wrap,
            text="↵",
            command=self.submit_text,
            bg="#144337",
            fg=HUD_MINT,
            activebackground="#1c5c4c",
            activeforeground="white",
            relief="flat",
            bd=0,
            padx=9,
            pady=3,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        self._send_btn.pack(side="right", padx=3, pady=3)
        self._refresh_placeholder()

        # Row 3: Compact 1-line status strip + live Mistral API session cost pill.
        status_bar = self._status_bar = tk.Frame(card, bg=HUD_BG)
        status_bar.pack(fill="x")
        self.status = tk.Label(
            status_bar,
            text="Preparing speech…",
            font=("Segoe UI", 8),
            bg=HUD_BG,
            fg=HUD_MUTED,
            anchor="w",
            justify="left",
            wraplength=340,
        )
        self.status.pack(side="left", fill="x", expand=True)
        self.cost_label = tk.Label(
            status_bar,
            text=self.cost_tracker.snapshot().hud_text(),
            font=("Consolas", 8, "bold"),
            bg=HUD_SURFACE,
            fg=HUD_MUTED,
            padx=6,
            pady=1,
            cursor="hand2",
        )
        self.cost_label.pack(side="right", padx=(6, 0))
        self.cost_label.bind("<Button-1>", lambda _e: self.toggle_drawer())

        # Collapsible Options Drawer (hidden by default so the floating HUD stays minimal).
        drawer = self._drawer = tk.Frame(card, bg=HUD_BG, pady=4)
        tk.Frame(drawer, bg=HUD_BORDER, height=1).pack(fill="x", pady=(2, 6))
        self.last = tk.Label(
            drawer,
            text="Try saying “Open Notepad”",
            font=("Segoe UI", 8),
            bg=HUD_BG,
            fg=HUD_MUTED,
            anchor="w",
            wraplength=430,
            justify="left",
        )
        self.last.pack(fill="x", pady=(0, 4))
        self.cost_detail = tk.Label(
            drawer,
            text=self.cost_tracker.snapshot().breakdown_text(),
            font=("Consolas", 8),
            bg=HUD_BG,
            fg=HUD_MINT,
            anchor="w",
            wraplength=430,
            justify="left",
        )
        self.cost_detail.pack(fill="x", pady=(0, 4))

        models = tk.Frame(drawer, bg=HUD_BG)
        models.pack(fill="x")
        self.local_label = tk.StringVar(master=root)
        self._sync_local_label()
        models.columnconfigure(1, weight=1)

        try:
            voice_choices = list(available_voice_models())
        except Exception:
            voice_choices = list(CHOICES)
        if default_voice not in voice_choices:
            voice_choices.append(default_voice)
        if not voice_choices:
            voice_choices = list(CHOICES)
        tk.Label(models, text="Voice", bg=HUD_BG, fg=HUD_MUTED, font=("Segoe UI", 8)).grid(row=0, column=0, sticky="w")
        voice_box = ttk.Combobox(
            models,
            textvariable=self.voice_name,
            values=tuple(voice_choices),
            width=30,
            state="readonly",
            style="Hud.TCombobox",
            font=("Segoe UI", 8),
        )
        voice_box.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        voice_box.bind("<<ComboboxSelected>>", self._on_voice_selected)

        tk.Label(models, text="Local model", bg=HUD_BG, fg=HUD_MUTED, font=("Segoe UI", 8)).grid(row=1, column=0, sticky="w")
        local_box = ttk.Combobox(
            models,
            textvariable=self.local_label,
            values=tuple(LOCAL_CHOICES),
            width=30,
            state="readonly",
            style="Hud.TCombobox",
            font=("Segoe UI", 8),
        )
        local_box.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=2)
        local_box.bind("<<ComboboxSelected>>", self._on_local_selected)

        # Preserve exact index order: [0]=voice, [1]=mode, [2]=local_model.
        self.selectors = [voice_box, mode_box, local_box]

        bubble_row = tk.Frame(drawer, bg=HUD_BG)
        bubble_row.pack(fill="x")
        self.resume_btn = tk.Button(bubble_row, text="Attach résumé…", command=self._toggle_resume,
                                    bg=HUD_SURFACE, fg=HUD_FG, relief="flat", font=("Segoe UI", 8))
        self.resume_btn.pack(side="right")
        self.bubble_option = tk.Checkbutton(
            bubble_row,
            bg=HUD_BG,
            fg=HUD_FG,
            selectcolor=HUD_SURFACE,
            activebackground=HUD_BG,
            activeforeground=HUD_FG,
            text="Cursor action bubble (max 5 words)",
            variable=self.cursor_bubble,
            command=self._on_bubble_toggled,
            font=("Segoe UI", 8),
        )
        self.bubble_option.pack(anchor="w")

        self.options = []
        for var, label in [
            (self.independent, "Offset Dive pointer · uses the Windows mouse for clicks"),
            (self.cloud, "Auto · Cloud re-routing for complex, creative, painting, self-intro & drafting tasks"),
            (self.memory_enabled, "Memory · persistent local recall, preferences & workflows"),
            (self.som, "Set-of-Marks · @id overlay (local/cloud RIL modes)"),
            (self.vision, "GUI-Owl v3 · local visual veto for native buttons (experimental)"),
        ]:
            opt = tk.Checkbutton(
                drawer,
                bg=HUD_BG,
                fg=HUD_FG,
                selectcolor=HUD_SURFACE,
                activebackground=HUD_BG,
                activeforeground=HUD_FG,
                text=label,
                variable=var,
                command=self.reset_preview,
                font=("Segoe UI", 8),
            )
            opt.pack(anchor="w")
            self.options.append(opt)
        self.vision_option = self.options[-1]
        self.check_model()

        row = tk.Frame(drawer, bg=HUD_BG)
        row.pack(fill="x", pady=(6, 4))
        self.review = tk.Button(row, text="Preview", command=self.prepare, bg=HUD_SURFACE, fg=HUD_FG,
                                relief="flat", padx=8, pady=3, font=("Segoe UI", 8))
        self.review.pack(side="left")
        self.clear_mem_btn = tk.Button(row, text="Clear memory", command=self.clear_memory, bg=HUD_SURFACE, fg=HUD_FG,
                                       relief="flat", padx=8, pady=3, font=("Segoe UI", 8))
        self.clear_mem_btn.pack(side="left", padx=(6, 0))
        self.restart_drawer_btn = tk.Button(
            row,
            text="Restart session",
            command=self.restart_session,
            bg=HUD_SURFACE,
            fg="#91d5ff",
            relief="flat",
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
        )
        self.restart_drawer_btn.pack(side="left", padx=(6, 0))
        self.run = tk.Button(row, text="Run on Windows", fg="white", bg=ACCENT, relief="flat",
                             padx=10, pady=3, command=self.approve, state="disabled", font=("Segoe UI", 8, "bold"))
        self.run.pack(side="left", padx=6)

        self.sheet = tk.Text(drawer, height=5, font=("Segoe UI", 9), wrap="word", bg=HUD_SURFACE, fg=HUD_FG,
                             bd=0, state="disabled", cursor="arrow")
        self.sheet.pack(fill="x", pady=(4, 4))
        self.art = tk.Canvas(drawer, bg="white", highlightthickness=0, height=130)
        self.art.pack(fill="both", expand=True)
        self.art.bind("<Configure>", lambda _: self.render())

        # Make header, grip, dot, status bar, and card background draggable.
        for widget in (card, header, grip, self._dot, status_bar, self.status):
            widget.bind("<ButtonPress-1>", self._start_drag, add="+")
            widget.bind("<B1-Motion>", self._on_drag, add="+")

        # Position hovering HUD cleanly near the bottom-center of the primary monitor.
        try:
            ml, mt, mr, mb = primary_monitor_rect(0)
            hud_w = 460
            hx = max(ml + 16, ml + (mr - ml - hud_w) // 2)
            hy = max(mt + 16, mb - 148)
            root.geometry(f"+{hx}+{hy}")
        except Exception:
            pass

        # Exclude floating HUD from screen capture and register as protected 'hud'.
        self.hud_hwnd, self.hud_capture_excluded = cloak_tk_window(root, role="hud", rounded=True)

        # Optional Debug UI: launch ONLY when debugging mode is active.
        if debug:
            self._launch_debug_window(trace)

        self.goals = ()
        self.complete = 0
        root.bind("<Escape>", lambda _: self.abort())
        self.hotkeys = EmergencyKey(self.kill, voice=self.voice_key)
        self.hotkeys.__enter__()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.closing = False
        self.poll()
        self.speak()
        def warm_apps():
            from app.windows_direct import installed_apps
            try:
                installed_apps()
            except Exception:
                pass
        threading.Thread(target=warm_apps, daemon=True).start()

    def _launch_debug_window(self, trace=None):
        if self.activity is not None:
            self.activity.show()
            return
        from app.activity_window import Activity, ActivityTrace
        if self.session_log is None:
            self.session_log = SessionLog()
        if trace is not None:
            self.trace = trace
        elif self.trace is None:
            self.trace = ActivityTrace(self.log)
        self.activity = Activity(
            self.root,
            self.speak,
            lambda: self.kill("Exit"),
            session_log=self.session_log,
            trace=self.trace,
        )
        self.debug_mode = True
        btn = getattr(self, "debug_btn", None)
        if btn is not None:
            btn.config(bg="#14352c", fg=HUD_MINT)
        self._refresh_cost_display()

    def _refresh_cost_display(self, snap=None):
        tracker = getattr(self, "cost_tracker", None)
        if snap is None:
            if tracker is None:
                return
            snap = tracker.snapshot()
        lbl = getattr(self, "cost_label", None)
        if lbl is not None:
            try:
                lbl.config(
                    text=snap.hud_text(),
                    fg=HUD_MINT if snap.total_usd > 0 else HUD_MUTED,
                )
            except tk.TclError:
                pass
        detail = getattr(self, "cost_detail", None)
        if detail is not None:
            try:
                detail.config(text=snap.breakdown_text())
            except tk.TclError:
                pass
        act = getattr(self, "activity", None)
        if act is not None and callable(getattr(act, "set_cost", None)):
            act.set_cost(snap.breakdown_text())

    def toggle_debug(self):
        """Optionally launch, restore, or minimize the capture-invisible Debug UI (never kills it)."""
        if self.activity is None:
            self._launch_debug_window()
            if self.activity:
                self.activity.status("Listening" if self.hands_free else "Paused", self.hands_free)
            return
        try:
            viewable = bool(self.activity.win.winfo_viewable())
        except tk.TclError:
            viewable = False
        if viewable:
            self.activity.minimize()
        else:
            self.activity.show()

    def toggle_drawer(self):
        self._drawer_open = not self._drawer_open
        if self._drawer_open:
            self._drawer.pack(fill="both", expand=True)
            self._drawer_btn.config(bg=HUD_SURFACE, fg=HUD_MINT)
            self.render()
        else:
            self._drawer.pack_forget()
            self._drawer_btn.config(bg=HUD_BG, fg=HUD_MUTED)
        try:
            self.root.geometry("")
        except tk.TclError:
            pass

    def _on_bubble_toggled(self):
        try:
            self.pointer.update("bubble", bool(self.cursor_bubble.get()))
        except Exception:
            pass

    def _focus_request(self, event=None):
        ph = getattr(self, "_placeholder", None)
        try:
            if str(self.request.cget("state")) != "disabled":
                self._request_focused = True
                if ph is not None:
                    ph.place_forget()
                self.request.focus_force()
                self._refresh_placeholder()
                if event is not None and event.widget is ph:
                    return "break"
        except tk.TclError:
            pass
        return None

    def _on_request_focus_in(self, _event=None):
        self._request_focused = True
        self._refresh_placeholder()

    def _on_request_focus_out(self, _event=None):
        self._request_focused = False
        self._refresh_placeholder()

    def _on_request_key_press(self, event=None):
        ph = getattr(self, "_placeholder", None)
        ch = (getattr(event, "char", "") or "") if event is not None else ""
        if ph is not None and ch and ch.isprintable():
            self._request_focused = True
            try:
                ph.place_forget()
            except tk.TclError:
                pass
        try:
            self.root.after_idle(self._refresh_placeholder)
        except tk.TclError:
            pass

    def _schedule_placeholder_refresh(self, _event=None):
        self._refresh_placeholder()
        try:
            self.root.after_idle(self._refresh_placeholder)
        except tk.TclError:
            pass

    def _refresh_placeholder(self):
        ph = getattr(self, "_placeholder", None)
        if ph is None:
            return
        try:
            disabled = str(self.request.cget("state")) == "disabled"
            empty = self.request.get("1.0", "end-1c") == ""
            try:
                tk_focused = self.root.focus_get() == self.request
            except (tk.TclError, KeyError):
                tk_focused = False
            focused = bool(getattr(self, "_request_focused", False) or tk_focused)
            if empty and not focused and not disabled:
                ph.place(in_=self.request, x=8, rely=0.5, anchor="w")
            else:
                ph.place_forget()
        except tk.TclError:
            pass

    def _set_request_text(self, text, *, reset_undo=False):
        try:
            self.request.config(state="normal")
            self.request.delete("1.0", "end")
            if text:
                self.request.insert("1.0", text)
            if reset_undo:
                self.request.edit_reset()
            self.request.edit_modified(False)
        except tk.TclError:
            pass
        self._refresh_placeholder()

    def _clear_request_text(self, *, reset_undo=False):
        self._set_request_text("", reset_undo=reset_undo)

    def _active_clarification(self):
        pending = getattr(self, "_pending_clarification", None)
        if pending is None:
            return None
        if time.monotonic() - pending.created_at > pending.ttl_s:
            self._clear_clarification()
            status = getattr(self, "status", None)
            if status is not None:
                try:
                    status.config(
                        text="Question expired · type or speak a command.",
                        fg=HUD_MUTED,
                    )
                except tk.TclError:
                    pass
            return None
        return pending

    def _clamp_hud_vertical(self):
        """Ensure expanding/collapsing HUD never pushes the textbox behind the taskbar."""
        try:
            self.root.update_idletasks()
            req_h = max(self.root.winfo_reqheight(), self.root.winfo_height())
            cur_x = self.root.winfo_x()
            cur_y = self.root.winfo_y()
            ml, mt, mr, mb = primary_monitor_rect(0)
            max_y = mb - req_h - 48
            new_y = max(mt + 16, min(cur_y, max_y))
            if new_y != cur_y:
                self.root.geometry(f"+{cur_x}+{new_y}")
        except Exception:
            pass

    def _show_clarification(self, clarification):
        frame = getattr(self, "_clar_frame", None)
        if frame is None:
            return
        try:
            self.clar_label.config(text=clarification.question)
            btn_box = self._clar_buttons
            for child in list(btn_box.winfo_children()):
                child.destroy()
            choices = []
            if clarification.suggested_rewrite:
                choices.append(("Yes", "yes", "#144337", HUD_MINT))
            elif clarification.candidates:
                for cand in clarification.candidates[:3]:
                    choices.append((cand, cand, HUD_SURFACE, HUD_FG))
            if choices:
                choices.append(("Cancel", None, "#2b1920", HUD_RED))
                for label, payload, bg, fg in choices:
                    cmd = (
                        self._dismiss_clarification
                        if payload is None
                        else (lambda val=payload: self._reply_clarification(val))
                    )
                    tk.Button(
                        btn_box,
                        text=label,
                        command=cmd,
                        bg=bg,
                        fg=fg,
                        activebackground="#1d2b3b",
                        activeforeground=HUD_FG,
                        relief="flat",
                        bd=0,
                        padx=8,
                        pady=2,
                        font=("Segoe UI", 8, "bold"),
                        cursor="hand2",
                    ).pack(side="left", padx=(0, 5))
                btn_box.pack(fill="x", pady=(5, 0))
            else:
                btn_box.pack_forget()
            input_wrap = getattr(self, "_input_wrap", None)
            if input_wrap is not None:
                frame.pack(before=input_wrap, fill="x", pady=(6, 0))
            else:
                frame.pack(fill="x", pady=(6, 0))
            if not getattr(self, "_drawer_open", False):
                self.root.geometry("")
            self._clamp_hud_vertical()
        except tk.TclError:
            pass

    def _hide_clarification(self):
        frame = getattr(self, "_clar_frame", None)
        if frame is None:
            return
        try:
            btn_box = getattr(self, "_clar_buttons", None)
            if btn_box is not None:
                for child in list(btn_box.winfo_children()):
                    child.destroy()
                btn_box.pack_forget()
            self.clar_label.config(text="")
            frame.pack_forget()
            self.root.geometry("")
            self._clamp_hud_vertical()
        except tk.TclError:
            pass

    def _set_clarification(self, clarification):
        if hasattr(self, "pending"):
            self.pending.clear()
        self._pending_clarification = PendingClarification(
            clarification=clarification,
            created_at=time.monotonic(),
        )
        self._show_clarification(clarification)
        try:
            self.last.config(text=clarification.question[:350])
            self.status.config(text=clarification.question[:200], fg=HUD_AMBER)
            self.root.title("AakashDive   /   Waiting for answer")
        except tk.TclError:
            pass

    def _clear_clarification(self):
        self._pending_clarification = None
        self._hide_clarification()
        status = getattr(self, "status", None)
        if status is not None:
            try:
                status.config(fg=HUD_MUTED)
            except tk.TclError:
                pass

    def _reply_clarification(self, reply_text):
        if self.busy or self.killed.is_set() or getattr(self, "closing", False):
            return
        self._set_request_text(reply_text)
        self.submit_text()

    def _dismiss_clarification(self):
        if getattr(self, "_pending_clarification", None) is None:
            return
        self._clear_clarification()
        self._clear_request_text()
        self.log("Result", "Cancelled.")
        try:
            self.last.config(text="Cancelled.")
            self.status.config(text="Cancelled.", fg=HUD_MUTED)
        except tk.TclError:
            pass
        if (
            self.hands_free
            and not self.working
            and not self.closing
            and not self.killed.is_set()
            and self.pending
        ):
            self.next_turn()

    def _start_drag(self, event):
        try:
            self._drag_origin = (event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y())
        except tk.TclError:
            self._drag_origin = None

    def _on_drag(self, event):
        origin = getattr(self, "_drag_origin", None)
        if origin is None:
            return
        sx, sy, wx, wy = origin
        nx = wx + (event.x_root - sx)
        ny = wy + (event.y_root - sy)
        try:
            vx = metric(76) or 0
            vy = metric(77) or 0
            vw = metric(78) or 1920
            vh = metric(79) or 1080
            win_w = max(120, self.root.winfo_width())
            win_h = max(48, self.root.winfo_height())
            nx = max(vx, min(vx + vw - win_w, nx))
            ny = max(vy, min(vy + vh - win_h, ny))
            self.root.geometry(f"+{nx}+{ny}")
        except Exception:
            pass

    def _on_request_return(self, _event=None):
        self.submit_text()
        return "break"

    def submit_text(self):
        """Submit the floating textbox command immediately (works with Mic On or Off)."""
        if self.killed.is_set() or getattr(self, "closing", False):
            return
        text = self.request.get("1.0", "end-1c").strip()
        if not text:
            return
        if self.working:
            s_sess = getattr(self, "_scroll_session", None)
            if s_sess is not None and s_sess.continuous_active:
                if is_scroll_stop_command(text):
                    self._stop_continuous_scroll("scroll_stop", source="typed", heard=text)
                    self._clear_request_text(reset_undo=True)
                    return
                live_cmd = parse_scroll_command(text, s_sess)
                if live_cmd is not None and live_cmd.live_adjust:
                    new_dir, new_spd = s_sess.adjust_continuous(
                        direction=live_cmd.direction,
                        speed_delta=live_cmd.speed_delta,
                    )
                    self.log("Route", f"Scroll adjusted -> {new_dir} ({new_spd:.2f}x)")
                    try:
                        self.status.config(
                            text=f"Scrolling {new_dir} ({new_spd:.1f}x) · say 'stop' to halt",
                            fg=HUD_MINT,
                        )
                    except tk.TclError:
                        pass
                    self._clear_request_text(reset_undo=True)
                    return
            self._handle_preempt_input(text, source="typed")
            self._clear_request_text(reset_undo=True)
            return
        if self.busy:
            return
        if self._cua_mode():
            self.prepare(typed_override=True)
        elif self.preview and time.monotonic() < self.preview:
            self.approve()
        else:
            if not self._drawer_open:
                self.toggle_drawer()
            self.prepare(typed_override=True)

    def _on_trace_span(self, event):
        name = event.get("span", "")
        if name != "capture" and (name != "scheduling" or event.get("duration", 0.0) > 0.05):
            ms = round(1000 * event.get("duration", 0.0))
            label = name.upper() if name == "asr" else name.title()
            self.log("Timing", f"{label}  {ms} ms  ·  {event.get('outcome', '')}", event.get("turn_id"))

    def _next_turn_num(self):
        lock = getattr(self, "_turn_lock", None)
        if lock is None:
            self._turn_counter = int(getattr(self, "_turn_counter", 0)) + 1
            return self._turn_counter
        with lock:
            self._turn_counter = int(getattr(self, "_turn_counter", 0)) + 1
            return self._turn_counter

    def _next_turn_id(self):
        return f"turn-{self._next_turn_num()}"

    def _cloud_active(self):
        if threading.current_thread() is threading.main_thread():
            var = getattr(self, "cloud", None)
            if var is not None:
                try:
                    enabled = bool(var.get())
                    self._cloud_enabled_cached = enabled
                    return enabled
                except RuntimeError:
                    pass
        return bool(getattr(self, "_cloud_enabled_cached", False))

    def _close_session_log(self):
        slog = getattr(self, "session_log", None)
        self.session_log = None
        if slog is not None:
            try:
                slog.close()
            except Exception:
                pass

    def _sync_dictation_mode(self):
        comp = getattr(self, "_composition", None)
        active = bool(comp is not None and comp.active)
        voice_lock = getattr(self, "_voice_lock", None)
        if voice_lock is None:
            engine = getattr(self, "_warm_voice", None)
        else:
            with voice_lock:
                engine = getattr(self, "_warm_voice", None)
        if engine is not None and callable(getattr(engine, "set_dictation_mode", None)):
            try:
                engine.set_dictation_mode(active)
            except Exception:
                pass

    def _confirm_risky_cb(self, action, risk_reason):
        """Non-blocking risky-action gate: approves once after explicit UI/voice confirmation."""
        if getattr(self, "_approved_risky_once", False):
            self._approved_risky_once = False
            self._last_risky_reason = ""
            self._last_risky_action = None
            return True
        self._last_risky_action = action
        self._last_risky_reason = str(risk_reason or "Risky action requires confirmation")
        return False

    def _stop_continuous_scroll(self, reason="scroll_stop", *, source="voice", heard="", turn=None):
        """Immediately halt continuous scrolling while keeping the microphone listening."""
        self._last_scroll_stop_at = time.monotonic()
        s_sess = getattr(self, "_scroll_session", None)
        if s_sess is not None:
            s_sess.stop_continuous()
        ctrl = getattr(self, "_preempt", None)
        if ctrl is None:
            ctrl = self._preempt = PreemptionController()
        ctrl.cancel_only(reason)
        self.pending.clear()
        self.stop.set()
        self._cancel_cua()
        detail = f": {heard[:60]}" if heard else ""
        self.log("Result", f"Stopped scrolling ({source}{detail})", turn)
        try:
            msg = "Stopped scrolling · Listening" if self.hands_free else "Stopped scrolling."
            self.status.config(text=msg, fg=HUD_MUTED)
        except tk.TclError:
            pass

    def _read_visible_content_texts(self, hwnd, app_exe=""):
        """Fast (~30 ms, $0) visible UIA content text reader for scroll-until and form drafting."""
        if not hwnd:
            return ()
        perc = getattr(self, "_cua_perception", None) or getattr(self, "_escalated_perception", None)
        if perc is not None and callable(getattr(perc, "visible_texts", None)):
            try:
                return perc.visible_texts(int(hwnd), app_exe=app_exe, budget_s=0.16)
            except Exception:
                pass
        try:
            from app.windows_direct import _get_tier0_scanner
            scanner = _get_tier0_scanner()
            rect = primary_monitor_rect(int(hwnd))
            exe_low = (app_exe or "").strip().casefold()
            is_browser = exe_low in (
                "brave.exe", "chrome.exe", "msedge.exe", "firefox.exe", "opera.exe", "vivaldi.exe"
            )
            return scanner.scan_visible_texts(
                int(hwnd),
                rect,
                exclude_top_px=(115 if is_browser else 32),
                budget_s=0.16,
            )
        except Exception:
            return ()

    def _toggle_resume(self):
        from tkinter import filedialog, messagebox
        if self.working:
            self.status.config(text="Wait for the current task to finish.")
            return
        if self._resume is not None:
            self._resume = None
            self.resume_btn.config(text="Attach résumé…")
            self.status.config(text="Résumé detached")
            return
        path = filedialog.askopenfilename(parent=self.root, title="Attach a résumé for this session",
                                          filetypes=[("Résumé", "*.pdf *.docx *.txt *.md")])
        if not path:
            return
        cloud = messagebox.askyesnocancel(
            "Résumé access",
            "Allow Mistral to receive selected résumé excerpts when you explicitly request "
            "a résumé task this session? Choose No for local models only. "
            "Cloud modes can also see anything visible on screen.", parent=self.root,
        )
        if cloud is None:
            return
        try:
            self._resume = Resume.load(path, cloud=cloud)
        except Exception:
            self.status.config(text="Could not read résumé. Try a text PDF, DOCX or UTF-8 text.")
            return
        self.resume_btn.config(text="Detach résumé · " + ("cloud allowed" if cloud else "local only"))
        self.status.config(text="Try “Fill this form using my résumé”")

    def _draft_context_snippet(self, hwnd, app_exe="", window_title=""):
        """Build compact app + visible form-question context for Mistral 5 Flash drafting."""
        base = f"{app_exe} {window_title}".strip()
        texts = self._read_visible_content_texts(hwnd, app_exe=app_exe)
        if not texts:
            return base
        # Keep concise visible headings/questions on screen (skip tiny 1-char glyphs).
        snippets = []
        total_len = 0
        for item in texts:
            s = (item or "").strip()
            if len(s) < 3:
                continue
            if total_len + len(s) > 420:
                break
            snippets.append(s)
            total_len += len(s) + 3
        if not snippets:
            return base
        joined = " | ".join(snippets)
        return f"{base}\nVisible screen text: {joined}" if base else f"Visible screen text: {joined}"

    def _visual_check_until_target(self, target_hwnd, until_text, stop):
        """Low-cost Mistral 5 Nano YES/NO fallback ONLY when UIA exposes no visible text."""
        if not until_text or stop.is_set() or not self._cloud_active():
            return False
        key = configured_key()
        if not key:
            return False
        try:
            import http.client
            import json as _json
            from app.api_cost import estimate_chat_tokens, record_chat_usage
            from app.desktop_perception import ScreenCapturer
            from backends.mistral_cua import API_HOST, DEFAULT_CHAT_PATH, NANO_MODEL

            perc = getattr(self, "_cua_perception", None) or getattr(self, "_escalated_perception", None)
            capturer = getattr(perc, "capturer", None) if perc is not None else None
            owned_cap = None
            if capturer is None:
                owned_cap = ScreenCapturer(target_size=(640, 368), jpeg_quality=72)
                capturer = owned_cap
            try:
                rect = primary_monitor_rect(int(target_hwnd or 0))
                frame = capturer.capture(rect=rect, hwnd=int(target_hwnd or 0), update_reference=False, quality_override=70, subsampling_override=2)
            finally:
                if owned_cap is not None:
                    owned_cap.close()
            if stop.is_set() or not frame.jpeg_b64:
                return False
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{frame.mime_type};base64,{frame.jpeg_b64}"}},
                        {
                            "type": "text",
                            "text": (
                                f'Is "{until_text}" currently visible in the main page content of this screenshot? '
                                "Ignore browser tabs at the top. Reply ONLY YES or NO."
                            ),
                        },
                    ],
                }
            ]
            body = {
                "model": NANO_MODEL,
                "messages": messages,
                "stream": False,
                "max_tokens": 12,
                "reasoning_effort": "low",
            }
            conn = http.client.HTTPSConnection(API_HOST, timeout=5.0)
            try:
                conn.request(
                    "POST",
                    DEFAULT_CHAT_PATH,
                    _json.dumps(body).encode("utf-8"),
                    {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw = resp.read(32_768)
                if resp.status != 200:
                    return False
                parsed = _json.loads(raw.decode("utf-8", "replace"))
                choices = parsed.get("choices") or []
                ans = ""
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    content = msg.get("content")
                    ans = content if isinstance(content, str) else ""
                fb_in, fb_out = estimate_chat_tokens(messages, output_chars=len(ans), image_size=(frame.width, frame.height))
                record_chat_usage(
                    NANO_MODEL,
                    usage=parsed.get("usage") if isinstance(parsed, dict) else None,
                    fallback_prompt_tokens=fb_in,
                    fallback_completion_tokens=fb_out,
                    source="scroll_until_vision",
                )
                return ans.strip().casefold().startswith("yes")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception:
            return False

    def _run_continuous_scroll_loop(self, scroll_cmd, scroll_target, target, stop, pointer):
        """Smooth continuous scroll loop that reacts live to speed/direction changes and stops cleanly."""
        s_sess = getattr(self, "_scroll_session", None)
        if s_sess is None:
            s_sess = self._scroll_session = ScrollSession()
        until_text = (getattr(scroll_cmd, "until_text", "") or "").strip()
        init_speed = 1.0
        if scroll_cmd.speed_delta > 0:
            init_speed = 1.4
        elif scroll_cmd.speed_delta < 0:
            init_speed = 0.65
        elif scroll_cmd.intensity >= 1.7:
            init_speed = 1.35
        elif scroll_cmd.intensity <= 0.6:
            init_speed = 0.65
        elif until_text:
            init_speed = 0.95
        s_sess.start_continuous(scroll_cmd.direction, speed_scale=init_speed)
        target_hwnd = int(target[0]) if (target and target[0]) else 0
        _, init_exe, init_title = self._extract_target_identity(target)
        perc = getattr(self, "_cua_perception", None)
        probe_fn = getattr(perc, "quick_probe", None) if perc is not None else None

        if until_text:
            self.events.put((
                "scroll_status",
                f"Scrolling {scroll_cmd.direction} until '{until_text[:44]}' · say 'stop' to halt",
            ))
        else:
            self.events.put((
                "scroll_status",
                f"Scrolling {scroll_cmd.direction} ({scroll_target.label}) · say 'stop' to halt",
            ))
        deadline = time.monotonic() + 45.0
        ticks = 0
        unchanged_ticks = 0
        stop_msg = f"Stopped scrolling ({scroll_target.label})."
        try:
            # Pre-check before first scroll when searching for a visible target.
            if until_text and target_hwnd and not stop.is_set():
                pre_texts = self._read_visible_content_texts(target_hwnd, app_exe=init_exe)
                if matches_scroll_target(pre_texts, until_text) is not None:
                    return 0, f"Found '{until_text}' on screen."

            while not stop.is_set() and time.monotonic() < deadline:
                snap = s_sess.snapshot()
                if not snap.get("continuous_active", False):
                    break
                cur_dir = snap.get("direction", scroll_cmd.direction)
                cur_speed = float(snap.get("speed_scale", 1.0))
                cur_exe = snap.get("app_exe", "") or init_exe
                if target_hwnd:
                    try:
                        fg = int(foreground() or 0)
                        if fg and fg != target_hwnd and safe_identity(fg)[0] != os.getpid():
                            stop_msg = "Stopped scrolling (window changed)."
                            break
                    except Exception:
                        pass

                before_thumb = None
                if callable(probe_fn) and target_hwnd:
                    try:
                        p0 = probe_fn(hwnd=target_hwnd, cache_settled=False)
                        before_thumb = getattr(p0, "thumb_gray", None)
                    except Exception:
                        before_thumb = None

                tick_cmd = type(scroll_cmd)(
                    direction=cur_dir,
                    continuous=True,
                    repeat_count=1,
                    intensity=1.0,
                    section=scroll_target.section,
                    chat_name=scroll_cmd.chat_name,
                    until_text=until_text,
                )
                try:
                    profile = execute_scroll_burst(
                        tick_cmd,
                        scroll_target,
                        target,
                        stop,
                        speed_scale=cur_speed,
                        continuous_step=True,
                        pointer_callback=pointer,
                    )
                except Exception as exc:
                    if stop.is_set():
                        break
                    stop_msg = f"Stopped scrolling ({exc})." if str(exc) else "Stopped scrolling."
                    break
                if profile is None:
                    stop_msg = "Stopped scrolling (window unavailable)."
                    break
                ticks += 1
                s_sess.record_scroll(
                    direction=cur_dir,
                    hwnd=target_hwnd,
                    app_exe=cur_exe,
                    window_title=snap.get("window_title", "") or init_title,
                    section=scroll_target.section,
                    chat_name=scroll_cmd.chat_name,
                    fx=scroll_target.fx,
                    fy=scroll_target.fy,
                )

                # Scroll-until-visible check: fast $0 local UIA scan first, low-cost vision fallback only if UIA empty.
                if until_text and target_hwnd and not stop.is_set():
                    if stop.wait(0.14):
                        break
                    vis_texts = self._read_visible_content_texts(target_hwnd, app_exe=cur_exe)
                    if vis_texts:
                        if matches_scroll_target(vis_texts, until_text) is not None:
                            stop_msg = f"Found '{until_text}' · stopped scrolling."
                            break
                    elif ticks % 3 == 0:
                        if self._visual_check_until_target(target_hwnd, until_text, stop):
                            stop_msg = f"Found '{until_text}' · stopped scrolling."
                            break

                # Lightweight end-of-page detection (auto-stops cleanly at bottom/top).
                if before_thumb is not None and callable(probe_fn) and not stop.is_set():
                    try:
                        import numpy as _np
                        p1 = probe_fn(hwnd=target_hwnd, cache_settled=False)
                        after_thumb = getattr(p1, "thumb_gray", None)
                        if after_thumb is not None and before_thumb.shape == after_thumb.shape:
                            pct = float(_np.mean(_np.abs(after_thumb - before_thumb) > 12) * 100.0)
                            if pct < 0.15:
                                unchanged_ticks += 1
                                if unchanged_ticks >= 4:
                                    stop_msg = (
                                        f"Reached end of {scroll_target.label} without seeing '{until_text}'."
                                        if until_text
                                        else f"Reached end of {scroll_target.label}."
                                    )
                                    break
                            else:
                                unchanged_ticks = 0
                    except Exception:
                        pass

                base_delay = 1.15 if getattr(profile, "mode", "wheel") == "key" else (0.20 if until_text else 0.26)
                wait_s = max(0.08, min(0.75, base_delay / max(0.4, cur_speed)))
                if stop.wait(wait_s):
                    break
            else:
                if not stop.is_set():
                    stop_msg = f"Stopped scrolling ({scroll_target.label} · time limit)."
        finally:
            s_sess.stop_continuous()
        return ticks, stop_msg

    def _handle_preempt_input(self, text, *, source="voice", target=None, end=0.0, speech=None, turn=None):
        """Route a user command arriving during active execution through PreemptionController."""
        ctrl = getattr(self, "_preempt", None)
        if ctrl is None:
            ctrl = self._preempt = PreemptionController()
        clean = (text or "").strip()
        if not clean:
            return False
        if is_stop_only_command(clean):
            ctrl.cancel_only("user_stop")
            self.pending.clear()
            self.stop.set()
            self._cancel_cua()
            self.log("Result", f"Stopped by user ({source}): {clean[:80]}", turn)
            try:
                self.status.config(text="Stopping…", fg=HUD_AMBER)
            except tk.TclError:
                pass
            return True
        cmd = PriorityCommand(
            text=clean,
            source=source,
            target=target,
            end=float(end or 0.0),
            speech=speech,
            turn=turn,
        )
        ctrl.preempt(cmd)
        self.pending.clear()
        self.stop.set()
        self._cancel_cua()
        self.log("Route", f"Preempting ({source}) -> {clean[:80]}", turn)
        try:
            self.status.config(text="Switching to your new command…", fg=HUD_AMBER)
        except tk.TclError:
            pass
        return True

    def _dispatch_preempted(self):
        """Pop and immediately run the pending preempting command regardless of hands_free."""
        ctrl = getattr(self, "_preempt", None)
        if ctrl is None:
            return False
        cmd = ctrl.pop_next()
        if cmd is None:
            return False
        if self.killed.is_set() or getattr(self, "closing", False):
            return False
        self.clear()
        self.pointer.hide()
        self.last_window = None
        if cmd.source == "voice":
            self.target = cmd.target
            if cmd.end:
                self.speech_deadline = cmd.end + 15
        self._set_request_text(cmd.text)
        try:
            self.last.config(text=("Heard · " if cmd.source == "voice" else "Typed · ") + cmd.text[:110])
        except tk.TclError:
            pass
        self.controls(False)
        self.prepare(turn=cmd.turn, typed_override=(cmd.source == "typed"))
        return True

    def _emit_epoch(self, epoch, kind, data):
        self.events.put(("epoch_event", (epoch, kind, data)))

    @staticmethod
    def _extract_target_identity(target):
        hwnd = 0
        app_exe = ""
        window_title = ""
        if target and len(target) >= 1 and target[0]:
            try:
                hwnd = int(target[0])
            except (TypeError, ValueError):
                hwnd = 0
        if target and len(target) >= 2 and target[1]:
            window_title = str(target[1][1] or "")
            try:
                from app.windows_observer import executable
                app_exe = str(executable(target[1]) or "")
            except Exception:
                try:
                    import psutil
                    pid = safe_identity(hwnd)[0]
                    name = psutil.Process(pid).name().lower()
                    app_exe = "whatsapp.exe" if name == "whatsapp.root.exe" else name
                except Exception:
                    app_exe = ""
        return hwnd, app_exe, window_title

    @staticmethod
    def _is_chat_target(app_exe, window_title):
        blob = f"{app_exe or ''} {window_title or ''}".casefold()
        return any(k in blob for k in ("whatsapp", "slack", "discord", "teams", "telegram", "signal", "messenger", "messages"))

    @classmethod
    def _is_dedicated_editor_target(cls, app_exe, window_title):
        """Dedicated local text editors where initial typing is safe without focusing a compose box."""
        if cls._is_chat_target(app_exe, window_title):
            return False
        blob = f"{app_exe or ''} {window_title or ''}".casefold()
        return any(k in blob for k in ("notepad", "wordpad", "winword", "obsidian", "typora"))

    @classmethod
    def _is_editor_target(cls, app_exe, window_title):
        if cls._is_chat_target(app_exe, window_title):
            return True
        blob = f"{app_exe or ''} {window_title or ''}".casefold()
        return any(
            k in blob
            for k in (
                "notepad", "wordpad", "winword", "code.exe", "cursor.exe", "sublime",
                "typora", "obsidian", "notion", "outlook", "thunderbird", "gmail",
            )
        )

    def _deliver_text_direct(self, text, target, stop, *, replace_all=False, chat_safe=False):
        """Type text directly into an already-focused external editor/chat window without CUA."""
        hwnd, app_exe, window_title = self._extract_target_identity(target)
        if not hwnd or not self._is_editor_target(app_exe, window_title):
            return False
        try:
            pid = safe_identity(hwnd)[0]
            if pid == os.getpid():
                return False
        except Exception:
            return False
        try:
            fg = int(foreground() or 0)
            if fg and safe_identity(fg)[0] == os.getpid():
                focus_window(hwnd, stop)
        except Exception:
            pass
        if stop.is_set():
            return False
        try:
            from app.desktop_actuator import Win32InputDriver
            driver = Win32InputDriver()
            if replace_all:
                driver.press_keys((0x11, 0x41), hwnd=hwnd, stop=stop, tolerance=5)  # Ctrl+A
                if stop.is_set():
                    return False
            try:
                driver.type_text(text, hwnd=hwnd, stop=stop, tolerance=5, chat_safe_newlines=chat_safe)
            except TypeError:
                driver.type_text(text, hwnd=hwnd, stop=stop, tolerance=5)
            return True
        except Exception:
            return False

    def log(self, kind, message, turn=None):
        ident = getattr(turn, "id", turn)
        entry = (time.strftime("%H:%M:%S"), kind, message, ident)
        slog = getattr(self, "session_log", None)
        if slog is not None:
            slog.queue.put(entry)
        elif self.activity is not None:
            self.activity.history.queue.put(entry)
        if self.activity:
            self.events.put(("debug", entry))

    def _init_memory(self):
        try:
            from app.memory_store import MemoryStore
            from app.memory_retriever import MemoryRetriever
            from app.memory_consolidator import MemoryConsolidator
            store = MemoryStore()
            self._memory_store = store
            self._memory_retriever = MemoryRetriever(store)
            self._memory_consolidator = MemoryConsolidator(store)
        except Exception:
            self._memory_store = None
            self._memory_retriever = None
            self._memory_consolidator = None

    def _close_memory(self):
        consolidator = getattr(self, "_memory_consolidator", None)
        store = getattr(self, "_memory_store", None)
        self._memory_consolidator = None
        self._memory_retriever = None
        self._memory_store = None
        if consolidator is not None:
            try:
                consolidator.close(timeout=2.0)
            except Exception:
                pass
        if store is not None:
            try:
                store.close()
            except Exception:
                pass

    def _memory_active(self):
        if threading.current_thread() is threading.main_thread():
            var = getattr(self, "memory_enabled", None)
            if var is not None:
                try:
                    enabled = bool(var.get())
                    self._memory_enabled_cached = enabled
                except RuntimeError:
                    enabled = bool(getattr(self, "_memory_enabled_cached", True))
                if not enabled:
                    return False
        elif not getattr(self, "_memory_enabled_cached", True):
            return False
        return getattr(self, "_memory_consolidator", None) is not None

    def clear_memory(self):
        store = getattr(self, "_memory_store", None)
        consolidator = getattr(self, "_memory_consolidator", None)
        if store is None:
            return 0
        try:
            if consolidator is not None:
                consolidator.flush(timeout=1.5)
            deleted = store.forget_all(hard_delete=True, turn_id="ui-clear")
            self.log("Result", f"Memory cleared ({deleted} items)")
            status = getattr(self, "status", None)
            if status is not None:
                status.config(text=f"Memory cleared ({deleted} items).")
            return deleted
        except Exception as exc:
            self.log("Error", f"Memory clear failed · {exc}")
            return 0

    def _handle_memory_command(self, text, turn=None):
        if not self._memory_active():
            return None
        consolidator = getattr(self, "_memory_consolidator", None)
        if consolidator is None:
            return None
        try:
            turn_id = getattr(turn, "id", "") or ""
            cmd = consolidator.handle_explicit_command(text, turn_id=turn_id)
        except Exception as exc:
            self.log("Error", f"Memory command failed · {exc}", turn)
            return None
        if cmd is None:
            return None
        if cmd.action == "forget_all":
            return "Forgot all saved memory."
        if cmd.action == "forget":
            return f"Forgot memory matching '{cmd.query}'."
        return f"Remembered: {cmd.summary or cmd.slot_key}."

    def _record_correction_memory(self, correction, turn=None):
        if not self._memory_active() or correction is None:
            return
        consolidator = getattr(self, "_memory_consolidator", None)
        if consolidator is None:
            return
        try:
            turn_id = getattr(turn, "id", "") or ""
            consolidator.record_correction(
                old_value=getattr(correction, "old", "") or getattr(correction, "old_value", "") or "",
                new_value=getattr(correction, "new", "") or getattr(correction, "new_value", "") or "",
                slot_key=getattr(correction, "slot_key", "") or "",
                scope=getattr(correction, "scope", "global") or "global",
                label=getattr(correction, "label", "") or "",
                turn_id=turn_id,
            )
        except Exception:
            pass

    def _active_local_mode(self):
        mode_var = getattr(self, "mode_name", None)
        mode = mode_var.get() if mode_var is not None else MODE_LEGACY
        if mode in LOCAL_MODES:
            return mode
        policy_var = getattr(self, "policy_name", None)
        return policy_var.get() if policy_var is not None else "Rules only"

    def _plan_stt(self, mode=None, policy=None):
        if mode in LOCAL_MODES:
            local_mode = mode
        elif policy is not None:
            local_mode = policy
        else:
            local_mode = self._active_local_mode()
        cur_mode = getattr(self, "_cua_backend_mode", None)
        vlm_loaded = bool(
            (
                getattr(self, "_cua_backend", None) is not None
                and cur_mode in LOCAL_MODES
                and (mode is None or cur_mode == mode)
            )
            or getattr(self, "suggestions", None) is not None
        )
        return plan_stt_device(local_mode, vlm_loaded=vlm_loaded)

    def _load_voice_safe(self, name, stop, device):
        try:
            return load_voice(name, stop, device=device)
        except TypeError:
            return load_voice(name, stop)

    def _push_voice_context(self, engine, app_exe, window_title, ui_labels=(), *, force=False):
        if engine is None or not hasattr(engine, "update_context"):
            return False
        key = (app_exe or "", window_title or "")
        labels = tuple(str(x).strip() for x in (ui_labels or ()) if str(x).strip())[:16]
        now = time.monotonic()
        last_ts, last_key, last_labels = getattr(self, "_last_ctx_push", (0.0, ("", ""), ()))
        if not force and key == last_key and labels == last_labels and (now - last_ts) < 1.5:
            return False
        terms = []
        if window_title:
            terms.append(window_title[:32])
        if app_exe and app_exe.lower() not in ("desktop", "unknown"):
            terms.append(app_exe.removesuffix(".exe"))
        terms.extend(labels)
        try:
            if getattr(engine, "async_context", False) is True and callable(getattr(engine, "update_context_async", None)):
                engine.update_context_async(terms[:16])
            else:
                engine.update_context(terms[:16])
            self._last_ctx_push = (now, key, labels)
            return True
        except Exception:
            return False

    def preflight_summary(self, mode=None, policy=None):
        if mode is None:
            mode_var = getattr(self, "mode_name", None)
            mode = mode_var.get() if mode_var is not None else MODE_LEGACY
        vram = query_vram_mib()
        vram_str = f"{vram[2]}/{vram[0]} MiB free" if vram else "n/a"
        stt_dev, stt_reason = self._plan_stt(mode, policy)
        mem_str = "off"
        store = getattr(self, "_memory_store", None)
        if store is not None and self._memory_active():
            try:
                stats = store.stats()
                mem_str = f"{stats.get('active', 0)} active"
            except Exception:
                mem_str = "ready"
        return f"Preflight · mode={mode} · VRAM={vram_str} · STT={stt_dev} ({stt_reason}) · memory={mem_str}"

    def _cua_mode(self):
        mode_var = getattr(self, "mode_name", None)
        return mode_var is not None and mode_var.get() in (MODE_MISTRAL, *LOCAL_MODES)

    def _sync_local_label(self):
        mode = self.mode_name.get()
        current = self.policy_name.get() if mode == MODE_LEGACY else mode
        self.local_label.set(next((label for label, value in LOCAL_CHOICES.items()
                                   if value == current), "Choose a local model"))

    def _on_local_selected(self, _event=None):
        value = LOCAL_CHOICES[self.local_label.get()]
        if value in LOCAL_MODES:
            self.mode_name.set(value)
        else:
            self.policy_name.set(value)
            self.mode_name.set(MODE_LEGACY)
            self.voice_name.set(DESKTOP)
        self._on_mode_selected(_event)

    def _on_voice_selected(self, _event=None):
        if _event is not None and self.hands_free and not self.working and not self.closing and not self.killed.is_set():
            self.audio_stop.set()
            self.start_audio()

    def _on_mode_selected(self, _event=None):
        self._sync_local_label()
        mode_var = getattr(self, "mode_name", None)
        mode = mode_var.get() if mode_var is not None else MODE_LEGACY
        if mode == MODE_MISTRAL:
            self.voice_name.set(REALTIME)
        elif mode in LOCAL_MODES:
            self.voice_name.set(DESKTOP)
        # A warm may publish its backend and clear its mode between reads.
        if (self._cua_warm_mode not in (None, mode)
                or self._cua_backend_mode not in (None, mode)):
            self.release_cua_workers()
        # Free GPU STT VRAM before warming a tight local VLM when the new mode requires CPU STT.
        if getattr(self, "_warm_voice_device", None) == "cuda":
            planned_dev, _ = self._plan_stt(mode)
            if planned_dev == "cpu":
                self._release_warm_voice()
        self.reset_preview()
        if _event is not None and self.hands_free and not self.working and not self.closing and not self.killed.is_set():
            self.audio_stop.set()
            self.start_audio()

    def _cancel_cua(self):
        seen = set()
        for runner in (getattr(self, "_active_cua_runner", None), getattr(self, "_cua_runner", None)):
            if runner is not None and id(runner) not in seen:
                seen.add(id(runner))
                try:
                    runner.cancel()
                except Exception:
                    pass
        for backend in (getattr(self, "_cua_backend", None), getattr(self, "_escalated_backend", None)):
            if backend is not None and id(backend) not in seen:
                seen.add(id(backend))
                try:
                    backend.cancel_inflight()
                except Exception:
                    pass
        for tts in (getattr(self, "_tts", None), getattr(self, "_escalated_tts", None)):
            if tts is not None and id(tts) not in seen:
                seen.add(id(tts))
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
                    self._warm_voice_device = None
                closed = getattr(self, "_closed_voice_ids", None)
                if closed is None or engine not in closed:
                    if closed is not None:
                        try:
                            closed.add(engine)
                        except TypeError:
                            pass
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
            self._warm_voice_device = None
        else:
            with voice_lock:
                engine = getattr(self, "_warm_voice", None)
                self._warm_voice = None
                self._warm_voice_name = None
                self._warm_voice_device = None
        self._close_voice_once(engine)

    def release_cua_workers(self):
        warm_stop = getattr(self, "_cua_warm_stop", None)
        if warm_stop is not None:
            warm_stop.set()
        self._cancel_cua()
        cua_lock = getattr(self, "_cua_lock", None)
        if cua_lock is None:
            backend, self._cua_backend, self._cua_backend_mode = getattr(self, "_cua_backend", None), None, None
            perception, self._cua_perception = getattr(self, "_cua_perception", None), None
            esc_backend, self._escalated_backend = getattr(self, "_escalated_backend", None), None
            esc_perc, self._escalated_perception = getattr(self, "_escalated_perception", None), None
            esc_tts, self._escalated_tts = getattr(self, "_escalated_tts", None), None
            self._cua_runner = None
            self._active_cua_runner = None
            self._tts = None
        else:
            with cua_lock:
                self._cua_generation += 1
                self._cua_warm_stop.set()
                backend, self._cua_backend, self._cua_backend_mode = getattr(self, "_cua_backend", None), None, None
                perception, self._cua_perception = getattr(self, "_cua_perception", None), None
                esc_backend, self._escalated_backend = getattr(self, "_escalated_backend", None), None
                esc_perc, self._escalated_perception = getattr(self, "_escalated_perception", None), None
                esc_tts, self._escalated_tts = getattr(self, "_escalated_tts", None), None
                self._cua_runner = None
                self._active_cua_runner = None
                self._tts = None
        self._close_cua_resources(backend, perception)
        self._close_cua_resources(esc_backend, esc_perc)
        if esc_tts is not None:
            try:
                esc_tts.stop()
            except Exception:
                pass

    def _ensure_escalated_runner(self, stop, pointer, *, target_model=None, reasoning_effort="low"):
        """Lazily construct a 0-VRAM cloud Mistral runner while keeping local models warm."""
        from app.cua_loop import CuaRunner
        from app.desktop_actuator import DesktopActuator
        from app.desktop_perception import DesktopPerception
        from backends.mistral_cua import MistralRealtimePolicy, MistralRealtimeTTS

        if stop.is_set() or self.killed.is_set() or getattr(self, "closing", False):
            raise RuntimeError("Cancelled")

        with self._cua_lock:
            backend = getattr(self, "_escalated_backend", None)
            perception = getattr(self, "_escalated_perception", None)
            tts = getattr(self, "_escalated_tts", None)

        if backend is None or perception is None:
            key = configured_key()
            if not key:
                raise RuntimeError("Cloud escalation requires MISTRAL_API_KEY.")
            if backend is None:
                pol_kwargs = {"api_key": key}
                try:
                    pol_sig = inspect.signature(MistralRealtimePolicy)
                    pol_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in pol_sig.parameters.values())
                    if pol_has_kw or "early_stream" in pol_sig.parameters:
                        pol_kwargs["early_stream"] = True
                    if target_model and (pol_has_kw or "model" in pol_sig.parameters):
                        pol_kwargs["model"] = target_model
                    if reasoning_effort and (pol_has_kw or "reasoning_effort" in pol_sig.parameters):
                        pol_kwargs["reasoning_effort"] = reasoning_effort
                except (TypeError, ValueError):
                    pass
                backend = MistralRealtimePolicy(**pol_kwargs)
                if hasattr(backend, "warm"):
                    backend.warm(stop)
            if perception is None:
                perception = DesktopPerception(profile=MISTRAL_VISION_PROFILE)
            if tts is None and key:
                try:
                    tts = MistralRealtimeTTS(api_key=key, mic_gate=self.mic_gate)
                except Exception:
                    tts = None
            with self._cua_lock:
                if self._escalated_backend is None:
                    self._escalated_backend = backend
                else:
                    if backend is not self._escalated_backend:
                        self._close_cua_resources(backend, None)
                    backend = self._escalated_backend
                if self._escalated_perception is None:
                    self._escalated_perception = perception
                else:
                    if perception is not self._escalated_perception:
                        self._close_cua_resources(None, perception)
                    perception = self._escalated_perception
                if self._escalated_tts is None and tts is not None:
                    self._escalated_tts = tts
                else:
                    tts = self._escalated_tts

        if reasoning_effort and hasattr(backend, "reasoning_effort"):
            try:
                backend.reasoning_effort = reasoning_effort
            except Exception:
                pass

        cursor_excluded = bool(getattr(getattr(self, "pointer", None), "capture_excluded", False))
        act_kwargs = dict(
            pointer_callback=pointer,
            quick_frame_fn=perception.quick_frame,
            confirm_risky=self._confirm_risky_cb,
        )
        light_state_fn = getattr(perception, "light_state", None)
        if callable(light_state_fn):
            act_kwargs["light_state_fn"] = light_state_fn
        try:
            act_sig = inspect.signature(DesktopActuator)
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in act_sig.parameters.values())
            if has_kw or "cursor_capture_excluded" in act_sig.parameters:
                act_kwargs["cursor_capture_excluded"] = cursor_excluded
            if cursor_excluded and (has_kw or "cursor_hide_settle_s" in act_sig.parameters):
                act_kwargs["cursor_hide_settle_s"] = 0.0
            quick_probe_fn = getattr(perception, "quick_probe", None)
            if callable(quick_probe_fn) and (has_kw or "quick_probe_fn" in act_sig.parameters):
                act_kwargs["quick_probe_fn"] = quick_probe_fn
            uia_invoke_fn = getattr(perception, "try_invoke_node", None)
            if callable(uia_invoke_fn) and (has_kw or "uia_invoke_fn" in act_sig.parameters):
                act_kwargs["uia_invoke_fn"] = uia_invoke_fn
        except (TypeError, ValueError):
            pass
        actuator = DesktopActuator(**act_kwargs)

        def on_step(step_num, obs, receipt):
            self.events.put(("cua_step", (step_num, obs, receipt)))
            s_sess = getattr(self, "_scroll_session", None)
            if s_sess is not None and obs is not None:
                if receipt.action.op == "scroll" and receipt.status not in ("blocked", "failed", "stopped"):
                    s_sess.record_cua_scroll(
                        dy=int(receipt.action.dy or -3),
                        norm_x=receipt.action.x,
                        norm_y=receipt.action.y,
                        hwnd=obs.hwnd,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                    )
                elif receipt.action.op in ("click", "double", "open", "url") and receipt.status == "changed":
                    s_sess.on_non_scroll_action(
                        hwnd=obs.hwnd,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                    )
            warm_v = getattr(self, "_warm_voice", None)
            if warm_v is not None and obs is not None and not getattr(obs, "resume_context", ""):
                ui_labels = [n.name for n in getattr(obs, "nodes", ()) if getattr(n, "name", "")]
                self._push_voice_context(warm_v, obs.app_exe, obs.window_title, ui_labels)

        use_mem = self._memory_active()
        runner_kwargs = dict(
            on_step=on_step,
            memory_retriever=(self._memory_retriever if use_mem else None),
            memory_consolidator=(self._memory_consolidator if use_mem else None),
            allow_personal_memory=False,
        )
        try:
            sig = inspect.signature(CuaRunner)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if "clarify_on_stuck" in sig.parameters or has_var_kw:
                runner_kwargs["clarify_on_stuck"] = True
            if "enable_done_gate" in sig.parameters or has_var_kw:
                runner_kwargs["enable_done_gate"] = True
            if "adaptive_quality" in sig.parameters or has_var_kw:
                runner_kwargs["adaptive_quality"] = True
            if pointer is not None and ("on_status" in sig.parameters or has_var_kw):
                runner_kwargs["on_status"] = lambda msg: self.events.put(("cursor_status", msg))
        except (TypeError, ValueError):
            pass
        runner = CuaRunner(perception, actuator, backend, **runner_kwargs)
        self._active_cua_runner = runner
        return runner

    @staticmethod
    def _close_cua_resources(backend, perception):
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

    def _load_cua_backend(self, mode, stop):
        from app.desktop_perception import DesktopPerception

        if mode == MODE_MISTRAL:
            from backends.mistral_cua import MistralRealtimePolicy, MistralRealtimeTTS
            key = configured_key()
            try:
                pol_sig = inspect.signature(MistralRealtimePolicy)
                pol_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in pol_sig.parameters.values())
                pol_kwargs = {"api_key": key}
                if pol_has_kw or "early_stream" in pol_sig.parameters:
                    pol_kwargs["early_stream"] = True
                backend = MistralRealtimePolicy(**pol_kwargs)
            except (TypeError, ValueError):
                backend = MistralRealtimePolicy(api_key=key)
            tts = MistralRealtimeTTS(api_key=key, mic_gate=self.mic_gate) if key else None
            profile = MISTRAL_VISION_PROFILE
        elif mode == MODE_DESKFORGE:
            from backends.deskforge import DeskForgePolicy
            backend = DeskForgePolicy()
            tts = None
            profile = DESKFORGE_VISION_PROFILE
        else:
            from backends.local_9b_cua import Local9BPolicy
            backend = Local9BPolicy()
            tts = None
            profile = LOCAL_9B_VISION_PROFILE
        try:
            backend.warm(stop)
            if stop.is_set() or self.killed.is_set() or self.closing:
                raise RuntimeError("Cancelled")
            if mode == MODE_DESKFORGE and getattr(backend, "no_mmproj_offload", False):
                profile = DESKFORGE_CPU_VIT_PROFILE
            return backend, tts, DesktopPerception(profile=profile)
        except Exception:
            self._close_cua_resources(backend, None)
            if tts is not None:
                tts.stop()
            raise

    def _ensure_cua_runner(self, mode, stop, pointer):
        generation = self._cua_generation

        def cancelled():
            return (stop.is_set() or self.killed.is_set() or self.closing
                    or generation != self._cua_generation)

        with self._cua_init_lock:
            with self._cua_lock:
                if cancelled():
                    raise RuntimeError("Cancelled")
                if self._cua_backend is not None and self._cua_backend_mode == mode:
                    return self._make_cua_runner(mode, pointer)
                stale_backend, self._cua_backend = self._cua_backend, None
                stale_perception, self._cua_perception = self._cua_perception, None
                self._cua_backend_mode = self._cua_runner = self._tts = None

            self._close_cua_resources(stale_backend, stale_perception)
            backend, tts, perception = self._load_cua_backend(mode, stop)
            with self._cua_lock:
                if not cancelled():
                    self._cua_backend = backend
                    self._cua_backend_mode = mode
                    self._tts = tts
                    self._cua_perception = perception
                    return self._make_cua_runner(mode, pointer)

            self._close_cua_resources(backend, perception)
            if tts is not None:
                tts.stop()
            raise RuntimeError("Cancelled")

    def _make_cua_runner(self, mode, pointer):
        from app.cua_loop import CuaRunner
        from app.desktop_actuator import DesktopActuator

        cursor_excluded = bool(getattr(getattr(self, "pointer", None), "capture_excluded", False))
        act_kwargs = dict(
            pointer_callback=pointer,
            quick_frame_fn=self._cua_perception.quick_frame,
            confirm_risky=self._confirm_risky_cb,
        )
        light_state_fn = getattr(self._cua_perception, "light_state", None)
        if callable(light_state_fn):
            act_kwargs["light_state_fn"] = light_state_fn
        try:
            act_sig = inspect.signature(DesktopActuator)
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in act_sig.parameters.values())
            if has_kw or "cursor_capture_excluded" in act_sig.parameters:
                act_kwargs["cursor_capture_excluded"] = cursor_excluded
            if cursor_excluded and (has_kw or "cursor_hide_settle_s" in act_sig.parameters):
                act_kwargs["cursor_hide_settle_s"] = 0.0
            quick_probe_fn = getattr(self._cua_perception, "quick_probe", None)
            if callable(quick_probe_fn) and (has_kw or "quick_probe_fn" in act_sig.parameters):
                act_kwargs["quick_probe_fn"] = quick_probe_fn
            uia_invoke_fn = getattr(self._cua_perception, "try_invoke_node", None)
            if callable(uia_invoke_fn) and (has_kw or "uia_invoke_fn" in act_sig.parameters):
                act_kwargs["uia_invoke_fn"] = uia_invoke_fn
        except (TypeError, ValueError):
            pass
        actuator = DesktopActuator(**act_kwargs)
        def on_step(step_num, obs, receipt):
            self.events.put(("cua_step", (step_num, obs, receipt)))
            s_sess = getattr(self, "_scroll_session", None)
            if s_sess is not None and obs is not None:
                if receipt.action.op == "scroll" and receipt.status not in ("blocked", "failed", "stopped"):
                    s_sess.record_cua_scroll(
                        dy=int(receipt.action.dy or -3),
                        norm_x=receipt.action.x,
                        norm_y=receipt.action.y,
                        hwnd=obs.hwnd,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                    )
                elif receipt.action.op in ("click", "double", "open", "url") and receipt.status == "changed":
                    s_sess.on_non_scroll_action(
                        hwnd=obs.hwnd,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                    )
            warm_v = getattr(self, "_warm_voice", None)
            if warm_v is not None and obs is not None and not getattr(obs, "resume_context", ""):
                ui_labels = [n.name for n in getattr(obs, "nodes", ()) if getattr(n, "name", "")]
                self._push_voice_context(warm_v, obs.app_exe, obs.window_title, ui_labels)
        use_mem = self._memory_active()
        retriever = self._memory_retriever if use_mem else None
        consolidator = self._memory_consolidator if use_mem else None
        runner_kwargs = dict(
            on_step=on_step,
            memory_retriever=retriever,
            memory_consolidator=consolidator,
            allow_personal_memory=(mode != MODE_MISTRAL),
        )
        try:
            sig = inspect.signature(CuaRunner)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if "clarify_on_stuck" in sig.parameters or has_var_kw:
                runner_kwargs["clarify_on_stuck"] = True
            if mode in (MODE_MISTRAL, MODE_DESKFORGE) and ("enable_done_gate" in sig.parameters or has_var_kw):
                runner_kwargs["enable_done_gate"] = True
            if mode in (MODE_MISTRAL, MODE_DESKFORGE) and ("adaptive_quality" in sig.parameters or has_var_kw):
                runner_kwargs["adaptive_quality"] = True
            if pointer is not None and ("on_status" in sig.parameters or has_var_kw):
                runner_kwargs["on_status"] = lambda msg: self.events.put(("cursor_status", msg))
        except (TypeError, ValueError):
            pass
        self._cua_runner = CuaRunner(
            self._cua_perception,
            actuator,
            self._cua_backend,
            **runner_kwargs,
        )
        self._active_cua_runner = self._cua_runner
        return self._cua_runner

    def kill(self, reason):
        self.killed.set()
        self._pending_clarification = None
        ctrl = getattr(self, "_preempt", None)
        if ctrl is not None:
            ctrl.cancel_only(f"kill:{reason}")
        warm_stop = getattr(self, "_cua_warm_stop", None)
        if warm_stop is not None:
            warm_stop.set()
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
            self._refresh_placeholder()
            if self.preview is not None or self.goals:
                self.clear(keep_clarification=True)
                self.status.config(text="Press Enter to run or Preview in Options.")

    def release_model(self):
        if self.verifier:
            verifier,self.verifier = self.verifier,None
            verifier.close()

    def reset_preview(self):
        if not self.vision.get():
            self.release_model()
        self.clear()
        self.status.config(text="Options changed. Preview again to continue.")

    def clear(self, *, keep_clarification=False):
        if not keep_clarification:
            self._clear_clarification()
        self.preview = None
        self.run.config(state="disabled")
        self.goals = ()
        self.complete = 0
        self.render()

    def render(self):
        if not getattr(self, "_drawer_open", False) and not self.goals:
            return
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

    def _sync_mic_indicator(self):
        voice_btn = getattr(self, "voice", None)
        if voice_btn is not None:
            try:
                if self.hands_free:
                    voice_btn.config(text="● Mic On", bg="#14352c", fg=HUD_MINT, state="normal")
                else:
                    voice_btn.config(text="○ Mic Off", bg=HUD_SURFACE, fg=HUD_MUTED,
                                     state="disabled" if self.busy else "normal")
            except tk.TclError:
                pass
        dot = getattr(self, "_dot", None)
        if dot is not None:
            try:
                color = HUD_AMBER if self.working else (HUD_MINT if self.hands_free else HUD_MUTED)
                dot.config(fg=color)
            except tk.TclError:
                pass

    def controls(self,busy,*,keep_input=False):
        self.busy = busy
        for box in self.selectors:
            box.config(state="disabled" if busy else "readonly")
        for control in [self.review,*self.options]:
            control.config(state="disabled" if busy else "normal")
        lock_input = busy and (not keep_input or self.killed.is_set() or getattr(self, "closing", False))
        self.request.config(state="disabled" if lock_input else "normal")
        send_btn = getattr(self, "_send_btn", None)
        if send_btn is not None:
            send_btn.config(state="disabled" if lock_input else "normal")
        if not busy and not installed(WORKFLOW):
            self.vision_option.config(state="disabled")
        self.run.config(state="normal" if self.preview and not busy else "disabled")
        self._sync_mic_indicator()
        self._refresh_placeholder()

    def speak(self):
        if self.hands_free:
            self.abort()
        elif not self.busy and not self.killed.is_set() and not self.closing:
            self.hands_free = True
            self.start_audio()

    def _start_cua_warm(self, mode, policy, audio_stop, generation):
        with self._cua_lock:
            if (audio_stop.is_set() or self.closing or self.killed.is_set()
                    or generation != self._cua_generation
                    or self._cua_backend_mode == mode
                    or (self._cua_warm_mode == mode and not self._cua_warm_stop.is_set())):
                return
            previous = self._cua_warm_thread
            self._cua_warm_stop.set()
            self._cua_warm_mode = mode
            self._cua_warm_stop = warm_stop = threading.Event()

            def warm_cua():
                try:
                    if previous is not None and previous.is_alive():
                        previous.join()
                    self._ensure_cua_runner(mode, warm_stop, None)
                    with self._cua_lock:
                        if warm_stop.is_set() or self.killed.is_set() or self.closing:
                            return
                        backend = self._cua_backend
                    detail = ""
                    if mode in LOCAL_MODES and backend is not None:
                        vision = "vision enabled" if backend.multimodal else "text only (missing mmproj)"
                        detail = f" · {backend.model_path.name} · {vision}"
                    self.log("Route", f"{mode} ready{detail}")
                    self.log("Route", self.preflight_summary(mode, policy))
                except Exception as exc:
                    if not (warm_stop.is_set() or self.killed.is_set() or getattr(self, "closing", False)):
                        self.log("Error", f"{mode} warm failed · {exc}")
                finally:
                    with self._cua_lock:
                        if self._cua_warm_stop is warm_stop:
                            self._cua_warm_mode = None
            self._cua_warm_thread = threading.Thread(target=warm_cua, name="cua-warm", daemon=True)
            self._cua_warm_thread.start()

    def start_audio(self):
        if self.killed.is_set() or self.closing or not self.hands_free:
            return
        keep_clar = self._active_clarification() is not None
        self.clear(keep_clarification=keep_clar)
        self.controls(False)
        self.stop = threading.Event()
        self.audio_stop = stop = threading.Event()
        name = self.voice_name.get()
        mode = self.mode_name.get()
        is_cua = mode in (MODE_MISTRAL, *LOCAL_MODES)
        policy = "Rules only" if (self.vision.get() or is_cua) else self.policy_name.get()
        generation = self._cua_generation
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
        if not keep_clar:
            self.status.config(text="Starting "+name+"…", fg=HUD_MUTED)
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
                stt_device, stt_reason = self._plan_stt(mode, policy)
                with self._voice_lock:
                    warm_dev = getattr(self, "_warm_voice_device", None)
                    device_ok = (warm_dev in (None, stt_device)) or (warm_dev == "cpu")
                    can_reuse = (is_cua and self._warm_voice is not None
                                 and self._warm_voice_name == name
                                 and device_ok
                                 and self._warm_voice not in self._closed_voice_ids)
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
                    self.log("Route", f"VRAM · STT request -> {stt_device} ({stt_reason})")
                    engine = self._load_voice_safe(name, stop, stt_device)
                    actual_dev = getattr(engine, "device", stt_device)
                    if is_cua:
                        with self._voice_lock:
                            self._warm_voice = engine
                            self._warm_voice_name = name
                            self._warm_voice_device = actual_dev if actual_dev in ("cpu", "cuda") else stt_device
                    self.log("Route", f"VRAM · STT active -> {actual_dev}")
                    self.log("Timing",f"{actual_dev} · load {(time.monotonic()-started)*1000:.0f} ms")
                comp = getattr(self, "_composition", None)
                if comp is not None and callable(getattr(engine, "set_dictation_mode", None)):
                    try:
                        engine.set_dictation_mode(bool(comp.active))
                    except Exception:
                        pass
                if stop.is_set():
                    return
                if is_cua:
                    self._start_cua_warm(mode, policy, stop, generation)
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
                if stop.is_set() or self.killed.is_set() or getattr(self, "closing", False):
                    self.log("Result", "Paused")
                    return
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
                                     and engine not in self._closed_voice_ids)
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
            if not self.working and self._active_clarification() is None:
                self.status.config(text=self.session.status() or data)
            return
        if kind=="emergency_pause":
            raw_ep = str(data or "")
            s_sess = getattr(self, "_scroll_session", None)
            if s_sess is not None and s_sess.continuous_active and not is_mic_pause_command(raw_ep):
                self._stop_continuous_scroll("scroll_stop", source="voice", heard=raw_ep)
                return
            if self._cua_mode() is True:
                if is_mic_pause_command(raw_ep):
                    self.abort()
                    return
                if self.working:
                    self._handle_preempt_input(raw_ep or "stop", source="voice")
                    return
                # Idle in CUA mode: bare "stop" (including trailing final/barge-in right after
                # partial already stopped scrolling) MUST NOT shut off the microphone!
                if (time.monotonic() - getattr(self, "_last_scroll_stop_at", 0.0)) < 4.0:
                    return
                if is_stop_only_command(raw_ep) or is_scroll_stop_command(raw_ep):
                    self._clear_clarification()
                    self.pending.clear()
                    try:
                        self.status.config(text="Stopped · Listening", fg=HUD_MUTED)
                    except tk.TclError:
                        pass
                return
            self.abort()
            return
        if kind=="barge_in":
            self.pending.clear()
            s_sess = getattr(self, "_scroll_session", None)
            if s_sess is not None and s_sess.continuous_active:
                self._stop_continuous_scroll("scroll_stop", source="voice", heard=str(data or ""))
                return
            if self.working:
                ctrl = getattr(self, "_preempt", None)
                if ctrl is not None:
                    ctrl.cancel_only("barge_in")
                self.stop.set()
                self._cancel_cua()
                self.status.config(text="Stopping current step…")
            return
        if kind=="mic_error":
            self.log("Error", data)
            self.abort()
            self.status.config(text="Voice paused. "+data[:160])
            return
        if kind=="voice_fallback":
            msg = str(data or "Cloud voice unavailable")
            self.log("Route", f"Voice fallback -> {DESKTOP} ({msg})")
            try:
                self.status.config(text="Voxtral unavailable · switching to local Whisper…", fg=HUD_AMBER)
            except tk.TclError:
                pass
            if self.voice_name.get() != DESKTOP and not self.killed.is_set() and not self.closing:
                self.voice_name.set(DESKTOP)
                self._release_warm_voice()
                self.audio_stop.set()
                self.start_audio()
            return
        if kind=="partial":
            s_sess = getattr(self, "_scroll_session", None)
            if self.working and s_sess is not None and s_sess.continuous_active and data and data.strip():
                if is_scroll_stop_command(data):
                    self._stop_continuous_scroll("scroll_stop", source="voice", heard=data.strip())
                    return
            if not self.working:
                self.last.config(text="Hearing · "+data[:100])
                if self._cua_mode() and data.strip():
                    now_p = time.monotonic()
                    if now_p - getattr(self, "_last_partial_prewarm", 0.0) >= 1.5:
                        self._last_partial_prewarm = now_p
                        perc = getattr(self, "_cua_perception", None)
                        if perc is not None and callable(getattr(perc, "prewarm_uia", None)):
                            try:
                                perc.prewarm_uia()
                            except Exception:
                                pass
                        back = getattr(self, "_cua_backend", None)
                        if back is not None and callable(getattr(back, "prewarm_connection", None)):
                            try:
                                threading.Thread(target=back.prewarm_connection, name="cua-tls-prewarm", daemon=True).start()
                            except Exception:
                                pass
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
        raw_heard = text
        s_sess = getattr(self, "_scroll_session", None)
        if self._cua_mode() is True:
            if is_mic_pause_command(raw_heard):
                if getattr(self, "activity", None):
                    self.log("Command", raw_heard, turn)
                self.abort()
                return
            if self.working and s_sess is not None and s_sess.continuous_active:
                if getattr(self, "activity", None):
                    self.log("Command", raw_heard, turn)
                if is_scroll_stop_command(raw_heard):
                    self._stop_continuous_scroll("scroll_stop", source="voice", heard=raw_heard, turn=turn)
                    return
                live_cmd = parse_scroll_command(raw_heard, s_sess)
                if live_cmd is not None and live_cmd.live_adjust:
                    new_dir, new_spd = s_sess.adjust_continuous(
                        direction=live_cmd.direction,
                        speed_delta=live_cmd.speed_delta,
                    )
                    self.log("Route", f"Scroll adjusted -> {new_dir} ({new_spd:.2f}x)", turn)
                    try:
                        self.status.config(
                            text=f"Scrolling {new_dir} ({new_spd:.1f}x) · say 'stop' to halt",
                            fg=HUD_MINT,
                        )
                    except tk.TclError:
                        pass
                    return
                self._handle_preempt_input(
                    raw_heard.strip(),
                    source="voice",
                    target=target,
                    end=end,
                    speech=speech,
                    turn=turn,
                )
                return
            if self.working:
                clean_voice = raw_heard.strip()
                parsed_live = command(raw_heard)
                if parsed_live.startswith("replace: "):
                    clean_voice = parsed_live.removeprefix("replace: ").strip()
                    if self._memory_active() and clean_voice:
                        consolidator = getattr(self, "_memory_consolidator", None)
                        if consolidator is not None:
                            try:
                                consolidator.record_correction(
                                    new_value=clean_voice,
                                    turn_id=getattr(turn, "id", "") or "",
                                )
                            except Exception:
                                pass
                if getattr(self, "activity", None):
                    self.log("Command", clean_voice, turn)
                self._handle_preempt_input(
                    clean_voice,
                    source="voice",
                    target=target,
                    end=end,
                    speech=speech,
                    turn=turn,
                )
                return
            # Idle in CUA mode: trailing stop-word transcript right after partial stopped
            # continuous scrolling OR standalone "stop" MUST keep microphone listening!
            if (time.monotonic() - getattr(self, "_last_scroll_stop_at", 0.0)) < 4.0 and is_scroll_stop_command(raw_heard):
                if getattr(self, "activity", None):
                    self.log("Ignored", f"Scroll already stopped ({raw_heard})", turn)
                return
            if is_stop_only_command(raw_heard):
                if getattr(self, "activity", None):
                    self.log("Command", raw_heard, turn)
                self._clear_clarification()
                self.pending.clear()
                try:
                    self.status.config(text="Stopped · Listening", fg=HUD_MUTED)
                except tk.TclError:
                    pass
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
            self._clear_clarification()
            self.pending.clear()
            if self.working:
                ctrl = getattr(self, "_preempt", None)
                if ctrl is not None:
                    ctrl.cancel_only("never_mind")
                self.stop.set()
                self._cancel_cua()
            return
        if self.working and self._cua_mode() is True:
            clean_voice = text.removeprefix("replace: ").strip() if text.startswith("replace: ") else text.strip()
            if text.startswith("replace: ") and self._memory_active() and clean_voice:
                consolidator = getattr(self, "_memory_consolidator", None)
                if consolidator is not None:
                    try:
                        consolidator.record_correction(
                            new_value=clean_voice,
                            turn_id=getattr(turn, "id", "") or "",
                        )
                    except Exception:
                        pass
            self._handle_preempt_input(
                clean_voice,
                source="voice",
                target=target,
                end=end,
                speech=speech,
                turn=turn,
            )
            return
        if text.startswith("replace: "):
            self.pending.clear()
            text = text.removeprefix("replace: ")
            if self._memory_active() and text.strip():
                consolidator = getattr(self, "_memory_consolidator", None)
                if consolidator is not None:
                    try:
                        consolidator.record_correction(
                            new_value=text.strip(),
                            turn_id=getattr(turn, "id", "") or "",
                        )
                    except Exception:
                        pass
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
            self.controls(False)
            active_clar = self._active_clarification()
            if active_clar is not None:
                self.root.title("AakashDive   /   Waiting for answer")
                self.status.config(text=active_clar.clarification.question[:200], fg=HUD_AMBER)
                return
            self.root.title("AakashDive   /   Listening")
            comp = getattr(self, "_composition", None)
            if comp is not None and comp.active:
                if comp.is_expired():
                    comp.clear()
                    self._sync_dictation_mode()
                else:
                    comp_cue = f"Composing {comp.kind} ({len(comp.text)} chars) · say 'add…', 'make it…', or 'done'"
                    if self.activity:
                        self.activity.workflow.config(text=comp_cue)
                    self.status.config(text=comp_cue, fg=HUD_MINT)
                    return
            if self.activity:
                self.activity.workflow.config(text=self.session.status())
            self.status.config(text=self.session.status() or "Listening · F8 mic · Ctrl+E exit", fg=HUD_MUTED)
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
                self._clear_clarification()
                message = "Withdrawn · existing edits left intact"
                self.log("Result", message, turn)
                self.last.config(text=message)
                self.next_turn()
                return
            mem_msg = self._handle_memory_command(goal_text, turn)
            if mem_msg is not None:
                self.log("Result", mem_msg, turn)
                self.last.config(text=mem_msg)
                self.status.config(text=mem_msg)
                self.next_turn()
                return
            self.target = target
            self.controls(False)
            self._set_request_text(goal_text)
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
        mem_msg = self._handle_memory_command(text, turn)
        if mem_msg is not None:
            self.log("Result", mem_msg, turn)
            self.last.config(text=mem_msg)
            self.status.config(text=mem_msg)
            self.next_turn()
            return
        decision = self.session.resolve(text,speech,end)
        corr = getattr(decision, "correction", None)
        if corr is not None:
            self._record_correction_memory(corr, turn)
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
        self._set_request_text(decision.command or text)
        self.last.config(text="Heard · "+text[:110])
        self.speech_deadline = end + 15
        self.prepare(turn=turn,edit=decision.edit)

    def _assess_clarification(self, text, target):
        app_exe = ""
        window_title = ""
        open_windows = ()
        try:
            if target and len(target) >= 2 and target[1]:
                window_title = str(target[1][1] or "")
                try:
                    from app.windows_observer import executable
                    app_exe = executable(target[1])
                except Exception:
                    try:
                        from app.windows_focus import safe_identity
                        import psutil
                        pid = safe_identity(target[0])[0]
                        name = psutil.Process(pid).name().lower()
                        app_exe = "whatsapp.exe" if name == "whatsapp.root.exe" else name
                    except Exception:
                        app_exe = ""
            from app.windows_focus import list_top_windows
            wins = list_top_windows()
            open_windows = tuple((win.exe or win.title) for win in wins if (win.exe or win.title))
        except Exception:
            pass
        retriever = self._memory_retriever if self._memory_active() else None
        s_sess = getattr(self, "_scroll_session", None)
        t_hwnd = int(target[0]) if (target and target[0]) else 0
        scroll_active = bool(s_sess is not None and s_sess.is_recent(hwnd=t_hwnd, app_exe=app_exe))
        try:
            return assess_command(
                text,
                app_exe=app_exe,
                window_title=window_title,
                open_windows=open_windows,
                memory_retriever=retriever,
                scroll_active=scroll_active,
            )
        except Exception:
            return None

    def _hide_operator_windows(self):
        # Windows with WDA_EXCLUDEFROMCAPTURE are invisible to screenshots already,
        # so they stay smoothly hovering without flickering. Only hide non-excluded fallbacks.
        windows = []
        if not getattr(self, "hud_capture_excluded", False):
            windows.append(self.root)
        if self.activity and not getattr(self.activity, "capture_excluded", False):
            windows.append(self.activity.win)
        handles = [top_level_hwnd(win) or get_parent(win.winfo_id()) for win in windows]
        visible = [h for h in handles if h and is_visible(h) and not is_minimized(h)]
        for hwnd in reversed(visible):
            show_window(hwnd, 0)  # SW_HIDE
        return visible

    def _run_cua_with_escalation(
        self,
        text,
        *,
        mode,
        target,
        stop,
        token,
        pointer,
        turn,
        turn_id,
        use_ui,
        use_som,
        allow_escalation=True,
        goal_override=None,
        force_escalate=False,
    ):
        """Run CUA with proactive cloud escalation and one-shot reactive stuck fallback."""
        _hwnd, app_exe, window_title = self._extract_target_identity(target)
        if attachment_task(text, getattr(self, "_resume", None)):
            from app.cua_loop import RunResult
            resume = getattr(self, "_resume", None)
            if not resume:
                return RunResult("ask", text, 0, (), "Attach a résumé in the options drawer first.")
            if (mode == MODE_MISTRAL or draft_request(text)) and not resume.cloud:
                return RunResult("ask", text, 0, (), "Résumé is local only. Cloud drafting and Mistral forms need résumé access.")
            if draft_request(text):
                context = self._draft_context_snippet(_hwnd, app_exe, window_title) if _hwnd and "question" in text.casefold() else ""
                self.log("Route", "Résumé draft via mistral-large-4", turn)
                draft, meta = generate_composed_text(
                    text, kind="document", app_context=context, api_key=configured_key(),
                    resume_data=resume.draft_data(text + " " + context), stop=stop,
                    register_abort=getattr(token, "register_abort", None), timeout_s=45,
                )
                if stop.is_set():
                    return RunResult("stopped", text, 0, (), "Cancelled.")
                if not meta.get("used_cloud") or not draft:
                    return RunResult("error", text, 0, (), "Mistral Large drafting unavailable. No text entered.")
                return RunResult("draft", text, 0, (), draft)
            if not _hwnd:
                return RunResult("ask", text, 0, (), "Focus the form window first.")
            # Never escalate a local résumé turn or use the unconstrained prose delivery path.
            runner = self._ensure_cua_runner(mode, stop, pointer)
            self._active_cua_runner = runner
            return runner.run(text, stop=stop, trace=self.trace, turn=turn, turn_id_override=turn_id,
                              include_ui=True, som=use_som, resume=resume, resume_hwnd=_hwnd)
        cloud_on = self._cloud_active()
        has_key = bool(configured_key())
        decision = None
        if allow_escalation:
            decision = classify_escalation(
                text,
                mode=mode,
                cloud_enabled=cloud_on,
                has_api_key=has_key,
                app_exe=app_exe,
                window_title=window_title,
            )
            if force_escalate and cloud_on and has_key and (decision is None or not decision.should_escalate):
                from app.escalation import EscalationDecision
                decision = EscalationDecision(
                    should_escalate=True,
                    category="draft_delivery",
                    strategy="cloud_cua",
                    reason="Delivering drafted prose via Mistral 5 Flash",
                    target_model=DEFAULT_DRAFT_MODEL,
                    reasoning_effort="low",
                    max_steps=15,
                )

        def _speak_if_requested(dec, res):
            if dec is not None and getattr(dec, "speak_summary", False) and getattr(res, "status", "") == "done":
                tts = getattr(self, "_escalated_tts", None) or getattr(self, "_tts", None)
                if tts is not None and getattr(res, "message", ""):
                    try:
                        tts.speak(str(res.message)[:220])
                    except Exception:
                        pass

        def _call_run(runner, goal_str, *, inc_ui, do_som, max_steps=None):
            self._active_cua_runner = runner
            r_kwargs = dict(stop=stop, trace=self.trace, turn=turn, include_ui=inc_ui, som=do_som)
            try:
                sig = inspect.signature(runner.run)
                has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if max_steps is not None and (has_kw or "max_steps" in sig.parameters):
                    r_kwargs["max_steps"] = max_steps
                if turn_id and (has_kw or "turn_id_override" in sig.parameters):
                    r_kwargs["turn_id_override"] = turn_id
            except (TypeError, ValueError):
                if max_steps is not None:
                    r_kwargs["max_steps"] = max_steps
                if turn_id:
                    r_kwargs["turn_id_override"] = turn_id
            return runner.run(goal_str, **r_kwargs)

        if decision is not None and decision.should_escalate:
            self.log(
                "Route",
                f"Escalating ({decision.category}) -> {decision.target_model} (max_steps={decision.max_steps})",
                turn,
            )
            esc_goal = goal_override or decision.goal_prompt_override or text
            esc_runner = self._ensure_escalated_runner(
                stop,
                pointer,
                target_model=decision.target_model,
                reasoning_effort=decision.reasoning_effort,
            )
            result = _call_run(
                esc_runner,
                esc_goal,
                inc_ui=True,
                do_som=use_som,
                max_steps=decision.max_steps,
            )
            _speak_if_requested(decision, result)
            return result

        runner = self._ensure_cua_runner(mode, stop, pointer)
        primary_goal = goal_override or text
        result = _call_run(runner, primary_goal, inc_ui=use_ui, do_som=use_som)

        if (
            allow_escalation
            and mode in (MODE_DESKFORGE, MODE_LOCAL_CUA)
            and cloud_on
            and has_key
            and not stop.is_set()
            and getattr(result, "status", "") in ("stuck", "error")
            and getattr(result, "message", "") != "Clicked once. No visible change confirmed."
        ):
            receipts = getattr(result, "receipts", ()) or ()
            step_summaries = [
                f"{getattr(r.action, 'op', '?')} -> {getattr(r, 'status', '?')}"
                + (f" ({r.detail})" if getattr(r, "detail", "") else "")
                for r in receipts[-3:]
            ]
            fb = build_stuck_fallback_decision(
                text,
                mode=mode,
                cloud_enabled=cloud_on,
                has_api_key=has_key,
                step_summaries=step_summaries,
            )
            if fb.should_escalate and not stop.is_set():
                self.log(
                    "Route",
                    f"Stuck fallback -> {fb.target_model} (after {getattr(result, 'status', '')})",
                    turn,
                )
                esc_runner = self._ensure_escalated_runner(
                    stop,
                    pointer,
                    target_model=fb.target_model,
                    reasoning_effort=fb.reasoning_effort,
                )
                result = _call_run(
                    esc_runner,
                    fb.goal_prompt_override or text,
                    inc_ui=True,
                    do_som=use_som,
                    max_steps=fb.max_steps,
                )
        return result

    def prepare(self, *, turn=None, edit=None, typed_override=None):
        if self.busy or self.killed.is_set():
            return
        is_typed = bool(typed_override) if typed_override is not None else (not self.hands_free)
        if is_typed:
            self.speech_deadline = None
        target = capture_target() if is_typed else self.target
        # Bug E5: refresh stale/self-PID voice target in CUA mode before local routing.
        if self._cua_mode() and not is_typed:
            stale = (target is None or not target[1] or target[1][0] == os.getpid())
            if not stale:
                try:
                    from app.windows_mouse import identity as _win_id
                    stale = (_win_id(target[0])[:2] != target[1])
                except Exception:
                    stale = True
            if stale:
                try:
                    live_t = capture_target()
                    if live_t and live_t[1] and live_t[1][0] != os.getpid():
                        target = live_t
                except Exception:
                    pass
        text = self.request.get("1.0","end-1c")
        confirmed_send_draft = False
        if self._cua_mode() and getattr(self, "_pending_clarification", None) is not None:
            pending_clar = self._active_clarification()
            if pending_clar is not None:
                clar_reason = pending_clar.clarification.reason
                self._clear_clarification()
                clar_action, resolved = resolve_clarification(text, pending_clar)
                if clar_action == "cancelled":
                    self._approved_risky_once = False
                    cancel_msg = "Send cancelled · draft kept." if clar_reason == "confirm_send_draft" else "Cancelled."
                    self.log("Result", cancel_msg, turn)
                    self.last.config(text=cancel_msg)
                    self.status.config(text=cancel_msg, fg=HUD_MUTED)
                    self._clear_request_text()
                    if self.hands_free and self.pending:
                        self.next_turn()
                    return
                if clar_action == "resolved" and resolved:
                    if clar_reason == "confirm_risky":
                        self._approved_risky_once = True
                        self.log("Route", f"Risky action approved -> {resolved}", turn)
                    elif clar_reason == "confirm_send_draft":
                        confirmed_send_draft = True
                        self._approved_risky_once = True
                        comp = getattr(self, "_composition", None)
                        if comp is not None:
                            if comp.target_hwnd and (not target or not target[0]):
                                target = (comp.target_hwnd, (0, comp.target_title or ""))
                            comp.clear()
                            self._sync_dictation_mode()
                        resolved = "Send the drafted message/email now."
                        self.log("Route", "Draft send confirmed by user.", turn)
                    else:
                        self.log("Route", f"Clarified -> {resolved}", turn)
                    text = resolved
                    self._set_request_text(resolved)
        live = getattr(self,"live_context",None) if self.hands_free else None
        self.retry_focus = None
        inverse,self.inverse = self.inverse,None
        cloud = self._cloud_active()
        self.clear()
        self.working = True
        self.controls(True, keep_input=True)
        ctrl = getattr(self, "_preempt", None)
        if ctrl is None:
            ctrl = self._preempt = PreemptionController()
        token = ctrl.begin_execution()
        self.stop = stop = token.event
        self.epoch = epoch = token.epoch
        token.register_abort(self._cancel_cua)
        if turn is None:
            turn_id = self._next_turn_id()
            self.turn = turn = self.trace.begin_turn(turn_id=turn_id) if self.trace else None
        else:
            turn_id = getattr(turn, "id", "") or self._next_turn_id()
            self.turn = turn
        if self._cua_mode():
            if not text.strip():
                self.working = False
                self.controls(False)
                return
            self.status.config(text=f"Running {self.mode_name.get()} · Ctrl+E exits")
            mode = self.mode_name.get()
            typed = is_typed
            pointer = (lambda kind,data:self.events.put(("cursor",(kind,data)))) if self.independent.get() else None
            resume_task = attachment_task(text, getattr(self, "_resume", None))
            if (resume_task and self._resume and not self._resume.cloud
                    and (mode == MODE_MISTRAL or draft_request(text))):
                from tkinter import messagebox
                from dataclasses import replace
                if messagebox.askyesno("Résumé access",
                        "Allow Mistral to use résumé excerpts for form and draft requests this session? "
                        "Mistral GUI tasks also include screenshots.", parent=self.root):
                    self._resume = replace(self._resume, cloud=True)
                    self.resume_btn.config(text="Detach résumé · cloud allowed")
            use_ui = (mode != MODE_DESKFORGE)
            som_var = getattr(self, "som", None)
            use_som = bool(som_var.get()) if (som_var is not None and use_ui) else False
            hidden = self._hide_operator_windows()
            def cua_worker():
                try:
                    from app.cua_loop import RunResult
                    started = time.monotonic()
                    if pointer is not None:
                        pointer("follow", clamp_bubble_text(f"Running {text.strip()}"))
                    sta_ctx = u.UIAutomationInitializerInThread() if hasattr(u, "UIAutomationInitializerInThread") else None
                    with sta_ctx if sta_ctx is not None else nullcontext():
                        # 0.5) Continuous scrolling ("keep scrolling", "down down down keep going", etc.).
                        scroll_event = None
                        s_sess = getattr(self, "_scroll_session", None)
                        if s_sess is None:
                            s_sess = self._scroll_session = ScrollSession()
                        comp_cur = getattr(self, "_composition", None)
                        comp_is_active = bool(comp_cur is not None and comp_cur.active and not comp_cur.is_expired())
                        if not confirmed_send_draft and not resume_task:
                            st_hwnd, st_exe, st_title = self._extract_target_identity(target)
                            # During active dictation, only explicit "scroll ..." / "keep scrolling" escapes.
                            scroll_cmd = parse_scroll_command(
                                text,
                                None if comp_is_active else s_sess,
                                hwnd=st_hwnd,
                                app_exe=st_exe,
                                window_title=st_title,
                            )
                            if scroll_cmd is not None and scroll_cmd.continuous:
                                scroll_target = resolve_scroll_target(
                                    scroll_cmd,
                                    s_sess,
                                    hwnd=st_hwnd,
                                    app_exe=st_exe,
                                    window_title=st_title,
                                )
                                if not scroll_target.needs_chat_switch:
                                    if comp_is_active and comp_cur is not None:
                                        comp_cur.clear()
                                        self._sync_dictation_mode()
                                    s_sess.record_scroll(
                                        direction=scroll_cmd.direction,
                                        hwnd=st_hwnd,
                                        app_exe=st_exe,
                                        window_title=st_title,
                                        section=scroll_target.section,
                                        chat_name=scroll_cmd.chat_name,
                                        fx=scroll_target.fx,
                                        fy=scroll_target.fy,
                                    )
                                    ticks, stop_msg = self._run_continuous_scroll_loop(
                                        scroll_cmd, scroll_target, target, stop, pointer
                                    )
                                    res = RunResult(
                                        "stopped" if stop.is_set() else "done",
                                        text,
                                        max(1, ticks),
                                        (),
                                        stop_msg,
                                        turn_id=turn_id,
                                        epoch=epoch,
                                        elapsed_ms=(time.monotonic() - started) * 1000,
                                    )
                                    scroll_event = ("cua_done", res)

                        # 1) Fast deterministic Tier 0 window shortcuts (includes section-targeted & repeated scroll).
                        message = None
                        if scroll_event is None and not confirmed_send_draft and not resume_task:
                            tier0_scanner = getattr(getattr(self, "_cua_perception", None), "scanner", None)
                            try:
                                rw_sig = inspect.signature(run_window_command)
                                rw_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in rw_sig.parameters.values())
                                rw_kw = dict(turn=turn, epoch=epoch, typed=typed)
                                if tier0_scanner is not None and (rw_has_kw or "scanner" in rw_sig.parameters):
                                    rw_kw["scanner"] = tier0_scanner
                                if not comp_is_active and (rw_has_kw or "scroll_session" in rw_sig.parameters):
                                    rw_kw["scroll_session"] = s_sess
                                if pointer is not None and (rw_has_kw or "pointer_callback" in rw_sig.parameters):
                                    rw_kw["pointer_callback"] = pointer
                                message = run_window_command(text, target, stop, **rw_kw)
                            except (TypeError, ValueError):
                                message = run_window_command(text, target, stop, turn=turn, epoch=epoch, typed=typed)
                        if scroll_event is not None:
                            event = scroll_event
                        elif message is not None:
                            if not message.lower().startswith(("scroll ", "scrolled ")):
                                t_hwnd0, t_exe0, t_title0 = self._extract_target_identity(target)
                                s_sess.on_non_scroll_action(hwnd=t_hwnd0, app_exe=t_exe0, window_title=t_title0)
                            elif comp_is_active and comp_cur is not None:
                                comp_cur.clear()
                                self._sync_dictation_mode()
                            result = RunResult("done", text, 1, (), message, turn_id=turn_id, epoch=epoch,
                                               elapsed_ms=(time.monotonic()-started)*1000)
                            event = ("cua_done", result)
                        else:
                            # 2) Multi-turn composition / dictation continuity & single-request API drafting.
                            comp_event = None
                            if not confirmed_send_draft and not resume_task:
                                comp = getattr(self, "_composition", None)
                                if comp is None:
                                    comp = self._composition = CompositionSession()
                                t_hwnd, t_exe, t_title = self._extract_target_identity(target)
                                if comp.active and comp.is_expired():
                                    comp.clear()
                                    self._sync_dictation_mode()

                                if comp.active:
                                    followup = classify_followup(text, comp, current_hwnd=t_hwnd, current_app=t_exe)
                                    act = followup.action
                                    if act == "escape":
                                        comp.clear()
                                        self._sync_dictation_mode()
                                    elif act == "finish":
                                        comp.clear()
                                        self._sync_dictation_mode()
                                        res = RunResult("done", text, 0, (), "Dictation finished.", turn_id=turn_id, epoch=epoch,
                                                        elapsed_ms=(time.monotonic()-started)*1000)
                                        comp_event = ("cua_done", res)
                                    elif act == "cancel":
                                        comp.clear()
                                        self._sync_dictation_mode()
                                        res = RunResult("done", text, 0, (), "Draft discarded.", turn_id=turn_id, epoch=epoch,
                                                        elapsed_ms=(time.monotonic()-started)*1000)
                                        comp_event = ("cua_done", res)
                                    elif act == "read_back":
                                        preview_msg = comp.text or "Draft is empty."
                                        res = RunResult("done", text, 0, (), preview_msg, turn_id=turn_id, epoch=epoch,
                                                        elapsed_ms=(time.monotonic()-started)*1000)
                                        comp_event = ("cua_done", res)
                                    elif act == "send":
                                        # NEVER auto-send: always route through explicit confirmation Clarification.
                                        clar = Clarification(
                                            question=f"Send this {comp.kind}?",
                                            original_goal=text,
                                            suggested_rewrite="confirm send draft",
                                            reason="confirm_send_draft",
                                        )
                                        res = RunResult("ask", text, 0, (), clar.question, turn_id=turn_id, epoch=epoch,
                                                        elapsed_ms=(time.monotonic()-started)*1000)
                                        comp_event = ("cua_ask", (res, clar))
                                    elif act == "undo_edit":
                                        prev = comp.undo()
                                        if prev is None:
                                            msg_u = "Nothing to undo in draft."
                                        else:
                                            ok_dir = self._deliver_text_direct(
                                                prev, target, stop, replace_all=True, chat_safe=comp.is_chat_app
                                            )
                                            if ok_dir:
                                                msg_u = "Reverted to previous draft version."
                                            else:
                                                cua_goal = (
                                                    f"Select all text in the active compose box and replace it with "
                                                    f"this exact text without sending:\n{prev}"
                                                )
                                                res = self._run_cua_with_escalation(
                                                    text,
                                                    mode=mode,
                                                    target=target,
                                                    stop=stop,
                                                    token=token,
                                                    pointer=pointer,
                                                    turn=turn,
                                                    turn_id=turn_id,
                                                    use_ui=use_ui,
                                                    use_som=use_som,
                                                    allow_escalation=True,
                                                    goal_override=cua_goal,
                                                )
                                                comp_event = ("cua_done", res)
                                                msg_u = ""
                                        if comp_event is None:
                                            res = RunResult("done", text, 1, (), msg_u, turn_id=turn_id, epoch=epoch,
                                                            elapsed_ms=(time.monotonic()-started)*1000)
                                            comp_event = ("cua_done", res)
                                    elif act == "append_verbatim":
                                        addition = followup.text or text
                                        if comp.text:
                                            sep = "" if addition.startswith("\n") else " "
                                            new_full = comp.text + sep + addition
                                            delta_txt = sep + addition
                                        else:
                                            new_full = addition
                                            delta_txt = addition
                                        comp.record_text(new_full)
                                        ok_dir = self._deliver_text_direct(
                                            delta_txt, target, stop, replace_all=False, chat_safe=comp.is_chat_app
                                        )
                                        if ok_dir:
                                            res = RunResult("done", text, 1, (), f"Typed: {addition[:120]}", turn_id=turn_id, epoch=epoch,
                                                            elapsed_ms=(time.monotonic()-started)*1000)
                                        else:
                                            cua_goal = (
                                                f"Focus the compose or text area and type this exact text "
                                                f"without sending or submitting:\n{delta_txt}"
                                            )
                                            res = self._run_cua_with_escalation(
                                                text,
                                                mode=mode,
                                                target=target,
                                                stop=stop,
                                                token=token,
                                                pointer=pointer,
                                                turn=turn,
                                                turn_id=turn_id,
                                                use_ui=use_ui,
                                                use_som=use_som,
                                                allow_escalation=False,
                                                goal_override=cua_goal,
                                            )
                                        comp_event = ("cua_done", res)
                                    elif act == "rewrite_or_edit":
                                        draft_ctx = self._draft_context_snippet(t_hwnd, t_exe, t_title)
                                        self.log("Route", f"Drafting edit with {DEFAULT_DRAFT_MODEL}", turn)
                                        generated, meta = generate_composed_text(
                                            followup.instruction or text,
                                            kind=comp.kind,
                                            existing_text=comp.text,
                                            app_context=draft_ctx,
                                            api_key=configured_key(),
                                            cloud_enabled=self._cloud_active(),
                                            stop=token.event,
                                            register_abort=token.register_abort,
                                        )
                                        if stop.is_set() or meta.get("cancelled"):
                                            res = RunResult("stopped", text, 0, (), "Cancelled.", turn_id=turn_id, epoch=epoch,
                                                            elapsed_ms=(time.monotonic()-started)*1000)
                                        elif not meta.get("used_cloud"):
                                            res = RunResult("done", text, 0, (), "Cloud drafting unavailable — draft unchanged.",
                                                            turn_id=turn_id, epoch=epoch, elapsed_ms=(time.monotonic()-started)*1000)
                                        else:
                                            if generated:
                                                comp.record_text(generated)
                                            text_to_write = generated or comp.text
                                            ok_dir = self._deliver_text_direct(
                                                text_to_write, target, stop, replace_all=True, chat_safe=comp.is_chat_app
                                            )
                                            if ok_dir:
                                                model_note = f" ({meta.get('model')})" if meta.get("model") else ""
                                                res = RunResult("done", text, 1, (), f"Updated draft{model_note}: {text_to_write[:140]}",
                                                                turn_id=turn_id, epoch=epoch, elapsed_ms=(time.monotonic()-started)*1000)
                                            else:
                                                cua_goal = (
                                                    f"User request: {text}\n"
                                                    f"Focus the compose or text area, replace any existing draft with this exact text, "
                                                    f"and do NOT send or submit:\n{text_to_write}"
                                                )
                                                res = self._run_cua_with_escalation(
                                                    text,
                                                    mode=mode,
                                                    target=target,
                                                    stop=stop,
                                                    token=token,
                                                    pointer=pointer,
                                                    turn=turn,
                                                    turn_id=turn_id,
                                                    use_ui=use_ui,
                                                    use_som=use_som,
                                                    allow_escalation=True,
                                                    goal_override=cua_goal,
                                                    force_escalate=True,
                                                )
                                        comp_event = ("cua_done", res)
                                else:
                                    intent = detect_composition_start(text, app_exe=t_exe, window_title=t_title)
                                    # Without a destination, a generic reply needs visual grounding
                                    # before drafting. Avoid a speculative network round-trip.
                                    if not t_hwnd and text.casefold().startswith("reply that "):
                                        intent = None
                                    if intent is not None:
                                        can_type_direct_on_start = (
                                            not intent.target_hint
                                            and self._is_dedicated_editor_target(t_exe, t_title)
                                        )
                                        comp.start(
                                            kind=intent.kind,
                                            target_hwnd=t_hwnd,
                                            target_app_exe=t_exe,
                                            target_title=t_title,
                                        )
                                        self._sync_dictation_mode()
                                        if intent.needs_high_intelligence:
                                            draft_ctx = self._draft_context_snippet(t_hwnd, t_exe, t_title)
                                            self.log("Route", f"Drafting with {DEFAULT_DRAFT_MODEL}", turn)
                                            generated, meta = generate_composed_text(
                                                intent.instruction or text,
                                                kind=intent.kind,
                                                app_context=draft_ctx,
                                                api_key=configured_key(),
                                                cloud_enabled=self._cloud_active(),
                                                stop=token.event,
                                                register_abort=token.register_abort,
                                            )
                                            if stop.is_set() or meta.get("cancelled"):
                                                res = RunResult("stopped", text, 0, (), "Cancelled.", turn_id=turn_id, epoch=epoch,
                                                                elapsed_ms=(time.monotonic()-started)*1000)
                                                comp_event = ("cua_done", res)
                                            elif not meta.get("used_cloud"):
                                                # Never type raw instructions verbatim when cloud drafting is off/unavailable.
                                                comp.clear()
                                                self._sync_dictation_mode()
                                                comp_event = None
                                            else:
                                                text_to_write = generated
                                                comp.record_text(text_to_write)
                                                ok_dir = can_type_direct_on_start and self._deliver_text_direct(
                                                    text_to_write, target, stop, replace_all=False, chat_safe=comp.is_chat_app
                                                )
                                                if ok_dir:
                                                    model_note = f" ({meta.get('model')})" if meta.get("model") else ""
                                                    res = RunResult("done", text, 1, (), f"Drafted{model_note}: {text_to_write[:140]}",
                                                                    turn_id=turn_id, epoch=epoch, elapsed_ms=(time.monotonic()-started)*1000)
                                                else:
                                                    cua_goal = (
                                                        f"User request: {text}\n"
                                                        f"Focus the matching compose or text area and type this exact text "
                                                        f"without sending or submitting:\n{text_to_write}"
                                                    )
                                                    res = self._run_cua_with_escalation(
                                                        text,
                                                        mode=mode,
                                                        target=target,
                                                        stop=stop,
                                                        token=token,
                                                        pointer=pointer,
                                                        turn=turn,
                                                        turn_id=turn_id,
                                                        use_ui=use_ui,
                                                        use_som=use_som,
                                                        allow_escalation=True,
                                                        goal_override=cua_goal,
                                                        force_escalate=True,
                                                    )
                                                comp_event = ("cua_done", res)
                                        elif intent.literal_text:
                                            comp.record_text(intent.literal_text)
                                            ok_dir = can_type_direct_on_start and self._deliver_text_direct(
                                                intent.literal_text, target, stop, replace_all=False, chat_safe=comp.is_chat_app
                                            )
                                            if ok_dir:
                                                res = RunResult("done", text, 1, (), f"Typed: {intent.literal_text[:120]}",
                                                                turn_id=turn_id, epoch=epoch, elapsed_ms=(time.monotonic()-started)*1000)
                                            else:
                                                cua_goal = (
                                                    f"Focus the compose or text area and type this exact text "
                                                    f"without sending or submitting:\n{intent.literal_text}"
                                                )
                                                res = self._run_cua_with_escalation(
                                                    text,
                                                    mode=mode,
                                                    target=target,
                                                    stop=stop,
                                                    token=token,
                                                    pointer=pointer,
                                                    turn=turn,
                                                    turn_id=turn_id,
                                                    use_ui=use_ui,
                                                    use_som=use_som,
                                                    allow_escalation=False,
                                                    goal_override=cua_goal,
                                                )
                                            comp_event = ("cua_done", res)
                                        else:
                                            res = RunResult("done", text, 0, (), "Dictation mode active · speak or type what to write.",
                                                            turn_id=turn_id, epoch=epoch, elapsed_ms=(time.monotonic()-started)*1000)
                                            comp_event = ("cua_done", res)

                            if comp_event is not None:
                                event = comp_event
                            else:
                                clarification = None if (confirmed_send_draft or resume_task) else self._assess_clarification(text, target)
                                if clarification is not None:
                                    result = RunResult("ask", text, 0, (), clarification.question, turn_id=turn_id, epoch=epoch,
                                                       elapsed_ms=(time.monotonic()-started)*1000)
                                    event = ("cua_ask", (result, clarification))
                                else:
                                    # Return keyboard focus to the external target before CUA starts
                                    # so the floating HUD textbox is never touched.
                                    if target and target[0]:
                                        try:
                                            fg = int(foreground() or 0)
                                            if fg and safe_identity(fg)[0] == os.getpid():
                                                focus_window(target[0], stop)
                                        except Exception:
                                            pass
                                    result = self._run_cua_with_escalation(
                                        text,
                                        mode=mode,
                                        target=target,
                                        stop=stop,
                                        token=token,
                                        pointer=pointer,
                                        turn=turn,
                                        turn_id=turn_id,
                                        use_ui=use_ui,
                                        use_som=use_som,
                                        allow_escalation=True,
                                    )
                                    event = ("cua_done", result)
                except Exception as exc:
                    event = ("error", str(exc) or type(exc).__name__)
                finally:
                    self.events.put(("restore_operator", hidden))
                self._emit_epoch(epoch, event[0], event[1])
            self.executor = threading.Thread(target=cua_worker, daemon=True)
            try:
                self.executor.start()
            except RuntimeError as exc:
                self.events.put(("restore_operator", hidden))
                self._emit_epoch(epoch, "error", str(exc))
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
                if epoch != self.epoch:
                    return
                self.events.put(("plan",(goals,"Mistral 5 Flash" if routes else "Local",targets)))
            except live_plan.Reply as exc:
                if epoch == self.epoch:
                    self.events.put(("reply",str(exc)))
            except Exception as exc:
                if epoch == self.epoch:
                    self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def approve(self):
        if self.killed.is_set() or self.stop.is_set() or not self.preview or self.busy or time.monotonic()>self.preview:
            self.clear()
            self.status.config(text="Please preview the task again.")
            return
        self.preview = None
        self.working = True
        self.controls(True, keep_input=True)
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
                if pointer is not None:
                    self.events.put(("cursor_status", clamp_bubble_text(f"{app} {goals[index].title}")))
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
                        if epoch == self.epoch:
                            self.events.put(("direct_done",(window,receipts[-1].status)))
                        return
                    run_goals(goals,stop,progress,None,verifier,pointer)
                    if verifier:
                        verifier.reset_task()
                        self.idle_until = time.monotonic()+180
                if epoch == self.epoch:
                    self.events.put(("done",None))
            except Exception as exc:
                self.release_model()
                if epoch == self.epoch:
                    self.events.put(("error",str(exc)))
        self.executor = threading.Thread(target=worker,daemon=True)
        self.working = True
        self.executor.start()

    def restart_session(self):
        """Reset API cost to $0.0000 and start every in-memory session state from a clean slate."""
        if self.killed.is_set() or getattr(self, "closing", False):
            return
        # 1. Cancel any active execution / scroll / CUA call cleanly (without toggling mic).
        old_epoch = 0
        ctrl = getattr(self, "_preempt", None)
        if ctrl is not None:
            old_epoch = int(ctrl.current_epoch or 0)
            ctrl.cancel_only("session_restart")
        fresh_ctrl = PreemptionController()
        # Keep epochs monotonically increasing so late events from pre-restart workers never collide.
        fresh_ctrl._epoch = old_epoch + 1
        self._preempt = fresh_ctrl
        self.stop.set()
        self._cancel_cua()
        self._resume = None
        self.resume_btn.config(text="Attach résumé…")
        self.stop = threading.Event()
        self.working = False

        # 2. Drain stale non-audio events so pre-restart cost/steps never bleed into the new slate.
        kept_events = []
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            if ev and ev[0] in ("audio", "voice_key", "restore_operator"):
                kept_events.append(ev)
        for ev in kept_events:
            self.events.put(ev)

        # 3. Reset session API cost counter to $0.0000 everywhere.
        tracker = getattr(self, "cost_tracker", None)
        if tracker is None:
            tracker = self.cost_tracker = SessionCostTracker()
            if self._cost_listener is None:
                self._cost_listener = lambda snap: self.events.put(("cost_update", snap))
            tracker.add_listener(self._cost_listener)
        set_cost_tracker(tracker)
        snap = tracker.reset()
        self._refresh_cost_display(snap)

        # 4. Rotate CUA backend prompt-cache session IDs & reset perception delta/ID caches
        #    while keeping loaded connections/models warm for instant demo recording.
        for backend in (getattr(self, "_cua_backend", None), getattr(self, "_escalated_backend", None)):
            if backend is not None:
                if hasattr(backend, "session_id"):
                    try:
                        backend.session_id = "skydive-cua-" + secrets.token_hex(8)
                    except Exception:
                        pass
                if hasattr(backend, "last_stats") and isinstance(backend.last_stats, dict):
                    backend.last_stats.clear()
        for perc in (getattr(self, "_cua_perception", None), getattr(self, "_escalated_perception", None)):
            if perc is not None and callable(getattr(perc, "reset", None)):
                try:
                    perc.reset()
                except Exception:
                    pass

        # 5. Clear all conversation, composition, scroll, clarification, risky, and turn state.
        self._clear_clarification()
        self._approved_risky_once = False
        self._last_risky_reason = ""
        self._last_risky_action = None
        comp = getattr(self, "_composition", None)
        if comp is not None:
            comp.clear()
        self._sync_dictation_mode()
        s_sess = getattr(self, "_scroll_session", None)
        if s_sess is not None:
            s_sess.clear()
        self._last_scroll_stop_at = 0.0
        self._last_ctx_push = (0.0, "", ())
        self.session = Session()
        self.utterances = Utterances()
        self.pending.clear()
        self.recent = None
        self.retry_focus = None
        self.inverse = None
        self.last_window = None
        self.target = None
        self.ignore_before = 0.0
        self.speech_deadline = None
        self.approved_targets = {}
        turn_lock = getattr(self, "_turn_lock", None)
        if turn_lock is not None:
            with turn_lock:
                self._turn_counter = 0
        else:
            self._turn_counter = 0
        self.turn = None
        self.epoch = 0

        # 6. Reset UI widgets and optional debug activity window.
        self.clear()
        self._clear_request_text(reset_undo=True)
        self.pointer.hide()
        self.controls(False)
        act = getattr(self, "activity", None)
        if act is not None:
            try:
                act.clear()
                act.workflow.config(text="")
                act.set_cost(snap.breakdown_text())
            except Exception:
                pass
        try:
            self.last.config(text="Clean slate · API $0.0000")
            if self.hands_free:
                self.root.title("AakashDive   /   Listening")
                self.status.config(text="Session restarted · API $0.0000 · Listening", fg=HUD_MINT)
            else:
                self.root.title("AakashDive")
                self.status.config(text="Session restarted · API $0.0000 · Ready", fg=HUD_MINT)
        except tk.TclError:
            pass
        self.log("Result", "Session restarted · clean slate ($0.0000)")

    def abort(self):
        self._clear_clarification()
        self._approved_risky_once = False
        self._last_risky_reason = ""
        self._last_risky_action = None
        s_sess = getattr(self, "_scroll_session", None)
        if s_sess is not None:
            s_sess.stop_continuous()
        ctrl = getattr(self, "_preempt", None)
        if ctrl is not None:
            ctrl.cancel_only("abort")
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
        self.clear()
        self.pointer.hide()
        self.run.config(state="disabled")
        self._sync_mic_indicator()
        self.status.config(text="Paused · F8 mic · Ctrl+E exit")

    def close(self):
        self.closing = True
        warm_stop = getattr(self, "_cua_warm_stop", None)
        if warm_stop is not None:
            warm_stop.set()
        self.abort()
        self.release_cua_workers()
        wt = getattr(self, "_cua_warm_thread", None)
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=2.0)
        self._release_warm_voice()
        self._close_memory()
        tracker = getattr(self, "cost_tracker", None)
        listener = getattr(self, "_cost_listener", None)
        if tracker is not None:
            if listener is not None:
                tracker.remove_listener(listener)
            try:
                snap = tracker.snapshot()
                if snap.calls > 0:
                    self.log("Timing", f"Session {snap.breakdown_text()}")
            except Exception:
                pass
        self._close_session_log()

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
        if getattr(self, "_pending_clarification", None) is not None:
            self._active_clarification()
        self._refresh_placeholder()
        debug_batch = []
        while not self.events.empty():
            kind,data = self.events.get_nowait()
            if kind=="cost_update":
                self._refresh_cost_display(data)
                continue
            if kind=="scroll_status":
                if not self.stop.is_set():
                    try:
                        self.status.config(text=str(data)[:200], fg=HUD_MINT)
                    except tk.TclError:
                        pass
                continue
            if kind=="restore_operator":
                for hwnd in data:
                    show_window(hwnd, 8)  # SW_SHOWNA preserves the user's focus.
                continue
            if kind=="inverse":
                if not self.stop.is_set():
                    self.inverse = data
                continue
            if kind=="debug":
                debug_batch.append(data)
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
            if kind=="cursor_status":
                if not self.stop.is_set():
                    if getattr(self.pointer, "_last_pos", None) is not None and not getattr(self.pointer, "following", False):
                        self.pointer.update("status", data)
                    else:
                        self.pointer.update("follow", data)
                continue
            if kind=="cua_step":
                if self.stop.is_set():
                    continue
                if len(data) == 3:
                    step_num, obs, receipt = data
                else:
                    step_num, receipt = data
                    obs = None
                private = bool(getattr(obs, "resume_context", ""))
                raw_action = receipt.action.op if private else getattr(receipt.action, "raw", "")
                if not raw_action and receipt.action.op in ("click", "double", "triple", "right", "middle"):
                    if receipt.action.target_id is not None or (receipt.action.x is not None and receipt.action.y is not None):
                        raw_action = format_ril_subaction(receipt.action)
                raw_action = raw_action or receipt.action.op
                if raw_action and not raw_action.startswith("«"):
                    action_label = f"«{raw_action}»"
                else:
                    action_label = raw_action
                detail_parts = []
                if not private and getattr(receipt, "detail", ""):
                    detail_parts.append(receipt.detail)
                elif getattr(receipt, "pixel_delta", 0.0):
                    detail_parts.append(f"px={receipt.pixel_delta:.1f}%")
                if obs is not None and getattr(obs, "app_exe", ""):
                    detail_parts.append(f"app={obs.app_exe}")
                suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""
                self.log("Tool", f"Step {step_num} · {action_label} -> {receipt.status}{suffix}", self.turn)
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
            if kind=="epoch_event":
                ev_epoch, inner_kind, inner_data = data
                ctrl = getattr(self, "_preempt", None)
                if ctrl is not None and not ctrl.is_current(ev_epoch):
                    # Discard stale completion from preempted/cancelled epoch!
                    if ctrl.has_pending:
                        self.working = False
                        self.controls(False)
                        self._dispatch_preempted()
                    elif ev_epoch == ctrl.current_epoch:
                        self.working = False
                        self.pointer.hide()
                        self.controls(False)
                        tok = ctrl.active_token
                        stop_reason = getattr(tok, "reason", "") if tok is not None else ""
                        is_scroll = "scroll" in stop_reason
                        try:
                            if self.hands_free:
                                msg = "Stopped scrolling · Listening" if is_scroll else "Stopped · Listening"
                                self.status.config(text=msg, fg=HUD_MUTED)
                                self.root.title("AakashDive   /   Listening")
                            else:
                                msg = "Stopped scrolling." if is_scroll else "Stopped."
                                self.status.config(text=msg, fg=HUD_MUTED)
                        except tk.TclError:
                            pass
                    continue
                kind, data = inner_kind, inner_data
            self.working = False
            if self.stop.is_set():
                self.session.settle(False)
                ctrl = getattr(self, "_preempt", None)
                if ctrl is not None and ctrl.has_pending:
                    self.controls(False)
                    self._dispatch_preempted()
                    continue
                if self.hands_free and self.pending:
                    self.pointer.hide()
                    self.clear()
                    self.last_window = None
                    self.next_turn()
                    continue
                self.abort()
            elif kind=="cua_ask":
                result, clarification = data
                self.log("Ask", clarification.question, self.turn)
                self.log("Result", f"ask · {clarification.question}", self.turn)
                self.pointer.hide()
                self.clear()
                self._clear_request_text(reset_undo=True)
                self._set_clarification(clarification)
                if self._tts is not None and clarification.question:
                    self._tts.speak(clarification.question[:180])
            elif kind=="cua_done" and data.status == "draft":
                self.pointer.hide()
                self.clear()
                win = tk.Toplevel(self.root)
                win.title("Résumé draft · Mistral Large 4")
                box = tk.Text(win, wrap="word", padx=16, pady=16, font=("Segoe UI", 11), width=70, height=22)
                box.pack(fill="both", expand=True)
                box.insert("1.0", data.message)
                self.status.config(text="Draft ready for review · nothing sent")
            elif kind=="cua_done":
                result = data
                summary = f"{result.status} ({result.steps} steps, {result.elapsed_ms:.0f} ms) · {result.message}"
                if result.status == "ask" and result.message:
                    self.log("Ask", result.message, self.turn)
                self.log("Result", summary, self.turn)
                self.pointer.hide()
                self.clear()
                self._clear_request_text(reset_undo=True)
                if result.status == "ask":
                    clar = Clarification(
                        question=result.message or "What would you like me to do?",
                        original_goal=result.goal,
                        reason="cua_ask",
                    )
                    self._set_clarification(clar)
                elif result.status == "blocked" and getattr(self, "_last_risky_reason", ""):
                    risky_reason = self._last_risky_reason
                    self._last_risky_reason = ""
                    self._last_risky_action = None
                    clar = Clarification(
                        question=f"Confirm risky action: {risky_reason}?",
                        original_goal=result.goal,
                        suggested_rewrite=result.goal,
                        reason="confirm_risky",
                    )
                    self.log("Ask", clar.question, self.turn)
                    self._set_clarification(clar)
                else:
                    self.last.config(text=(result.message or result.status)[:350])
                    self.status.config(text=(result.message or f"CUA {result.status}")[:200])
                if self._tts is not None and result.status in ("ask", "done") and result.message:
                    msg_low = result.message.casefold()
                    if result.status == "ask" or not msg_low.startswith(("scrolled ", "scroll ", "stopped scrolling", "reached end of ")):
                        self._tts.speak(result.message[:180])
            elif kind=="reply":
                self.log("Result",data,self.turn)
                self.last.config(text=data[:350])
                self.clear()
                self.status.config(text=data[:200], fg=HUD_AMBER)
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
                self._clear_request_text(reset_undo=True)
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
                self.status.config(text=data[:200] or "I stopped. Please check the active window.", fg=HUD_MUTED)
            self.controls(False)
            if hasattr(self, "_refresh_placeholder"):
                self._refresh_placeholder()
            if self.hands_free and not self.stop.is_set() and not self.closing:
                if kind=="plan":
                    self.approve()
                elif getattr(self, "_pending_clarification", None) is not None:
                    self.root.title("AakashDive   /   Waiting for answer")
                elif kind=="reply" and not self.pending:
                    self.root.title("AakashDive   /   Listening")
                else:
                    if kind=="error":
                        self.last.config(text="Skipped · "+data[:120])
                    self.next_turn()
        if debug_batch and self.activity:
            if hasattr(self.activity, "add_batch"):
                self.activity.add_batch(debug_batch)
            else:
                for entry in debug_batch:
                    self.activity.add(*entry)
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
            if self.killed.is_set() or getattr(self.pointer, "following", False):
                delay_ms = 25
            elif self.working:
                delay_ms = 40
            else:
                delay_ms = 100
            self._last_poll_ms = delay_ms
            self.root.after(delay_ms, self.poll)


if __name__=="__main__":
    enable_dpi_awareness()
    root = tk.Tk()
    try:
        import sys
        mode = None
        if "--mistral-realtime" in sys.argv:
            mode = MODE_MISTRAL
        elif "--deskforge" in sys.argv:
            mode = MODE_DESKFORGE
        elif "--local-cua" in sys.argv:
            mode = MODE_LOCAL_CUA
        flags = Flags.default()
        if "--endpoint-frames" in sys.argv:
            idx = sys.argv.index("--endpoint-frames")
            if idx + 1 < len(sys.argv):
                try:
                    flags = flags.replaced(endpoint_frames=int(sys.argv[idx + 1]))
                except ValueError:
                    pass
        debug_flag = (
            ("--debug" in sys.argv)
            or os.environ.get("AAKASHDIVE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
        )
        show_bubble = "--no-bubble" not in sys.argv
        cloud_escalate = None
        if "--no-cloud-escalate" in sys.argv:
            cloud_escalate = False
        elif "--cloud-escalate" in sys.argv:
            cloud_escalate = True
        panel = Panel(
            root,
            flags=flags,
            debug=debug_flag,
            trained="--trained" in sys.argv,
            mode=mode,
            show_bubble=show_bubble,
            cloud_escalate=cloud_escalate,
        )
        try:
            resume_path = configured_resume_path(sys.argv)
            if resume_path:
                cloud_access = "--resume-cloud" in sys.argv
                panel._resume = Resume.load(resume_path, cloud=cloud_access)
                panel.resume_btn.config(text="Detach résumé · " + ("cloud allowed" if cloud_access else "local only"))
        except Exception:
            panel.status.config(text="Could not load configured résumé. Attach a readable file.")
    except RuntimeError as exc:
        from tkinter import messagebox
        messagebox.showerror("AakashDive unavailable", f"Cannot reserve Ctrl+E and F8. {exc}")
        raise SystemExit(1)
    try:
        root.mainloop()
    finally:
        panel.audio_stop.set()
        warm_stop = getattr(panel, "_cua_warm_stop", None)
        if warm_stop is not None:
            warm_stop.set()
        panel.release_cua_workers()
        wt = getattr(panel, "_cua_warm_thread", None)
        if wt is not None and wt.is_alive():
            wt.join(timeout=2.0)
        panel._release_warm_voice()
        panel._close_memory()
        panel._close_session_log()
        if panel.audio_thread:
            panel.audio_thread.join()
        panel.hotkeys.__exit__()
        panel.release_model()
