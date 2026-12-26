"""Independent minimalistic visual pointer, optional 5-word action bubble, and drawing surface."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import font as tkfont
from ctypes import wintypes as w
from urllib.parse import urlsplit
from PIL import Image, ImageDraw

from app.drawing import trace
from app.windows_mouse import cursor, metric
from app.windows_guard import user, api
from app.window_cloak import (
    exclude_from_capture,
    register_protected_window,
    top_level_hwnd,
    unregister_protected_window,
)

position = api(user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, w.INT, w.INT, w.INT, w.INT, w.UINT)
get_style = api(user, "GetWindowLongW", w.LONG, w.HWND, w.INT)
set_style = api(user, "SetWindowLongW", w.LONG, w.HWND, w.INT, w.LONG)
get_parent = api(user, "GetParent", w.HWND, w.HWND)
COLORS = {"Indigo": "#3d49cb", "Rose": "#ed6990", "Turquoise": "#00a5d4"}

_APP_SHORT_NAMES = {
    "brave.exe": "Brave",
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "firefox.exe": "Firefox",
    "vivaldi.exe": "Vivaldi",
    "opera.exe": "Opera",
    "notepad.exe": "Notepad",
    "mspaint.exe": "Paint",
    "whatsapp.exe": "WhatsApp",
    "explorer.exe": "Explorer",
    "systemsettings.exe": "Settings",
    "calculatorapp.exe": "Calculator",
    "code.exe": "VS Code",
}

_FRIENDLY_KEYS = {
    "return": "Pressing Enter",
    "enter": "Pressing Enter",
    "escape": "Pressing Escape",
    "esc": "Pressing Escape",
    "tab": "Pressing Tab",
    "backspace": "Deleting text",
    "bs": "Deleting text",
    "delete": "Deleting item",
    "del": "Deleting item",
    "space": "Pressing Space",
    "ctrl+l": "Focusing address bar",
    "ctrl+t": "Opening new tab",
    "ctrl+w": "Closing tab",
    "ctrl+r": "Refreshing page",
    "f5": "Refreshing page",
    "ctrl+c": "Copying",
    "ctrl+v": "Pasting",
    "ctrl+a": "Selecting all",
    "ctrl+z": "Undoing",
    "ctrl+f": "Opening find",
    "ctrl+s": "Saving file",
}

_ROLE_LABELS = {
    "button": "button",
    "field": "field",
    "link": "link",
    "tab": "tab",
    "menu": "menu",
    "combo": "dropdown",
    "checkbox": "checkbox",
    "radio": "option",
    "item": "item",
    "slider": "slider",
}


def clamp_bubble_text(text: str, max_words: int = 5, max_chars: int = 34) -> str:
    """Clamp bubble status text to at most `max_words` words and `max_chars` characters."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""
    words = cleaned.split(" ")[: max(1, int(max_words))]
    clipped = " ".join(words)
    if len(clipped) > max_chars:
        clipped = clipped[: max(1, max_chars - 1)].rstrip() + "…"
    return clipped


def _short_app_name(app_exe: str, window_title: str = "") -> str:
    exe = (app_exe or "").strip().lower()
    if not exe or exe in ("desktop", "unknown"):
        return ""
    if exe in _APP_SHORT_NAMES:
        return _APP_SHORT_NAMES[exe]
    if exe == "applicationframehost.exe":
        first = (window_title or "").strip().split(" - ")[0].strip()
        return clamp_bubble_text(first, max_words=2, max_chars=16) if first else "app"
    stem = exe.removesuffix(".exe").replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else ""


def format_cursor_label(action, obs=None, node=None) -> str:
    """Deterministically build a <=5-word human label for an AgentAction (zero LLM cost)."""
    if action is None:
        return ""
    op = (getattr(action, "op", "") or "").strip().lower()
    if not op or op == "done":
        return ""

    if node is None and obs is not None and getattr(action, "target_id", None) is not None:
        tid = action.target_id
        for cand in getattr(obs, "nodes", ()) or ():
            if getattr(cand, "id", None) == tid:
                node = cand
                break

    node_states = {str(s).lower() for s in (getattr(node, "states", ()) or ())} if node is not None else set()
    is_pwd = "password" in node_states or (
        obs is not None and "password" in str(getattr(obs, "focused_control", "") or "").lower()
    )

    target_name = ""
    if node is not None and not is_pwd:
        raw_name = " ".join(str(getattr(node, "name", "") or "").split())
        if raw_name:
            target_name = clamp_bubble_text(raw_name, max_words=3, max_chars=20)
        else:
            role = str(getattr(node, "role", "") or "").lower()
            target_name = _ROLE_LABELS.get(role, "")

    app_short = _short_app_name(
        getattr(obs, "app_exe", "") if obs is not None else "",
        getattr(obs, "window_title", "") if obs is not None else "",
    )

    if op == "click":
        label = f"Clicking {target_name}" if target_name else (f"Clicking in {app_short}" if app_short else "Clicking")
    elif op == "double":
        label = f"Double clicking {target_name}" if target_name else "Double clicking"
    elif op == "triple":
        label = f"Selecting {target_name}" if target_name else "Triple clicking"
    elif op == "right":
        label = f"Right clicking {target_name}" if target_name else "Opening menu"
    elif op == "middle":
        label = f"Middle clicking {target_name}" if target_name else "Middle clicking"
    elif op == "move":
        label = f"Moving to {target_name}" if target_name else "Moving pointer"
    elif op == "drag":
        label = f"Dragging in {app_short}" if app_short else "Dragging"
    elif op == "scroll":
        label = "Scrolling up" if (getattr(action, "dy", 0) or 0) > 0 else "Scrolling down"
    elif op == "hscroll":
        label = "Scrolling right" if (getattr(action, "dy", 0) or 0) > 0 else "Scrolling left"
    elif op == "type":
        if is_pwd:
            label = "Typing sensitive text"
        else:
            raw_text = " ".join(str(getattr(action, "text", "") or "").split())
            label = f"Typing {raw_text}" if raw_text else "Typing text"
    elif op == "key":
        combo = "+".join(p.strip().lower() for p in str(getattr(action, "keys", "") or "").split("+") if p.strip())
        label = _FRIENDLY_KEYS.get(combo, f"Pressing {combo}" if combo else "Pressing key")
    elif op == "open":
        app_txt = " ".join(str(getattr(action, "text", "") or "").split())
        label = f"Opening {app_txt}" if app_txt else "Opening app"
    elif op == "url":
        raw_url = str(getattr(action, "text", "") or "").strip()
        host = (urlsplit(raw_url if "://" in raw_url else "https://" + raw_url).hostname or raw_url).removeprefix("www.")
        label = f"Opening {host}" if host else "Opening link"
    elif op == "wait":
        label = "Waiting for page"
    elif op == "ask":
        label = "Need your input"
    else:
        label = op.replace("_", " ").capitalize()

    return clamp_bubble_text(label, max_words=5)


def render_image(strokes, pointer, stop, deadline):
    img = Image.new("RGB", (640, 400), "white")
    pen = ImageDraw.Draw(img)
    pointer("board", None)
    try:
        for _, name, points in strokes:
            color = COLORS.get(name, name)
            previous = None
            for pt in trace([list(p) for p in points], spacing=7):
                if stop.wait(.012) or time.monotonic() >= deadline:
                    raise RuntimeError("Drawing stopped.")
                if previous is not None:
                    segment = (*previous, *pt)
                    pen.line(segment, fill=color, width=2)
                    pointer("ink", (segment, color))
                previous = pt
        if stop.wait(.35):
            raise RuntimeError("Drawing stopped.")
        return img
    finally:
        pointer("hide", None)


class AgentCursor:
    # Safe class defaults so tests using `object.__new__(AgentCursor)` work cleanly.
    show_bubble = True
    status_text = ""
    capture_excluded = False
    following = False
    layout = None
    board = None
    tip = None
    _last_pos = None
    _last_cursor_xy = None
    _draw_key = None
    _metrics_cache = None
    _win_size = (86, 46)
    _measure_font = None
    _measure_cache = {}

    def __init__(self, root, *, show_bubble: bool = True):
        self.root = root
        self.board = None
        self.show_bubble = bool(show_bubble)
        self.status_text = ""
        self.following = False
        self.layout = None
        self._last_pos = None
        self._last_cursor_xy = None
        self._draw_key = None
        self._metrics_cache = None
        self._win_size = (86, 46)
        self._measure_cache = {}
        try:
            self._measure_font = tkfont.Font(root=root, family="Segoe UI", size=9)
        except Exception:
            self._measure_font = None

        self.tip = tk.Toplevel(root)
        self.tip.overrideredirect(True)
        self.tip.geometry("86x46+32000+32000")
        self.tip.attributes("-transparentcolor", "#ff00ff")
        c = tk.Canvas(self.tip, bg="#ff00ff", highlightthickness=0)
        c.pack(fill="both", expand=True)
        self.overlay = c
        self.tip.update_idletasks()
        self.hwnd = top_level_hwnd(self.tip) or get_parent(self.tip.winfo_id())
        # Layered, transparent to mouse events, tool window, never activate.
        set_style(self.hwnd, -20, get_style(self.hwnd, -20) | 0x080800a0)
        self.capture_excluded = exclude_from_capture(self.hwnd)
        register_protected_window(self.hwnd, "cursor")
        self.tip.bind(
            "<Destroy>",
            lambda e: unregister_protected_window(self.hwnd) if e.widget == self.tip else None,
            add="+",
        )
        self.hide()

    @staticmethod
    def arrow(canvas, x, y, left=False, above=False, text="", show_bubble=True, pill_w=0):
        canvas.delete("agent")
        dark, mint, ink = "#0e1621", "#3ee6b8", "#eef5fc"
        dx, dy = (-1 if left else 1), (-1 if above else 1)
        # Minimalistic 4-vertex geometric pointer chevron.
        points = (x, y, x + 5 * dx, y + 17 * dy, x + 9 * dx, y + 11 * dy, x + 16 * dx, y + 7 * dy)
        canvas.create_polygon(*points, fill=dark, outline="#070c12", width=3,
                              joinstyle="round", tags="agent")
        canvas.create_polygon(*points, fill=dark, outline=mint, width=1.5,
                              joinstyle="round", tags="agent")
        canvas.create_oval(x + 7 * dx - 1, y + 9 * dy - 1, x + 7 * dx + 2, y + 9 * dy + 2,
                           fill=mint, outline="", tags="agent")

        if show_bubble and text:
            pw = pill_w or min(232, max(54, len(text) * 7 + 26))
            ph = 24
            bx = (x - 14 - pw) if left else (x + 15)
            by = (y - 26) if above else (y + 12)
            # Crisp chamfered pill (clean edges against -transparentcolor colorkey).
            c = 4
            pill_pts = (
                bx + c, by,
                bx + pw - c, by,
                bx + pw, by + c,
                bx + pw, by + ph - c,
                bx + pw - c, by + ph,
                bx + c, by + ph,
                bx, by + ph - c,
                bx, by + c,
            )
            canvas.create_polygon(*pill_pts, fill=dark, outline=mint, width=1, tags="agent")
            canvas.create_oval(bx + 8, by + 10, bx + 13, by + 15, fill=mint, outline="", tags="agent")
            canvas.create_text(bx + 19, by + 12, text=text, anchor="w",
                               font=("Segoe UI", 9), fill=ink, tags="agent")

    def _measure_pill_width(self, text: str) -> int:
        cache = self._measure_cache
        cached = cache.get(text)
        if cached is not None:
            return cached
        width = 0
        font = self._measure_font
        if font is not None:
            try:
                width = int(font.measure(text))
            except Exception:
                width = 0
        if width <= 0:
            width = len(text) * 7
        pill_w = min(232, max(54, width + 26))
        if len(cache) >= 128:
            cache.clear()
        cache[text] = pill_w
        return pill_w

    def _desktop_metrics(self):
        now = time.monotonic()
        cached = self._metrics_cache
        if cached is not None and (now - cached[0]) < 0.5:
            return cached[1]
        gap = max(32, metric(13) or 0) + 8  # SM_CXCURSOR plus outline clearance
        vx = metric(76) or 0
        vy = metric(77) or 0
        vw = metric(78) or 1920
        vh = metric(79) or 1080
        vals = (gap, vx, vy, vw, vh)
        self._metrics_cache = (now, vals)
        return vals

    def place(self, x, y, *, force: bool = False):
        gap, vx, vy, vw, vh = self._desktop_metrics()
        show_b = bool(self.show_bubble and self.status_text)
        pill_w = self._measure_pill_width(self.status_text) if show_b else 0
        win_w = max(86, pill_w + 38) if show_b else 86
        win_h = 46

        left = (x + gap + win_w - 14) >= (vx + vw)
        above = (y + 39) >= (vy + vh)
        ox = (win_w - 14) if left else 14
        oy = 32 if above else 10

        # Preserve exact 3-tuple layout contract for tests & callers.
        self.layout = (self.following, left, above)
        draw_key = (left, above, show_b, self.status_text, win_w)
        if draw_key != self._draw_key:
            self.arrow(
                self.overlay,
                ox,
                oy,
                left=left,
                above=above,
                text=self.status_text,
                show_bubble=show_b,
                pill_w=pill_w,
            )
            self._draw_key = draw_key

        wx = x - ox + (-gap if left else gap)
        wy = y - oy
        pos_key = (wx, wy, win_w, win_h)
        if force or pos_key != self._last_pos:
            position(self.hwnd, -1, wx, wy, win_w, win_h, 0x50)
            self._last_pos = pos_key
            self._win_size = (win_w, win_h)

    def refresh(self):
        if self.following:
            try:
                pos = cursor()
                if pos != self._last_cursor_xy or self._last_pos is None:
                    self._last_cursor_xy = pos
                    self.place(*pos)
            except RuntimeError:
                # Unavailable on a secure desktop. Never leave a stale marker.
                self.hide()

    def hide(self):
        self.following = False
        self.status_text = ""
        self._last_pos = None
        self._last_cursor_xy = None
        self._metrics_cache = None
        self._draw_key = None
        position(self.hwnd, -1, 0, 0, 0, 0, 0x93)
        if self.board:
            self.board.destroy()
            self.board = None

    def update(self, kind, data):
        if kind == "follow":
            self.following = True
            if isinstance(data, str) and data:
                self.status_text = clamp_bubble_text(data)
            self._last_cursor_xy = None
        elif kind == "aim":
            self.following = False
            if isinstance(data, (tuple, list)) and len(data) >= 3:
                x, y, label = data[0], data[1], data[2]
                if label:
                    self.status_text = clamp_bubble_text(label)
            else:
                x, y = data
            self._last_cursor_xy = (x, y)
            self.place(x, y, force=True)
        elif kind == "status":
            self.status_text = clamp_bubble_text(data or "")
            if self._last_cursor_xy is not None and self._last_pos is not None:
                self.place(*self._last_cursor_xy, force=True)
        elif kind == "bubble":
            self.show_bubble = bool(data)
            if self._last_cursor_xy is not None and self._last_pos is not None:
                self.place(*self._last_cursor_xy, force=True)
        elif kind == "board":
            self.board = tk.Toplevel(self.root)
            self.board.title("AakashDive    /    Drawing for Paint")
            self.board.attributes("-topmost", True)
            self.board.protocol("WM_DELETE_WINDOW", lambda: self.root.event_generate("<Escape>"))
            self.canvas = tk.Canvas(self.board, width=640, height=400, bg="white", highlightthickness=0)
            self.canvas.pack()
        elif kind == "ink" and self.board:
            segment, color = data
            self.canvas.create_line(*segment, fill=color, width=2)
            x, y = segment[-2:]
            self.arrow(self.canvas, x, y, left=x > 568, above=y > 361, show_bubble=False)
        elif kind == "hide":
            self.hide()
