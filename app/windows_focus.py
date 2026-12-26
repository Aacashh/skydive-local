"""Reliable Win32 window focus, shell-window safety, and top-level window discovery.

Shared by `windows_observer.py`, `windows_mouse.py`, `desktop_actuator.py`, and
`windows_direct.py`. Avoids hard crashes on empty-title shell surfaces (Desktop,
Taskbar, Start, Quick Settings) and bypasses Windows Foreground Lock cleanly via
`SW_RESTORE` polling, `AttachThreadInput`, and an `AllowSetForegroundWindow` +
benign `Alt`-tap fallback.
"""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as w
from dataclasses import dataclass
import os
import re
import time
from typing import List, Optional, Tuple

import psutil

from app.windows_guard import api, kernel, user
from app.windows_mouse import Input, KeyboardInput, Payload, emit

# Shell / desktop / overlay surfaces whose window titles are legitimately empty.
SHELL_WINDOW_CLASSES = frozenset({
    "WorkerW",
    "Progman",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Windows.UI.Core.CoreWindow",
    "XamlExplorerHostIslandWindow",
})

SW_RESTORE = 9
SW_MINIMIZE = 6
GW_HWNDNEXT = 2
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_CLOAKED = 14
ASFW_ANY = 0xFFFFFFFF
VK_MENU = 0x12
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

_APP_ALIASES = {
    "chrome": "google chrome",
    "edge": "microsoft edge",
    "explorer": "file explorer",
    "note pad": "notepad",
    "brave browser": "brave",
    "what's up": "whatsapp",
    "whats up": "whatsapp",
    "whats app": "whatsapp",
    "what's app": "whatsapp",
    "windows settings": "settings",
    "system settings": "settings",
    "ms paint": "paint",
    "mspaint": "paint",
    "windows paint": "paint",
    "paint app": "paint",
    "microsoft paint": "paint",
}

is_window = api(user, "IsWindow", w.BOOL, w.HWND)
is_visible = api(user, "IsWindowVisible", w.BOOL, w.HWND)
is_iconic = api(user, "IsIconic", w.BOOL, w.HWND)
get_foreground = api(user, "GetForegroundWindow", w.HWND)
set_foreground = api(user, "SetForegroundWindow", w.BOOL, w.HWND)
bring_to_top = api(user, "BringWindowToTop", w.BOOL, w.HWND)
set_active = api(user, "SetActiveWindow", w.HWND, w.HWND)
show_window = api(user, "ShowWindow", w.BOOL, w.HWND, w.INT)
get_top_window = api(user, "GetTopWindow", w.HWND, w.HWND)
get_window = api(user, "GetWindow", w.HWND, w.HWND, w.UINT)
get_window_long = api(user, "GetWindowLongW", w.LONG, w.HWND, w.INT)
get_window_text = api(user, "GetWindowTextW", ct.c_int, w.HWND, w.LPWSTR, ct.c_int)
get_class_name = api(user, "GetClassNameW", ct.c_int, w.HWND, w.LPWSTR, ct.c_int)
get_window_rect = api(user, "GetWindowRect", w.BOOL, w.HWND, ct.POINTER(w.RECT))
get_window_thread_pid = api(user, "GetWindowThreadProcessId", w.DWORD, w.HWND, ct.POINTER(w.DWORD))
attach_thread_input = api(user, "AttachThreadInput", w.BOOL, w.DWORD, w.DWORD, w.BOOL)
allow_set_foreground = api(user, "AllowSetForegroundWindow", w.BOOL, w.DWORD)
get_current_thread_id = api(kernel, "GetCurrentThreadId", w.DWORD)


try:
    _dwmapi = ct.WinDLL("dwmapi", use_last_error=True)
    _dwm_get_attr = api(
        _dwmapi,
        "DwmGetWindowAttribute",
        ct.c_long,
        w.HWND,
        w.DWORD,
        ct.c_void_p,
        w.DWORD,
    )
except Exception:  # pragma: no cover - defensive on unusual hosts
    _dwm_get_attr = None


@dataclass(frozen=True)
class WindowSummary:
    """Compact descriptor for a top-level desktop window."""

    hwnd: int
    exe: str
    title: str
    state: str  # "focused" | "visible" | "minimized"


def _read_class_name(hwnd: int) -> str:
    if not hwnd:
        return ""
    buf = ct.create_unicode_buffer(256)
    try:
        length = get_class_name(hwnd, buf, 256)
        return buf.value if length > 0 else ""
    except Exception:
        return ""


def _is_cloaked(hwnd: int) -> bool:
    if _dwm_get_attr is None or not hwnd:
        return False
    cloaked = w.DWORD(0)
    try:
        hr = _dwm_get_attr(hwnd, DWMWA_CLOAKED, ct.byref(cloaked), ct.sizeof(cloaked))
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _exe_for_pid(pid: int) -> str:
    if pid <= 0:
        return ""
    try:
        name = psutil.Process(pid).name().lower()
    except (psutil.Error, OSError):
        return ""
    return "whatsapp.exe" if name == "whatsapp.root.exe" else name


def _normalize_app_name(name: str) -> str:
    cleaned = re.sub(r"^(?:the|my|a)\s+", "", name.strip().casefold()).replace("’", "'")
    cleaned = cleaned.removesuffix(".exe").strip()
    return _APP_ALIASES.get(cleaned, cleaned)


def _tap_alt() -> None:
    """Send a benign VK_MENU down/up tap to satisfy Windows foreground-lock heuristics."""
    # Reuse the mouse binding because ctypes caches user32.SendInput and its argtypes.
    emit(
        Input(INPUT_KEYBOARD, Payload(key=KeyboardInput(key=VK_MENU))),
        Input(INPUT_KEYBOARD, Payload(key=KeyboardInput(key=VK_MENU, flags=KEYEVENTF_KEYUP))),
    )


def is_shell_window(hwnd: int, class_name: str = "") -> bool:
    """Return True for Desktop, Taskbar, Start, Quick Settings, and shell core surfaces."""
    cls = class_name or _read_class_name(hwnd)
    return cls in SHELL_WINDOW_CLASSES


def safe_identity(hwnd: int) -> Tuple[int, str, Tuple[int, int, int, int], str]:
    """Read `(pid, title, rect, class_name)` without failing on empty window titles.

    Raises `RuntimeError` only when the window handle is invalid/destroyed or
    process/rect queries fail.
    """
    if not hwnd or not is_window(hwnd):
        raise RuntimeError("The target window disappeared.")
    pid = w.DWORD(0)
    rect = w.RECT()
    if not (get_window_thread_pid(hwnd, ct.byref(pid)) and get_window_rect(hwnd, ct.byref(rect))):
        raise RuntimeError("The target window disappeared.")
    text = ct.create_unicode_buffer(512)
    title_len = get_window_text(hwnd, text, 512)
    title = text.value.lstrip("*• ") if title_len > 0 else ""
    cls = _read_class_name(hwnd)
    return int(pid.value), title, (rect.left, rect.top, rect.right, rect.bottom), cls


def focus_window(hwnd: int, stop, *, timeout_s: float = 1.0) -> bool:
    """Reliably restore and focus `hwnd`, bypassing Windows Foreground Lock safely.

    Never focuses our own process's windows. Returns True iff `GetForegroundWindow() == hwnd`.
    """
    if not hwnd or not is_window(hwnd):
        return False
    if stop is not None and stop.is_set():
        return False

    pid = w.DWORD(0)
    target_tid = int(get_window_thread_pid(hwnd, ct.byref(pid)) or 0)
    if pid.value == 0 or int(pid.value) == os.getpid():
        return False

    # Restore minimized windows and wait briefly for !IsIconic before activation.
    if is_iconic(hwnd):
        show_window(hwnd, SW_RESTORE)
        restore_deadline = time.monotonic() + 0.35
        while is_iconic(hwnd) and time.monotonic() < restore_deadline:
            if stop is not None and stop.is_set():
                return False
            if stop is not None:
                if stop.wait(0.025):
                    return False
            else:
                time.sleep(0.025)

    if int(get_foreground() or 0) == int(hwnd):
        return True

    # Fast path.
    set_foreground(hwnd)
    if int(get_foreground() or 0) == int(hwnd):
        return True

    if stop is not None and stop.is_set():
        return False

    # Fallback 1: AttachThreadInput + BringWindowToTop + SetForegroundWindow + SetActiveWindow.
    fore = int(get_foreground() or 0)
    fore_tid = int(get_window_thread_pid(fore, None) or 0) if fore else 0
    cur_tid = int(get_current_thread_id() or 0)
    attached: List[int] = []
    try:
        for tid in (fore_tid, target_tid):
            if cur_tid and tid and tid != cur_tid and tid not in attached:
                if attach_thread_input(cur_tid, tid, True):
                    attached.append(tid)
        bring_to_top(hwnd)
        set_foreground(hwnd)
        set_active(hwnd)
    finally:
        for tid in attached:
            try:
                attach_thread_input(cur_tid, tid, False)
            except Exception:
                pass

    if int(get_foreground() or 0) == int(hwnd):
        return True

    if stop is not None and stop.is_set():
        return False

    # Fallback 2: AllowSetForegroundWindow(ASFW_ANY) + benign Alt tap + SetForegroundWindow.
    try:
        allow_set_foreground(ASFW_ANY)
    except Exception:
        pass
    try:
        _tap_alt()
    except Exception:
        pass
    set_foreground(hwnd)

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if int(get_foreground() or 0) == int(hwnd):
            return True
        if (stop is not None and stop.is_set()) or time.monotonic() >= deadline:
            return int(get_foreground() or 0) == int(hwnd)
        if stop is not None:
            if stop.wait(0.05):
                return False
        else:
            time.sleep(0.05)


def list_top_windows(
    exclude_pid: Optional[int] = None,
    max_items: int = 8,
) -> Tuple[WindowSummary, ...]:
    """Enumerate visible and minimized top-level app windows excluding cloaked/tool/self."""
    skip_pid = os.getpid() if exclude_pid is None else int(exclude_pid)
    limit = max(1, int(max_items))
    fore = int(get_foreground() or 0)
    hwnd = get_top_window(None)
    seen = set()
    items: List[WindowSummary] = []

    while hwnd and hwnd not in seen and len(seen) < 250:
        hwnd_int = int(hwnd)
        seen.add(hwnd_int)
        hwnd = get_window(hwnd, GW_HWNDNEXT)

        if not is_visible(hwnd_int):
            continue
        if get_window(hwnd_int, GW_OWNER):
            continue
        ex_style = int(get_window_long(hwnd_int, GWL_EXSTYLE) or 0)
        if ex_style & WS_EX_TOOLWINDOW:
            continue
        if _is_cloaked(hwnd_int):
            continue
        # Skip excluded PID (default: our own process) BEFORE GetWindowTextW to avoid
        # cross-thread WM_GETTEXT deadlocks on visible Tk windows.
        pid_val = w.DWORD(0)
        get_window_thread_pid(hwnd_int, ct.byref(pid_val))
        if int(pid_val.value) == 0 or int(pid_val.value) == skip_pid:
            continue
        try:
            pid, title, rect, cls = safe_identity(hwnd_int)
        except RuntimeError:
            continue
        if pid == 0 or pid == skip_pid:
            continue
        if is_shell_window(hwnd_int, cls):
            continue
        minimized = bool(is_iconic(hwnd_int))
        if not minimized and (rect[2] - rect[0] < 40 or rect[3] - rect[1] < 40):
            continue
        if not title and not minimized:
            # Skip untitled background helper surfaces.
            continue
        state = "focused" if hwnd_int == fore else ("minimized" if minimized else "visible")
        exe = _exe_for_pid(pid)
        items.append(WindowSummary(hwnd=hwnd_int, exe=exe, title=title, state=state))

    items.sort(key=lambda s: 0 if s.state == "focused" else (1 if s.state == "visible" else 2))
    return tuple(items[:limit])


_BROWSER_EXE_STEMS = frozenset({"brave", "chrome", "msedge", "firefox", "vivaldi", "opera"})


def find_app_windows(
    exe_or_name: str,
    *,
    exclude_pid: Optional[int] = None,
    max_tier: int = 2,
) -> List[WindowSummary]:
    """Find matching top-level windows ranked by `(match_tier, state)`.

    Tier 0: executable stem matches query/alias hint.
    Tier 1: exact window title match (handles Win11 UWP apps under ApplicationFrameHost.exe).
    Tier 2: word-boundary title match (never raw substring).
    For known non-browser apps, browser windows are excluded from title-only matches
    so e.g. `"Settings - Brave"` never beats Windows Settings or receives `WM_CLOSE`.
    """
    query = _normalize_app_name(exe_or_name)
    if not query:
        return []
    # Map common app names to expected exe stems where title alone may not match.
    exe_hints = {
        "google chrome": "chrome",
        "microsoft edge": "msedge",
        "file explorer": "explorer",
        "brave": "brave",
        "firefox": "firefox",
        "mozilla firefox": "firefox",
        "vivaldi": "vivaldi",
        "opera": "opera",
        "notepad": "notepad",
        "whatsapp": "whatsapp",
        "paint": "mspaint",
        "settings": "systemsettings",
        "calculator": "calculatorapp",
        "chatgpt": "chatgpt",
    }
    hint = exe_hints.get(query, query)
    non_browser_known = query in exe_hints and hint not in _BROWSER_EXE_STEMS
    pattern = re.compile(r"\b" + re.escape(query) + r"\b", re.IGNORECASE)
    ranked: List[Tuple[int, int, WindowSummary]] = []

    for win in list_top_windows(exclude_pid=exclude_pid, max_items=64):
        exe_stem = win.exe.removesuffix(".exe").casefold()
        title_cf = win.title.casefold()
        tier: Optional[int] = None
        if exe_stem in (hint, query):
            tier = 0
        elif non_browser_known and exe_stem in _BROWSER_EXE_STEMS:
            # Never let a browser tab titled "Settings - Brave" masquerade as a native app.
            continue
        elif title_cf == query:
            tier = 1
        elif pattern.search(title_cf):
            tier = 2
        if tier is None or tier > max_tier:
            continue
        state_rank = 0 if win.state == "focused" else (1 if win.state == "visible" else 2)
        ranked.append((tier, state_rank, win))

    ranked.sort(key=lambda item: (item[0], item[1]))
    return [win for _t, _s, win in ranked]


def focus_or_launch_app(
    app_name: str,
    stop,
    *,
    launch_timeout_s: float = 2.5,
) -> Tuple[int, str, bool]:
    """Focus an existing matching window (restoring if minimized), else launch the app.

    Returns `(hwnd, resolved_name, launched)`.
    """
    if stop is not None and stop.is_set():
        raise RuntimeError("Stopped.")

    existing = find_app_windows(app_name)
    if existing:
        target = existing[0]
        focus_window(target.hwnd, stop)
        if stop is not None and stop.is_set():
            raise RuntimeError("Stopped.")
        resolved = target.title or target.exe or app_name
        return target.hwnd, resolved, False

    from app.windows_direct import app_id

    resolved_name, ident = app_id(app_name)
    if stop is not None and stop.is_set():
        raise RuntimeError("Stopped.")
    os.startfile("shell:AppsFolder\\" + ident)

    deadline = time.monotonic() + max(0.0, float(launch_timeout_s))
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            raise RuntimeError("Stopped.")
        found = find_app_windows(resolved_name) or find_app_windows(app_name)
        if found:
            target = found[0]
            if int(get_foreground() or 0) != target.hwnd:
                focus_window(target.hwnd, stop)
            return target.hwnd, resolved_name, True
        if stop is not None:
            if stop.wait(0.05):
                raise RuntimeError("Stopped.")
        else:
            time.sleep(0.05)

    return 0, resolved_name, True
