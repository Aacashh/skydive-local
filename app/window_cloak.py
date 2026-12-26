"""Win32 capture exclusion (WDA_EXCLUDEFROMCAPTURE) and role-based UI protection.

Keeps AakashDive UI windows (floating HUD, optional Debug UI, AgentCursor) invisible
to screen capture APIs (`mss`, `ImageGrab`, DXGI) while remaining visible to the user,
and tracks own-process window roles so the agent:
  - NEVER touches the floating HUD / input textbox (`role == "hud"`),
  - NEVER kills or closes the Debugger UI (`role == "debug"`), at best minimizing it.
"""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as w
import os
import sys
import threading
import time
from typing import Dict, Optional, Tuple

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2
SW_HIDE = 0
SW_MINIMIZE = 6
SW_SHOWNA = 8
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_ROUND = 2
DWMWCP_ROUNDSMALL = 3


class ProtectedUiError(RuntimeError):
    """Raised when an agent action would touch a protected AakashDive UI window."""


_REGISTRY_LOCK = threading.Lock()
_PROTECTED_WINDOWS: Dict[int, str] = {}

if sys.platform == "win32":
    from app.windows_guard import api, user

    _get_ancestor = api(user, "GetAncestor", w.HWND, w.HWND, w.UINT)
    _get_parent = api(user, "GetParent", w.HWND, w.HWND)
    _set_display_affinity = api(user, "SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD)
    _get_display_affinity = api(user, "GetWindowDisplayAffinity", w.BOOL, w.HWND, ct.POINTER(w.DWORD))
    _window_from_point = api(user, "WindowFromPoint", w.HWND, w.POINT)
    _get_window_thread_pid = api(user, "GetWindowThreadProcessId", w.DWORD, w.HWND, ct.POINTER(w.DWORD))
    _show_window_async = api(user, "ShowWindowAsync", w.BOOL, w.HWND, w.INT)
    _is_iconic = api(user, "IsIconic", w.BOOL, w.HWND)
    _is_window = api(user, "IsWindow", w.BOOL, w.HWND)
    _is_visible = api(user, "IsWindowVisible", w.BOOL, w.HWND)
    _get_window_long = api(user, "GetWindowLongW", w.LONG, w.HWND, w.INT)
    _set_window_long = api(user, "SetWindowLongW", w.LONG, w.HWND, w.INT, w.LONG)
    try:
        _dwmapi = ct.WinDLL("dwmapi", use_last_error=True)
        _dwm_set_attr = api(
            _dwmapi,
            "DwmSetWindowAttribute",
            ct.c_long,
            w.HWND,
            w.DWORD,
            ct.c_void_p,
            w.DWORD,
        )
    except Exception:
        _dwm_set_attr = None
else:  # pragma: no cover - non-Windows fallback
    _get_ancestor = None
    _get_parent = None
    _set_display_affinity = None
    _get_display_affinity = None
    _window_from_point = None
    _get_window_thread_pid = None
    _show_window_async = None
    _is_iconic = None
    _is_window = None
    _is_visible = None
    _get_window_long = None
    _set_window_long = None
    _dwm_set_attr = None


def top_level_hwnd(win) -> int:
    """Resolve the real Win32 top-level HWND for a Tk/Toplevel window."""
    if win is None:
        return 0
    try:
        if hasattr(win, "update_idletasks"):
            win.update_idletasks()
        wid = int(win.winfo_id())
    except Exception:
        return 0
    if not wid:
        return 0
    if _get_ancestor is not None:
        try:
            root = int(_get_ancestor(wid, GA_ROOT) or 0)
            if root:
                return root
        except Exception:
            pass
    if _get_parent is not None:
        try:
            parent = int(_get_parent(wid) or 0)
            if parent:
                return parent
        except Exception:
            pass
    return wid


def exclude_from_capture(hwnd: int) -> bool:
    """Exclude `hwnd` from screen capture (WDA_EXCLUDEFROMCAPTURE). Visible to user only."""
    if not hwnd or _set_display_affinity is None:
        return False
    try:
        return bool(_set_display_affinity(int(hwnd), WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def is_capture_excluded(hwnd: int) -> bool:
    """Return True iff `hwnd` currently has WDA_EXCLUDEFROMCAPTURE affinity set."""
    if not hwnd or _get_display_affinity is None:
        return False
    aff = w.DWORD(0)
    try:
        ok = bool(_get_display_affinity(int(hwnd), ct.byref(aff)))
        return ok and int(aff.value) == WDA_EXCLUDEFROMCAPTURE
    except Exception:
        return False


def apply_rounded_corners(hwnd: int, *, small: bool = False) -> bool:
    """Apply native Windows 11 DWM rounded corners (best-effort, zero CPU cost)."""
    if not hwnd or _dwm_set_attr is None:
        return False
    pref = ct.c_int(DWMWCP_ROUNDSMALL if small else DWMWCP_ROUND)
    try:
        hr = _dwm_set_attr(
            w.HWND(int(hwnd)),
            w.DWORD(DWMWA_WINDOW_CORNER_PREFERENCE),
            ct.byref(pref),
            ct.sizeof(pref),
        )
        return int(hr) == 0
    except Exception:
        return False


def register_protected_window(hwnd: int, role: str) -> None:
    """Register a top-level own-process HWND under a role ('hud', 'debug', 'cursor', 'panel')."""
    if not hwnd:
        return
    with _REGISTRY_LOCK:
        _PROTECTED_WINDOWS[int(hwnd)] = str(role)


def unregister_protected_window(hwnd: int) -> None:
    """Remove an HWND from the protected window registry."""
    if not hwnd:
        return
    with _REGISTRY_LOCK:
        _PROTECTED_WINDOWS.pop(int(hwnd), None)


def protected_hwnds(role: Optional[str] = None) -> Tuple[int, ...]:
    """Return all registered HWNDs (optionally filtered by `role`)."""
    with _REGISTRY_LOCK:
        if role is None:
            return tuple(_PROTECTED_WINDOWS.keys())
        return tuple(h for h, r in _PROTECTED_WINDOWS.items() if r == role)


def _root_hwnd(hwnd: int) -> int:
    if not hwnd:
        return 0
    if _get_ancestor is not None:
        try:
            root = int(_get_ancestor(int(hwnd), GA_ROOT) or 0)
            if root:
                return root
        except Exception:
            pass
    return int(hwnd)


def window_role(hwnd: int) -> Optional[str]:
    """Return the protected role for `hwnd` (or 'own' if it belongs to our PID, else None)."""
    if not hwnd:
        return None
    h = int(hwnd)
    root = _root_hwnd(h)
    with _REGISTRY_LOCK:
        role = _PROTECTED_WINDOWS.get(h) or _PROTECTED_WINDOWS.get(root)
    if role is not None:
        return role
    if _get_window_thread_pid is not None:
        pid = w.DWORD(0)
        try:
            _get_window_thread_pid(root, ct.byref(pid))
            if int(pid.value) == os.getpid():
                return "own"
        except Exception:
            pass
    return None


def window_at_point(px: int, py: int) -> Tuple[int, Optional[str]]:
    """Return `(root_hwnd, role)` for the window under screen point `(px, py)`."""
    if _window_from_point is None:
        return 0, None
    try:
        hit = int(_window_from_point(w.POINT(int(px), int(py))) or 0)
    except Exception:
        return 0, None
    if not hit:
        return 0, None
    root = _root_hwnd(hit)
    return root, window_role(root)


def minimize_debug_window(hwnd: int, *, wait_s: float = 0.15) -> bool:
    """Minimize a registered debug window (NEVER minimizes HUD or kills any window)."""
    if not hwnd or window_role(hwnd) != "debug":
        return False
    if _show_window_async is None:
        return False
    root = _root_hwnd(int(hwnd))
    try:
        if _is_iconic is not None and _is_iconic(root):
            return True
        ok = bool(_show_window_async(root, SW_MINIMIZE))
    except Exception:
        return False
    if not ok:
        return False
    if _is_iconic is not None and wait_s > 0:
        deadline = time.monotonic() + float(wait_s)
        while time.monotonic() < deadline:
            try:
                if _is_iconic(root):
                    return True
            except Exception:
                break
            time.sleep(0.01)
    return True


def minimize_all_debug_windows() -> int:
    """Minimize every currently visible non-minimized debug window. Returns count minimized."""
    count = 0
    for h in protected_hwnds("debug"):
        try:
            if _is_window is not None and not _is_window(h):
                unregister_protected_window(h)
                continue
            if _is_visible is not None and not _is_visible(h):
                continue
            if _is_iconic is not None and _is_iconic(h):
                continue
        except Exception:
            continue
        if minimize_debug_window(h):
            count += 1
    return count


def cloak_tk_window(
    win,
    *,
    role: str,
    rounded: bool = True,
    small_corners: bool = False,
    tool_window: bool = False,
) -> Tuple[int, bool]:
    """Register `win` under `role`, exclude it from screen capture, and keep it cloaked on <Map>."""
    hwnd = top_level_hwnd(win)
    excluded = False
    if hwnd:
        register_protected_window(hwnd, role)
        excluded = exclude_from_capture(hwnd)
        if rounded:
            apply_rounded_corners(hwnd, small=small_corners)
        if tool_window and _get_window_long is not None and _set_window_long is not None:
            try:
                style = int(_get_window_long(hwnd, GWL_EXSTYLE))
                _set_window_long(hwnd, GWL_EXSTYLE, style | WS_EX_TOOLWINDOW)
            except Exception:
                pass
    try:
        win._cloak_hwnd = hwnd
        if not getattr(win, "_cloak_bound", False):
            win._cloak_bound = True

            def _on_map(_event=None):
                cur = top_level_hwnd(win)
                prev = getattr(win, "_cloak_hwnd", 0)
                if cur and cur != prev:
                    if prev:
                        unregister_protected_window(prev)
                    win._cloak_hwnd = cur
                    register_protected_window(cur, role)
                if cur:
                    exclude_from_capture(cur)
                    if rounded:
                        apply_rounded_corners(cur, small=small_corners)

            def _on_destroy(event=None):
                if event is None or getattr(event, "widget", None) == win:
                    unregister_protected_window(getattr(win, "_cloak_hwnd", hwnd))

            win.bind("<Map>", _on_map, add="+")
            win.bind("<Destroy>", _on_destroy, add="+")
    except Exception:
        pass
    return hwnd, excluded
