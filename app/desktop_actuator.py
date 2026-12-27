"""Guarded, DPI-accurate real-time Windows actuator for RIL v1 actions.

Wraps `windows_mouse.py`, `windows_observer.py`, `windows_direct.py`, and
`agent_cursor.py` behind a single safety gate:
  - Immediate cancellation via `stop: threading.Event` (Ctrl+E / F8 / barge-in)
  - Risk gate via `cua_protocol.is_risky_action` (blocks destructive/send/pay/password
    actions unless explicitly confirmed by an injected confirmation callback)
  - User-takeover protection via `windows_mouse.Mouse(..., cursor_tolerance_px=5)`
  - DPI-accurate grounding for both `@id` UIA anchors and normalized `[0..1000]` coords
  - Fast batched Unicode typing (`Mouse.type_text`), `open`/`url` OS shortcuts
  - Early-exit post-action settle verification (frame diff + focus change) -> `StepReceipt`
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import inspect
import io
import os
import threading
import time
from typing import Callable, Optional, Protocol, Tuple

import numpy as np

from cua_protocol import (
    AgentAction,
    AgentObservation,
    MAX_WAIT_MS,
    MIN_WAIT_MS,
    StepReceipt,
    UiNode,
    is_risky_action,
    norm_to_screen,
)
from app.agent_cursor import format_cursor_label
from app.clipboard_util import (
    get_clipboard_sequence,
    read_clipboard_text,
    sanitize_clipboard_preview,
)
from app.window_cloak import ProtectedUiError, minimize_debug_window, window_at_point

DEFAULT_CURSOR_TOLERANCE_PX = 5
DEFAULT_SETTLE_TIMEOUT_S = 0.55
DEFAULT_OPEN_SETTLE_TIMEOUT_S = 2.0
DEFAULT_SETTLE_POLL_S = 0.06
DEFAULT_CURSOR_HIDE_SETTLE_S = 0.015
DEFAULT_GLOBAL_DELTA_PCT = 1.2
DEFAULT_ROI_DELTA_PCT = 4.5
DEFAULT_PIXEL_DIFF_THRESHOLD = 15
DEFAULT_ROI_SIZE_PX = 160
DEFAULT_CURSOR_MASK_PX = 28
DEFAULT_PHASH_GLOBAL_HAMMING = 4
DEFAULT_PHASH_ROI_HAMMING = 2
DEFAULT_PIXEL_CHANGE_THRESHOLD = DEFAULT_GLOBAL_DELTA_PCT

# Win32 virtual key codes for RIL v1 `key!combo` (includes PyAutoGUI aliases).
_VK_MAP = {
    "backspace": 0x08,
    "bs": 0x08,
    "tab": 0x09,
    "clear": 0x0C,
    "return": 0x0D,
    "enter": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "menu": 0x12,
    "option": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "page_up": 0x21,
    "pgup": 0x21,
    "prior": 0x21,
    "pagedown": 0x22,
    "page_down": 0x22,
    "pgdn": 0x22,
    "next": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "printscreen": 0x2C,
    "prtsc": 0x2C,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "windows": 0x5B,
    "lwin": 0x5B,
    "winleft": 0x5B,
    "super": 0x5B,
    "super_l": 0x5B,
    "command": 0x5B,
    "meta": 0x5B,
    "meta_l": 0x5B,
    "rwin": 0x5C,
    "winright": 0x5C,
    "super_r": 0x5C,
    "meta_r": 0x5C,
    "apps": 0x5D,
    "multiply": 0x6A,
    "add": 0x6B,
    "subtract": 0x6D,
    "decimal": 0x6E,
    "divide": 0x6F,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    # f8 (0x77) intentionally excluded — reserved for AakashDive emergency pause.
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    "numlock": 0x90,
    "scrolllock": 0x91,
    "semicolon": 0xBA,
    ";": 0xBA,
    "minus": 0xBD,
    "-": 0xBD,
    "plus": 0xBB,
    "equal": 0xBB,
    "=": 0xBB,
    "comma": 0xBC,
    ",": 0xBC,
    "period": 0xBE,
    ".": 0xBE,
    "slash": 0xBF,
    "/": 0xBF,
    "grave": 0xC0,
    "`": 0xC0,
    "bracketleft": 0xDB,
    "[": 0xDB,
    "backslash": 0xDC,
    "\\": 0xDC,
    "bracketright": 0xDD,
    "]": 0xDD,
    "quote": 0xDE,
    "'": 0xDE,
}

_MOD_VKS = frozenset({0x10, 0x11, 0x12, 0x5B, 0x5C})


def _norm_float_to_screen(fx: float, fy: float, frame) -> Tuple[int, int]:
    left, top, right, bottom = frame.monitor_rect
    w = max(1, right - left)
    h = max(1, bottom - top)
    cx = max(0.0, min(1.0, float(fx)))
    cy = max(0.0, min(1.0, float(fy)))
    return int(left + round(cx * (w - 1))), int(top + round(cy * (h - 1)))


def phash_hamming(h1: str, h2: str) -> int:
    """Bitwise Hamming distance between two hex dHashes (0 when missing/invalid)."""
    if not h1 or not h2:
        return 0
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except (TypeError, ValueError):
        return 0


def _decode_frame_image(frame: object):
    """Best-effort decode of a ScreenFrame's base64 JPEG into an RGB PIL Image."""
    jpeg_b64 = getattr(frame, "jpeg_b64", "")
    if not jpeg_b64 or len(jpeg_b64) < 32:
        return None
    try:
        from PIL import Image

        return Image.open(io.BytesIO(base64.b64decode(jpeg_b64))).convert("RGB")
    except Exception:
        return None


def compute_global_delta_pct(
    before_img,
    after_img,
    *,
    threshold: int = DEFAULT_PIXEL_DIFF_THRESHOLD,
) -> float:
    """Percentage [0..100] of 128x72 grayscale pixels differing by more than `threshold`."""
    if before_img is None or after_img is None:
        return 0.0
    try:
        import numpy as np
        from PIL import Image

        a = np.asarray(before_img.convert("L").resize((128, 72), Image.Resampling.BILINEAR), dtype=np.int16)
        b = np.asarray(after_img.convert("L").resize((128, 72), Image.Resampling.BILINEAR), dtype=np.int16)
        return round(float(np.mean(np.abs(a - b) > threshold) * 100.0), 2)
    except Exception:
        return 0.0


def compute_roi_delta_pct(
    before_img,
    after_img,
    px: int,
    py: int,
    monitor_rect: Tuple[int, int, int, int],
    *,
    roi_size: int = DEFAULT_ROI_SIZE_PX,
    mask_size: int = DEFAULT_CURSOR_MASK_PX,
    threshold: int = DEFAULT_PIXEL_DIFF_THRESHOLD,
) -> float:
    """Percentage [0..100] of changed pixels in a 160x160 ROI excluding the 28x28 cursor center."""
    if before_img is None or after_img is None:
        return 0.0
    try:
        import numpy as np

        left, top, right, bottom = monitor_rect
        mon_w = max(1, right - left)
        mon_h = max(1, bottom - top)
        w, h = before_img.size
        if after_img.size != (w, h):
            from PIL import Image

            after_img = after_img.resize((w, h), Image.Resampling.BILINEAR)
        cx = int(round((px - left) * (w - 1) / max(1, mon_w - 1)))
        cy = int(round((py - top) * (h - 1) / max(1, mon_h - 1)))
        half_roi_x = max(8, int(round(roi_size * w / mon_w / 2.0)))
        half_roi_y = max(8, int(round(roi_size * h / mon_h / 2.0)))
        half_mask_x = max(0, int(round(mask_size * w / mon_w / 2.0)))
        half_mask_y = max(0, int(round(mask_size * h / mon_h / 2.0)))
        x1 = max(0, cx - half_roi_x)
        y1 = max(0, cy - half_roi_y)
        x2 = min(w, cx + half_roi_x)
        y2 = min(h, cy + half_roi_y)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        a = np.asarray(before_img.crop((x1, y1, x2, y2)).convert("L"), dtype=np.int16)
        b = np.asarray(after_img.crop((x1, y1, x2, y2)).convert("L"), dtype=np.int16)
        diff = np.abs(a - b) > threshold
        if half_mask_x > 0 or half_mask_y > 0:
            mask = np.ones(diff.shape, dtype=bool)
            mx1 = max(0, cx - half_mask_x - x1)
            my1 = max(0, cy - half_mask_y - y1)
            mx2 = min(diff.shape[1], cx + half_mask_x - x1)
            my2 = min(diff.shape[0], cy + half_mask_y - y1)
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = False
            denom = int(mask.sum())
            if denom == 0:
                return 0.0
            return round(float((diff & mask).sum()) / denom * 100.0, 2)
        return round(float(np.mean(diff) * 100.0), 2)
    except Exception:
        return 0.0


@dataclass(frozen=True)
class PostActionDelta:
    """Multi-signal visual + structural delta measured after executing one action."""

    changed: bool
    global_delta_pct: float = 0.0
    roi_delta_pct: float = 0.0
    phash_hamming: int = 0
    hwnd_changed: bool = False
    title_changed: bool = False
    iconic_changed: bool = False
    focused_ctrl_changed: bool = False
    summary: str = ""
    before_title: str = ""
    after_title: str = ""


def resolve_vk_chord(combo: str) -> Tuple[int, ...]:
    """Resolve a RIL key combo (e.g. `ctrl+l`, `return`) into ordered Win32 VK codes."""
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"Empty key combo: {combo!r}")
    mods = []
    keys = []
    for part in parts:
        if part in _VK_MAP:
            vk = _VK_MAP[part]
        elif len(part) == 1 and part.isalnum():
            vk = ord(part.upper())
        else:
            raise ValueError(f"Unsupported or reserved key: {part!r}")
        if vk in _MOD_VKS:
            mods.append(vk)
        else:
            keys.append(vk)
    if len(parts) == 1 and len(mods) == 1 and not keys:
        return (mods[0],)
    if len(keys) != 1 or len(set(mods)) != len(mods):
        raise ValueError(f"Key combo must have distinct modifiers and one key: {combo!r}")
    # Never allow Ctrl+E or Ctrl+Alt+F10 emergency hotkeys.
    if 0x11 in mods and keys[0] == ord("E"):
        raise ValueError("Reserved emergency exit chord Ctrl+E")
    if 0x11 in mods and 0x12 in mods and keys[0] == 0x79:
        raise ValueError("Reserved emergency stop chord Ctrl+Alt+F10")
    return (*mods, keys[0])


class InputDriver(Protocol):
    """Low-level OS input seam (real Win32 in production; mockable in unit tests)."""

    def foreground_hwnd(self) -> int: ...
    def click(self, px: int, py: int, *, button: str, clicks: int, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def move(self, px: int, py: int, *, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def drag(self, x1: int, y1: int, x2: int, y2: int, *, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def scroll(self, px: int, py: int, wheel_delta: int, *, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def type_text(self, text: str, *, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def press_keys(self, vks: Tuple[int, ...], *, hwnd: int, stop: threading.Event, tolerance: int) -> None: ...
    def open_app(self, app_name: str, *, stop: threading.Event) -> str: ...
    def open_url(self, url: str, *, stop: threading.Event) -> None: ...


class Win32InputDriver:
    """Production Win32 input driver built on `windows_mouse.py` and `windows_focus.py`."""

    def foreground_hwnd(self) -> int:
        from app.windows_mouse import foreground
        return int(foreground() or 0)

    def _guard_pointer_target(self, px: int, py: int, stop: threading.Event) -> None:
        """Ensure pointer actions never touch the floating HUD and at best minimize debug UI."""
        if stop.is_set():
            raise RuntimeError("Stopped.")
        root_hwnd, role = window_at_point(px, py)
        if role == "debug":
            minimize_debug_window(root_hwnd)
            if stop.is_set():
                raise RuntimeError("Stopped.")
            _, after_role = window_at_point(px, py)
            if after_role == "debug":
                raise ProtectedUiError("Target is covered by the debug window.")
        elif role in ("hud", "own"):
            raise ProtectedUiError("Target is behind the AakashDive floating input bar — drag it aside.")

    def _make_pointer_mouse(self, hwnd: int, stop: threading.Event, tolerance: int, budget_s: float = 4.0):
        from app.windows_mouse import Mouse, foreground, is_window

        active = hwnd if (hwnd and is_window(hwnd)) else int(foreground() or 0)
        return Mouse(
            active,
            stop,
            time.monotonic() + budget_s,
            cursor_tolerance_px=tolerance,
            bind_mode="cua_pointer",
        )

    def _make_keyboard_mouse(
        self,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
        budget_s: float = 4.0,
        *,
        allow_focus_transition: bool = False,
    ):
        from app.windows_focus import focus_window, is_shell_window, safe_identity
        from app.windows_mouse import Mouse, foreground, is_window

        active = int(foreground() or 0)
        if active:
            try:
                active_pid = safe_identity(active)[0]
            except RuntimeError:
                active_pid = 0
            if active_pid == os.getpid():
                if hwnd and hwnd != active and is_window(hwnd):
                    focus_window(hwnd, stop)
                    active = int(foreground() or 0)
                else:
                    from app.windows_observer import capture_target
                    ext = capture_target()
                    if ext and is_window(ext[0]):
                        focus_window(ext[0], stop)
                        active = int(foreground() or 0)
                if active:
                    try:
                        if safe_identity(active)[0] == os.getpid():
                            raise ProtectedUiError("Cannot send keyboard input to AakashDive UI.")
                    except RuntimeError as exc:
                        if isinstance(exc, ProtectedUiError):
                            raise

        if not hwnd or not is_window(hwnd) or is_shell_window(hwnd):
            if not active:
                raise RuntimeError("No foreground window available.")
            target = active
        else:
            if not active:
                raise RuntimeError("No foreground window available.")
            if active != hwnd:
                if allow_focus_transition:
                    # Wait briefly for newly-opened external dialog/field focus transition; still block own PID.
                    try:
                        if safe_identity(active)[0] == os.getpid():
                            raise ProtectedUiError("Cannot send keyboard input to AakashDive UI.")
                    except RuntimeError as exc:
                        if isinstance(exc, ProtectedUiError):
                            raise
                    target = active
                else:
                    raise RuntimeError("Foreground window changed since capture.")
            else:
                target = active
        return Mouse(
            target,
            stop,
            time.monotonic() + budget_s,
            cursor_tolerance_px=tolerance,
            bind_mode="cua_keyboard",
        )

    def _move_fast(self, mouse, pt: Tuple[int, int]) -> None:
        from app.windows_mouse import Input, MouseInput, Payload, _virtual_desktop_coords, emit

        prev = getattr(mouse, "last", None)
        mouse.check(pt)
        x, y = _virtual_desktop_coords(pt)
        emit(Input(0, Payload(mouse=MouseInput(dx=x, dy=y, flags=0xE001))))
        mouse.last = pt
        if prev is None or abs(pt[0] - prev[0]) + abs(pt[1] - prev[1]) >= 18:
            time.sleep(0.004)
        mouse.check()

    def click(
        self,
        px: int,
        py: int,
        *,
        button: str,
        clicks: int,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
    ) -> None:
        from app.windows_mouse import Input, MouseInput, Payload, emit

        self._guard_pointer_target(px, py, stop)
        mouse = self._make_pointer_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))
        if button == "right":
            down_flag, up_flag = 0x0008, 0x0010
        elif button == "middle":
            down_flag, up_flag = 0x0020, 0x0040
        else:
            down_flag, up_flag = 0x0002, 0x0004
        for i in range(max(1, clicks)):
            mouse.check(mouse.last)
            emit(Input(0, Payload(mouse=MouseInput(flags=down_flag))))
            time.sleep(0.016)
            emit(Input(0, Payload(mouse=MouseInput(flags=up_flag))))
            if i + 1 < clicks:
                time.sleep(0.035)
        time.sleep(0.015)

    def move(self, px: int, py: int, *, hwnd: int, stop: threading.Event, tolerance: int) -> None:
        self._guard_pointer_target(px, py, stop)
        mouse = self._make_pointer_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
    ) -> None:
        self._guard_pointer_target(x1, y1, stop)
        self._guard_pointer_target(x2, y2, stop)
        mouse = self._make_pointer_mouse(hwnd, stop, tolerance, budget_s=8.0)
        self._move_fast(mouse, (x1, y1))
        mouse.press([(x2, y2)])

    def scroll(
        self,
        px: int,
        py: int,
        wheel_delta: int,
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
        steps: int = 1,
        interval_ms: int = 0,
        app_exe: str = "",
        window_title: str = "",
        goal: str = "",
    ) -> None:
        from app.scroll_profiles import ease_wheel_deltas, select_scroll_profile
        from app.windows_mouse import Input, MouseInput, Payload, emit

        self._guard_pointer_target(px, py, stop)
        mouse = self._make_pointer_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))
        if steps <= 1 and (app_exe or window_title or goal) and abs(wheel_delta) > 120:
            profile = select_scroll_profile(
                app_exe=app_exe,
                window_title=window_title,
                goal=goal,
                direction="up" if wheel_delta > 0 else "down",
            )
            if profile.mode == "wheel":
                steps = profile.steps
                interval_ms = profile.interval_ms
        deltas = (
            ease_wheel_deltas(wheel_delta, steps)
            if (steps > 1 and abs(wheel_delta) > 1)
            else ((wheel_delta,) if wheel_delta else ())
        )
        for idx, delta in enumerate(deltas):
            if stop.is_set():
                raise RuntimeError("Stopped.")
            mouse.check(mouse.last)
            # DWORD mask for signed wheel delta in Win32 MOUSEINPUT.mouseData
            data = int(delta) & 0xFFFFFFFF
            emit(Input(0, Payload(mouse=MouseInput(data=data, flags=0x0800))))
            if idx + 1 < len(deltas) and interval_ms > 0:
                if stop.wait(interval_ms / 1000.0):
                    raise RuntimeError("Stopped.")
        time.sleep(0.03)

    def hscroll(
        self,
        px: int,
        py: int,
        wheel_delta: int,
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
    ) -> None:
        from app.windows_mouse import Input, MouseInput, Payload, emit

        self._guard_pointer_target(px, py, stop)
        mouse = self._make_pointer_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))
        mouse.check(mouse.last)
        data = wheel_delta & 0xFFFFFFFF
        emit(Input(0, Payload(mouse=MouseInput(data=data, flags=0x1000))))
        time.sleep(0.03)

    @staticmethod
    def _try_clipboard_paste(text: str, mouse, stop: threading.Event, *, allow_multiline: bool = False) -> bool:
        """Fast Ctrl+V paste for long non-secret text.

        Skips multiline strings unless ``allow_multiline=True`` (preserving the
        safe single-line default). Preserves text-only clipboard contents cleanly;
        when the clipboard holds non-text formats (e.g. images/files), skips
        saving/restoring instead of aborting to slow SendInput typing.
        """
        if not text or len(text) <= 24 or "\x00" in text:
            return False
        if not allow_multiline and ("\n" in text or "\r" in text):
            return False
        if stop.is_set():
            return False
        clip_text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        import ctypes as ct
        from ctypes import wintypes as w
        from app.windows_mouse import Input, KeyboardInput, Payload, emit

        user32 = ct.WinDLL("user32", use_last_error=True)
        kernel32 = ct.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = (w.HWND,)
        user32.OpenClipboard.restype = w.BOOL
        user32.CloseClipboard.argtypes = ()
        user32.CloseClipboard.restype = w.BOOL
        user32.EmptyClipboard.argtypes = ()
        user32.EmptyClipboard.restype = w.BOOL
        user32.EnumClipboardFormats.argtypes = (w.UINT,)
        user32.EnumClipboardFormats.restype = w.UINT
        user32.GetClipboardData.argtypes = (w.UINT,)
        user32.GetClipboardData.restype = w.HANDLE
        user32.SetClipboardData.argtypes = (w.UINT, w.HANDLE)
        user32.SetClipboardData.restype = w.HANDLE
        user32.GetClipboardSequenceNumber.argtypes = ()
        user32.GetClipboardSequenceNumber.restype = w.DWORD
        user32.RegisterClipboardFormatW.argtypes = (w.LPCWSTR,)
        user32.RegisterClipboardFormatW.restype = w.UINT
        kernel32.GlobalAlloc.argtypes = (w.UINT, ct.c_size_t)
        kernel32.GlobalAlloc.restype = w.HGLOBAL
        kernel32.GlobalLock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalLock.restype = ct.c_void_p
        kernel32.GlobalUnlock.argtypes = (w.HGLOBAL,)
        kernel32.GlobalUnlock.restype = w.BOOL

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002

        def _alloc_utf16(value: str):
            raw = (value + "\x00").encode("utf-16-le")
            hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw))
            if not hmem:
                return None
            ptr = kernel32.GlobalLock(hmem)
            if not ptr:
                return None
            ct.memmove(ptr, raw, len(raw))
            kernel32.GlobalUnlock(hmem)
            return hmem

        def _alloc_dword(val: int):
            hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, 4)
            if not hmem:
                return None
            ptr = kernel32.GlobalLock(hmem)
            if not ptr:
                return None
            ct.memmove(ptr, ct.byref(w.DWORD(val)), 4)
            kernel32.GlobalUnlock(hmem)
            return hmem

        if not user32.OpenClipboard(None):
            return False
        saved_text = None
        had_only_text = True
        try:
            fmt = 0
            while True:
                fmt = user32.EnumClipboardFormats(fmt)
                if not fmt:
                    break
                if fmt not in (CF_UNICODETEXT, 1, 7, 16):  # Unicode/OEM/ANSI/Locale text only
                    had_only_text = False
                    break
            if had_only_text:
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if handle:
                    ptr = kernel32.GlobalLock(handle)
                    if ptr:
                        saved_text = ct.wstring_at(ptr)
                        kernel32.GlobalUnlock(handle)
            h_text = _alloc_utf16(clip_text)
            if not h_text:
                return False
            user32.EmptyClipboard()
            user32.SetClipboardData(CF_UNICODETEXT, h_text)
            # Opt out of clipboard history & cloud sync while pasting.
            for fname in ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory"):
                fid = user32.RegisterClipboardFormatW(fname)
                if fid:
                    hd = _alloc_dword(0)
                    if hd:
                        user32.SetClipboardData(fid, hd)
            seq_after_set = int(user32.GetClipboardSequenceNumber() or 0)
        finally:
            user32.CloseClipboard()

        try:
            if stop.is_set():
                return False
            mouse.check()
            vks = (0x11, ord("V"))
            events = [
                Input(1, Payload(key=KeyboardInput(key=vk, flags=flags)))
                for flags, seq in ((0, vks), (2, reversed(vks)))
                for vk in seq
            ]
            emit(*events)
            stop.wait(0.05)
        finally:
            if had_only_text and user32.OpenClipboard(None):
                try:
                    cur_seq = int(user32.GetClipboardSequenceNumber() or 0)
                    if cur_seq == seq_after_set:
                        user32.EmptyClipboard()
                        if saved_text is not None:
                            h_restore = _alloc_utf16(saved_text)
                            if h_restore:
                                user32.SetClipboardData(CF_UNICODETEXT, h_restore)
                finally:
                    user32.CloseClipboard()
        return True

    def type_text(
        self,
        text: str,
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
        allow_focus_transition: bool = False,
        is_secret: bool = False,
        chat_safe_newlines: bool = False,
    ) -> None:
        budget_s = max(10.0, min(90.0, 10.0 + len(text) * 0.05))
        mouse = self._make_keyboard_mouse(
            hwnd, stop, tolerance, budget_s=budget_s, allow_focus_transition=allow_focus_transition
        )
        if not is_secret and "\x00" not in text:
            if chat_safe_newlines and ("\n" in text or "\r" in text):
                from app.windows_mouse import Input, KeyboardInput, Payload, emit

                lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                for idx, line in enumerate(lines):
                    if stop.is_set():
                        raise RuntimeError("Stopped.")
                    if line:
                        pasted = False
                        if len(line) > 24:
                            try:
                                pasted = self._try_clipboard_paste(line, mouse, stop)
                            except Exception:
                                pasted = False
                        if not pasted:
                            mouse.type_text(line, chat_safe_newlines=True)
                    if idx + 1 < len(lines):
                        mouse.check()
                        shift_enter = (
                            Input(1, Payload(key=KeyboardInput(key=0x10, flags=0))),
                            Input(1, Payload(key=KeyboardInput(key=0x0D, flags=0))),
                            Input(1, Payload(key=KeyboardInput(key=0x0D, flags=2))),
                            Input(1, Payload(key=KeyboardInput(key=0x10, flags=2))),
                        )
                        emit(*shift_enter)
                        if stop.wait(0.015):
                            raise RuntimeError("Stopped.")
                return
            if len(text) > 24:
                try:
                    if self._try_clipboard_paste(text, mouse, stop, allow_multiline=True):
                        return
                except Exception:
                    pass
        try:
            mouse.type_text(text, chat_safe_newlines=chat_safe_newlines)
        except TypeError:
            mouse.type_text(text)

    def press_keys(
        self,
        vks: Tuple[int, ...],
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
        allow_focus_transition: bool = False,
    ) -> None:
        from app.windows_mouse import Input, KeyboardInput, Payload, emit

        mouse = self._make_keyboard_mouse(
            hwnd, stop, tolerance, allow_focus_transition=allow_focus_transition
        )
        events = [
            Input(1, Payload(key=KeyboardInput(key=vk, flags=flags)))
            for flags, seq in ((0, vks), (2, reversed(vks)))
            for vk in seq
        ]
        mouse.check()
        emit(*events)
        time.sleep(0.012)

    def open_app(self, app_name: str, *, stop: threading.Event) -> str:
        from app.windows_focus import focus_or_launch_app

        if stop.is_set():
            raise RuntimeError("Stopped.")
        _hwnd, resolved_name, _launched = focus_or_launch_app(app_name, stop)
        return resolved_name

    def open_url(self, url: str, *, stop: threading.Event) -> None:
        if stop.is_set():
            raise RuntimeError("Stopped.")
        os.startfile(url)


class DesktopActuator:
    """Executes RIL v1 `AgentAction`s with safety gates, cursor feedback, and settle checks."""

    def __init__(
        self,
        *,
        driver: Optional[InputDriver] = None,
        pointer_callback: Optional[Callable[[str, object], None]] = None,
        confirm_risky: Optional[Callable[[AgentAction, str], bool]] = None,
        quick_frame_fn: Optional[Callable[..., object]] = None,
        quick_probe_fn: Optional[Callable[..., object]] = None,
        uia_invoke_fn: Optional[Callable[[UiNode, AgentObservation], Tuple[bool, str]]] = None,
        light_state_fn: Optional[Callable[[int], Tuple[int, str, str, bool, object]]] = None,
        cursor_tolerance_px: int = DEFAULT_CURSOR_TOLERANCE_PX,
        settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
        open_settle_timeout_s: float = DEFAULT_OPEN_SETTLE_TIMEOUT_S,
        settle_poll_s: float = DEFAULT_SETTLE_POLL_S,
        pixel_change_threshold: float = DEFAULT_GLOBAL_DELTA_PCT,
        roi_change_threshold: float = DEFAULT_ROI_DELTA_PCT,
        cursor_hide_settle_s: float = DEFAULT_CURSOR_HIDE_SETTLE_S,
        cursor_capture_excluded: bool = False,
        snap_radius_px: int = 10,
    ) -> None:
        self.driver = driver or Win32InputDriver()
        self.pointer_callback = pointer_callback
        self.confirm_risky = confirm_risky
        self.quick_frame_fn = quick_frame_fn
        self.quick_probe_fn = quick_probe_fn
        self.uia_invoke_fn = uia_invoke_fn
        self.light_state_fn = light_state_fn
        self.cursor_tolerance_px = max(0, int(cursor_tolerance_px))
        self.settle_timeout_s = max(0.0, float(settle_timeout_s))
        self.open_settle_timeout_s = max(0.0, float(open_settle_timeout_s))
        self.settle_poll_s = max(0.01, float(settle_poll_s))
        self.pixel_change_threshold = float(pixel_change_threshold)
        self.global_delta_threshold = float(pixel_change_threshold)
        self.roi_delta_threshold = float(roi_change_threshold)
        self.cursor_hide_settle_s = max(0.0, float(cursor_hide_settle_s))
        self.cursor_capture_excluded = bool(cursor_capture_excluded)
        self.snap_radius_px = max(0, int(snap_radius_px))
        self.last_delta: Optional[PostActionDelta] = None
        self._last_probe_thumb: Optional[np.ndarray] = None

    def _call_scroll(
        self,
        px: int,
        py: int,
        wheel_delta: int,
        *,
        hwnd: int,
        stop: threading.Event,
        tolerance: int,
        steps: int,
        interval_ms: int,
        app_exe: str = "",
        window_title: str = "",
        goal: str = "",
    ) -> None:
        kwargs = {"hwnd": hwnd, "stop": stop, "tolerance": tolerance}
        try:
            params = inspect.signature(self.driver.scroll).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            for name, val in (
                ("steps", steps),
                ("interval_ms", interval_ms),
                ("app_exe", app_exe),
                ("window_title", window_title),
                ("goal", goal),
            ):
                if has_var_kw or name in params:
                    kwargs[name] = val
        except (TypeError, ValueError):
            pass
        self.driver.scroll(px, py, wheel_delta, **kwargs)

    def _pointer(self, kind: str, data: object = None) -> None:
        if self.pointer_callback is not None:
            try:
                self.pointer_callback(kind, data)
            except Exception:
                pass

    def _read_light_state(self, hwnd: int, obs: AgentObservation) -> Tuple[int, str, str, bool, object]:
        if self.light_state_fn is not None:
            try:
                state = self.light_state_fn(hwnd)
                if state is not None and len(state) == 5:
                    return state
            except Exception:
                pass
        return (int(hwnd or 0), obs.app_exe, obs.window_title, False, None)

    def _snap_to_nearest_node(self, px: int, py: int, obs: AgentObservation) -> Tuple[int, int]:
        """Benson TargetResolver.SnapTarget: snap raw near-miss clicks (<=10 px) onto nearest control."""
        if not obs.nodes or obs.frame is None or self.snap_radius_px <= 0:
            return px, py
        dpi = float(getattr(obs.frame, "dpi_scale", 1.0) or 1.0)
        max_dist = self.snap_radius_px * max(1.0, dpi)
        rect = obs.frame.monitor_rect
        mon_w = max(1, rect[2] - rect[0])
        mon_h = max(1, rect[3] - rect[1])
        screen_area = mon_w * mon_h
        best_dist = float("inf")
        best_center: Optional[Tuple[int, int]] = None
        for node in obs.nodes:
            x1, y1 = norm_to_screen(node.box[0], node.box[1], obs.frame)
            x2, y2 = norm_to_screen(node.box[2], node.box[3], obs.frame)
            # Keep intentional sub-point clicks inside an interactive control untouched.
            if x1 <= px <= x2 and y1 <= py <= y2:
                return px, py
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area <= 0 or area > 0.35 * screen_area:
                continue
            dx = max(x1 - px, 0, px - x2)
            dy = max(y1 - py, 0, py - y2)
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= max_dist and dist < best_dist:
                best_dist = dist
                best_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        return best_center if best_center is not None else (px, py)

    def _resolve_target_px(self, action: AgentAction, obs: AgentObservation) -> Tuple[int, int]:
        if obs.frame is None:
            raise ValueError("Observation has no ScreenFrame for coordinate grounding")
        if action.target_id is not None:
            for node in obs.nodes:
                if node.id == action.target_id:
                    cx, cy = node.center
                    return norm_to_screen(cx, cy, obs.frame)
            raise ValueError(f"Unknown UI anchor @{action.target_id}")
        fx = getattr(action, "fx", None)
        fy = getattr(action, "fy", None)
        if fx is not None and fy is not None:
            px, py = _norm_float_to_screen(fx, fy, obs.frame)
        elif action.x is None or action.y is None:
            raise ValueError(f"Action {action.op} missing target coordinates")
        else:
            px, py = norm_to_screen(action.x, action.y, obs.frame)
        if action.op in ("click", "double", "right"):
            px, py = self._snap_to_nearest_node(px, py, obs)
        return px, py

    def _format_delta_summary(
        self,
        *,
        changed: bool,
        global_delta_pct: float,
        roi_delta_pct: float,
        hamming: int,
        before_hwnd: int,
        now_hwnd: int,
        hwnd_changed: bool,
        title_changed: bool,
        after_title: str,
        iconic_changed: bool,
        focused_ctrl_changed: bool,
    ) -> str:
        if not changed:
            return f"NO_CHANGE (px={global_delta_pct:.1f}%, same window/focus)"
        reasons = []
        if hwnd_changed:
            reasons.append(f"hwnd {before_hwnd}->{now_hwnd}")
        if title_changed:
            short = (after_title or "")[:36]
            reasons.append(f"title->'{short}'")
        if iconic_changed:
            reasons.append("iconic")
        if focused_ctrl_changed:
            reasons.append("focus_ctrl")
        if roi_delta_pct >= self.roi_delta_threshold and hamming >= DEFAULT_PHASH_ROI_HAMMING:
            reasons.append(f"roi={roi_delta_pct:.1f}%, phash={hamming}")
        elif hamming >= DEFAULT_PHASH_GLOBAL_HAMMING and global_delta_pct < self.global_delta_threshold:
            reasons.append(f"phash={hamming}")
        reasons.append(f"px={global_delta_pct:.1f}%")
        return f"CHANGED ({', '.join(reasons)})"

    def verify_settle_delta(
        self,
        obs: AgentObservation,
        before_hwnd: int,
        stop: threading.Event,
        *,
        timeout_s: Optional[float] = None,
        click_px: Optional[Tuple[int, int]] = None,
        before_state: Optional[Tuple[int, str, str, bool, object]] = None,
    ) -> PostActionDelta:
        """Multi-signal early-exit settle verifier (global diff + ROI + phash + structural state)."""
        budget = self.settle_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        if budget <= 0:
            delta = PostActionDelta(changed=False, summary="NO_CHANGE (settle disabled)")
            self.last_delta = delta
            return delta

        before_phash = obs.frame.phash if obs.frame is not None else ""
        rect = obs.frame.monitor_rect if obs.frame is not None else None
        before_thumb = None
        if self.quick_probe_fn is not None:
            try:
                before_thumb = self._last_probe_thumb
                if before_thumb is None and obs.frame is not None:
                    b_img = _decode_frame_image(obs.frame)
                    if b_img is not None:
                        from PIL import Image as _PILImage
                        before_thumb = np.asarray(
                            b_img.convert("L").resize((128, 72), _PILImage.Resampling.BILINEAR),
                            dtype=np.int16,
                        )
            except Exception:
                before_thumb = None
        before_img = None if (self.quick_probe_fn is not None and before_thumb is not None) else (
            _decode_frame_image(obs.frame) if obs.frame is not None else None
        )
        b_hwnd, _b_exe, b_title, b_iconic, b_focus = (
            before_state if before_state is not None else self._read_light_state(before_hwnd, obs)
        )
        b_hwnd = int(before_hwnd or b_hwnd or 0)

        deadline = time.monotonic() + budget
        last = PostActionDelta(changed=False, summary="NO_CHANGE (px=0.0%, same window/focus)")

        while not stop.is_set():
            now_hwnd = int(self.driver.foreground_hwnd() or 0)
            after_hwnd, _a_exe, a_title, a_iconic, a_focus = self._read_light_state(now_hwnd or obs.hwnd, obs)
            eff_hwnd = now_hwnd or int(after_hwnd or 0)

            hwnd_changed = bool(eff_hwnd and eff_hwnd != b_hwnd)
            title_changed = bool(self.light_state_fn is not None and b_title != a_title)
            iconic_changed = bool(self.light_state_fn is not None and b_iconic != a_iconic)
            focused_ctrl_changed = bool(self.light_state_fn is not None and b_focus != a_focus)
            structural_changed = hwnd_changed or title_changed or iconic_changed or focused_ctrl_changed

            global_delta_pct = 0.0
            roi_delta_pct = 0.0
            hamming = 0

            if self.quick_probe_fn is not None:
                try:
                    try:
                        probe = self.quick_probe_fn(
                            rect=rect, hwnd=eff_hwnd or obs.hwnd, cache_settled=True
                        )
                    except TypeError:
                        probe = self.quick_probe_fn(rect=rect, hwnd=eff_hwnd or obs.hwnd)
                    p_thumb = getattr(probe, "thumb_gray", None)
                    if before_thumb is not None and p_thumb is not None and before_thumb.shape == p_thumb.shape:
                        diff = np.abs(p_thumb - before_thumb) > 12
                        global_delta_pct = round(float(np.mean(diff) * 100.0), 2)
                        if click_px is not None and rect is not None:
                            h, w_t = diff.shape
                            mon_w = max(1, rect[2] - rect[0])
                            mon_h = max(1, rect[3] - rect[1])
                            cx = max(0, min(w_t - 1, int(round((click_px[0] - rect[0]) * w_t / mon_w))))
                            cy = max(0, min(h - 1, int(round((click_px[1] - rect[1]) * h / mon_h))))
                            x1, x2 = max(0, cx - 10), min(w_t, cx + 10)
                            y1, y2 = max(0, cy - 10), min(h, cy + 10)
                            if x2 > x1 and y2 > y1:
                                roi_delta_pct = round(float(np.mean(diff[y1:y2, x1:x2]) * 100.0), 2)
                    else:
                        global_delta_pct = float(getattr(probe, "delta_pct", 0.0))
                        roi_delta_pct = float(getattr(probe, "roi_delta_pct", 0.0))
                    if p_thumb is not None:
                        self._last_probe_thumb = p_thumb
                    hamming = phash_hamming(before_phash, getattr(probe, "phash", ""))
                except Exception:
                    pass
            elif self.quick_frame_fn is not None:
                try:
                    probe = self.quick_frame_fn(rect=rect, hwnd=eff_hwnd or obs.hwnd)
                    probe_img = _decode_frame_image(probe)
                    if before_img is not None and probe_img is not None:
                        global_delta_pct = compute_global_delta_pct(before_img, probe_img)
                        if click_px is not None and rect is not None:
                            roi_delta_pct = compute_roi_delta_pct(before_img, probe_img, click_px[0], click_px[1], rect)
                    else:
                        global_delta_pct = float(getattr(probe, "delta_pct", 0.0))
                        roi_delta_pct = float(getattr(probe, "roi_delta_pct", 0.0))
                    hamming = phash_hamming(before_phash, getattr(probe, "phash", ""))
                except Exception:
                    pass

            visual_changed = (
                global_delta_pct >= self.global_delta_threshold
                or (roi_delta_pct >= self.roi_delta_threshold and hamming >= DEFAULT_PHASH_ROI_HAMMING)
                or hamming >= DEFAULT_PHASH_GLOBAL_HAMMING
            )
            changed = structural_changed or visual_changed
            summary = self._format_delta_summary(
                changed=changed,
                global_delta_pct=global_delta_pct,
                roi_delta_pct=roi_delta_pct,
                hamming=hamming,
                before_hwnd=b_hwnd,
                now_hwnd=eff_hwnd,
                hwnd_changed=hwnd_changed,
                title_changed=title_changed,
                after_title=a_title,
                iconic_changed=iconic_changed,
                focused_ctrl_changed=focused_ctrl_changed,
            )
            last = PostActionDelta(
                changed=changed,
                global_delta_pct=global_delta_pct,
                roi_delta_pct=roi_delta_pct,
                phash_hamming=hamming,
                hwnd_changed=hwnd_changed,
                title_changed=title_changed,
                iconic_changed=iconic_changed,
                focused_ctrl_changed=focused_ctrl_changed,
                summary=summary,
                before_title=str(b_title or ""),
                after_title=str(a_title or ""),
            )
            if changed:
                self.last_delta = last
                return last
            if time.monotonic() >= deadline:
                break
            if stop.wait(self.settle_poll_s):
                break

        self.last_delta = last
        return last

    def _verify_settle(
        self,
        obs: AgentObservation,
        before_hwnd: int,
        stop: threading.Event,
        *,
        timeout_s: Optional[float] = None,
        click_px: Optional[Tuple[int, int]] = None,
        before_state: Optional[Tuple[int, str, str, bool, object]] = None,
    ) -> Tuple[float, bool]:
        """Backward-compatible 2-tuple wrapper around `verify_settle_delta`."""
        delta = self.verify_settle_delta(
            obs,
            before_hwnd,
            stop,
            timeout_s=timeout_s,
            click_px=click_px,
            before_state=before_state,
        )
        structural_changed = (
            delta.hwnd_changed
            or delta.title_changed
            or delta.iconic_changed
            or delta.focused_ctrl_changed
        )
        reported_delta = (
            max(delta.global_delta_pct, self.pixel_change_threshold)
            if (delta.changed and not structural_changed)
            else delta.global_delta_pct
        )
        return reported_delta, structural_changed

    def execute(
        self,
        action: AgentAction,
        obs: AgentObservation,
        stop: threading.Event,
        *,
        verify_settle: bool = True,
        allow_focus_transition: bool = False,
        chat_safe_newlines: bool = False,
    ) -> StepReceipt:
        """Validate, guard, execute, and verify one RIL v1 AgentAction."""
        started = time.monotonic()

        def done_receipt(
            status: str,
            detail: str = "",
            pixel_delta: float = 0.0,
            focus_changed: bool = False,
        ) -> StepReceipt:
            return StepReceipt(
                action=action,
                status=status,
                pixel_delta=pixel_delta,
                focus_changed=focus_changed,
                detail=detail,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )

        if stop.is_set():
            return done_receipt("stopped", "Cancelled before execution")

        op = action.op
        if op == "done":
            self._pointer("hide", None)
            return done_receipt("done", action.text or "Task complete")
        if op == "ask":
            self._pointer("hide", None)
            return done_receipt("ask", action.text)

        # Risk gate: block destructive / irreversible / password actions unless confirmed.
        risk_reason = is_risky_action(action, obs)
        if risk_reason is not None:
            approved = False
            if self.confirm_risky is not None:
                try:
                    approved = bool(self.confirm_risky(action, risk_reason))
                except Exception:
                    approved = False
            if not approved:
                self._pointer("hide", None)
                return done_receipt("blocked", risk_reason)

        if op == "wait":
            if self.cursor_capture_excluded:
                self._pointer("follow", format_cursor_label(action, obs))
            ms = max(MIN_WAIT_MS, min(MAX_WAIT_MS, int(action.ms or 250)))
            if stop.wait(ms / 1000.0):
                return done_receipt("stopped", "Wait interrupted")
            return done_receipt("ok", f"Waited {ms} ms")

        before_hwnd = self.driver.foreground_hwnd() or obs.hwnd
        before_state = self._read_light_state(before_hwnd, obs)
        tol = self.cursor_tolerance_px
        pointer_shown = False
        click_px: Optional[Tuple[int, int]] = None
        bubble_label = format_cursor_label(action, obs)

        if self.quick_probe_fn is not None:
            try:
                try:
                    p0 = self.quick_probe_fn(
                        rect=(obs.frame.monitor_rect if obs.frame else None),
                        hwnd=before_hwnd or obs.hwnd,
                        cache_settled=False,
                        clear_settled=True,
                    )
                except TypeError:
                    p0 = self.quick_probe_fn(
                        rect=(obs.frame.monitor_rect if obs.frame else None),
                        hwnd=before_hwnd or obs.hwnd,
                    )
                self._last_probe_thumb = getattr(p0, "thumb_gray", None)
            except Exception:
                self._last_probe_thumb = None

        if stop.is_set():
            return done_receipt("stopped", "Cancelled before execution")

        try:
            if op in ("click", "double", "right", "middle", "triple"):
                # Native UIA pattern invocation fast path for single click!@id (0 ms mouse move).
                invoked_detail = ""
                if (
                    op == "click"
                    and action.target_id is not None
                    and self.uia_invoke_fn is not None
                ):
                    target_node = next((n for n in obs.nodes if n.id == action.target_id), None)
                    if target_node is not None and target_node.role in ("button", "checkbox", "radio", "tab", "menu", "item"):
                        try:
                            ok_inv, detail_inv = self.uia_invoke_fn(target_node, obs)
                            if not ok_inv and detail_inv in ("UIA invoke timed out", "Live control identity changed",
                                                            "Live control disabled", "UIA target changed"):
                                # A timed-out COM invocation may still complete. Never replay it as a mouse click.
                                return done_receipt("blocked", detail_inv)
                            if ok_inv:
                                invoked_detail = detail_inv or f"UIA invoke @{target_node.id}"
                        except Exception:
                            invoked_detail = ""
                if invoked_detail:
                    if not verify_settle:
                        return done_receipt("ok", invoked_detail)
                    delta = self.verify_settle_delta(
                        obs,
                        before_hwnd,
                        stop,
                        timeout_s=min(self.settle_timeout_s, 0.25),
                        before_state=before_state,
                    )
                    if stop.is_set():
                        return done_receipt("stopped", "Interrupted during verification")
                    if delta.changed or (self.quick_probe_fn is None and self.quick_frame_fn is None and self.light_state_fn is None):
                        return done_receipt("changed", f"{invoked_detail} {delta.summary}".strip(), delta.global_delta_pct, delta.hwnd_changed)
                    return done_receipt("unchanged", f"{invoked_detail} {delta.summary}".strip(), delta.global_delta_pct, delta.hwnd_changed)
                px, py = self._resolve_target_px(action, obs)
                click_px = (px, py)
                self._pointer("aim", (px, py))
                if bubble_label:
                    self._pointer("status", bubble_label)
                pointer_shown = True
                button = "right" if op == "right" else ("middle" if op == "middle" else "left")
                clicks = 3 if op == "triple" else (2 if op == "double" else 1)
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                self.driver.click(
                    px,
                    py,
                    button=button,
                    clicks=clicks,
                    hwnd=obs.hwnd,
                    stop=stop,
                    tolerance=tol,
                )
            elif op == "move":
                px, py = self._resolve_target_px(action, obs)
                self._pointer("aim", (px, py))
                if bubble_label:
                    self._pointer("status", bubble_label)
                pointer_shown = True
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                self.driver.move(px, py, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "drag":
                if obs.frame is None:
                    raise ValueError("drag requires ScreenFrame and coordinates")
                fx = getattr(action, "fx", None)
                fy = getattr(action, "fy", None)
                fx2 = getattr(action, "fx2", None)
                fy2 = getattr(action, "fy2", None)
                if None not in (fx, fy, fx2, fy2):
                    x1, y1 = _norm_float_to_screen(fx, fy, obs.frame)
                    x2, y2 = _norm_float_to_screen(fx2, fy2, obs.frame)
                elif None not in (action.x, action.y, action.x2, action.y2):
                    x1, y1 = norm_to_screen(action.x, action.y, obs.frame)
                    x2, y2 = norm_to_screen(action.x2, action.y2, obs.frame)
                else:
                    raise ValueError("drag requires ScreenFrame and x,y,x2,y2")
                click_px = (x2, y2)
                self._pointer("follow", None)
                if bubble_label:
                    self._pointer("status", bubble_label)
                pointer_shown = True
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                self.driver.drag(x1, y1, x2, y2, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "scroll":
                from app.scroll_profiles import select_scroll_profile

                px, py = self._resolve_target_px(action, obs)
                click_px = (px, py)
                raw_dy = int(action.dy or 0)
                direction = "up" if raw_dy > 0 else "down"
                goal_text = getattr(obs, "goal", "") or getattr(action, "text", "") or ""
                profile = select_scroll_profile(
                    app_exe=obs.app_exe,
                    window_title=obs.window_title,
                    goal=goal_text,
                    norm_x=action.x,
                    direction=direction,
                )
                if profile.mode == "key" and profile.key:
                    if self.cursor_capture_excluded and bubble_label:
                        self._pointer("follow", bubble_label)
                    if stop.is_set():
                        return done_receipt("stopped", "Cancelled before actuation")
                    vks = resolve_vk_chord(profile.key)
                    self.driver.press_keys(vks, hwnd=obs.hwnd, stop=stop, tolerance=tol)
                else:
                    if raw_dy == 0:
                        wheel_delta = -profile.total_notches * 120
                        steps, interval_ms = profile.steps, profile.interval_ms
                    elif abs(raw_dy) <= 1:
                        wheel_delta = raw_dy * 120
                        steps, interval_ms = 1, 0
                    elif abs(raw_dy) <= 20:
                        wheel_delta = raw_dy * 120
                        steps, interval_ms = profile.steps, profile.interval_ms
                    else:
                        wheel_delta = raw_dy
                        steps, interval_ms = profile.steps, profile.interval_ms
                    self._pointer("aim", (px, py))
                    if bubble_label:
                        self._pointer("status", bubble_label)
                    pointer_shown = True
                    if stop.is_set():
                        return done_receipt("stopped", "Cancelled before actuation")
                    self._call_scroll(
                        px,
                        py,
                        wheel_delta,
                        hwnd=obs.hwnd,
                        stop=stop,
                        tolerance=tol,
                        steps=steps,
                        interval_ms=interval_ms,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                        goal=goal_text,
                    )
            elif op == "hscroll":
                px, py = self._resolve_target_px(action, obs)
                click_px = (px, py)
                raw_dx = int(action.dy or 0)
                wheel_delta = raw_dx * 120 if abs(raw_dx) <= 20 else raw_dx
                self._pointer("aim", (px, py))
                if bubble_label:
                    self._pointer("status", bubble_label)
                pointer_shown = True
                hscroll_fn = getattr(self.driver, "hscroll", None)
                if hscroll_fn is None:
                    raise ValueError("Input driver does not support horizontal scroll")
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                hscroll_fn(px, py, wheel_delta, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "type":
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                self._pointer("follow", None)
                if bubble_label:
                    self._pointer("status", bubble_label)
                pointer_shown = True
                is_secret = "password" in (obs.focused_control or "").lower()
                type_kwargs = {
                    "hwnd": obs.hwnd,
                    "stop": stop,
                    "tolerance": tol,
                    "allow_focus_transition": allow_focus_transition,
                    "is_secret": is_secret,
                    "chat_safe_newlines": chat_safe_newlines,
                }
                try:
                    params = inspect.signature(self.driver.type_text).parameters
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                    if not has_var_kw:
                        type_kwargs = {k: v for k, v in type_kwargs.items() if k in params}
                except (TypeError, ValueError):
                    pass
                self.driver.type_text(action.text, **type_kwargs)
            elif op == "key":
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                if self.cursor_capture_excluded and bubble_label:
                    self._pointer("follow", bubble_label)
                vks = resolve_vk_chord(action.keys)
                norm_chord = "+".join(sorted(p.strip().lower() for p in (action.keys or "").split("+") if p.strip()))
                is_copy_chord = norm_chord in ("c+ctrl", "c+control", "ctrl+x", "control+x", "ctrl+insert", "control+insert")
                is_paste_chord = norm_chord in ("ctrl+v", "control+v", "insert+shift", "ins+shift")
                clip_seq_before = get_clipboard_sequence() if is_copy_chord else 0
                try:
                    self.driver.press_keys(
                        vks,
                        hwnd=obs.hwnd,
                        stop=stop,
                        tolerance=tol,
                        allow_focus_transition=allow_focus_transition,
                    )
                except TypeError:
                    self.driver.press_keys(vks, hwnd=obs.hwnd, stop=stop, tolerance=tol)
                if is_copy_chord:
                    # Copying to clipboard does not alter screen pixels — verify via clipboard sequence/text
                    # so LoopDetector and the policy see a confirmed copy instead of a false NO_CHANGE!
                    clip_updated = False
                    clip_deadline = time.monotonic() + 0.25
                    while not stop.is_set() and time.monotonic() < clip_deadline:
                        seq_now = get_clipboard_sequence()
                        if clip_seq_before and seq_now and seq_now != clip_seq_before:
                            clip_updated = True
                            break
                        if stop.wait(0.03):
                            return done_receipt("stopped", "Interrupted during copy verification")
                    if stop.is_set():
                        return done_receipt("stopped", "Interrupted during copy verification")
                    is_pwd = "password" in (obs.focused_control or "").lower()
                    raw_clip = read_clipboard_text(max_chars=400) if clip_updated else None
                    preview = sanitize_clipboard_preview(raw_clip, max_chars=120, redact=is_pwd)
                    if clip_updated:
                        verb = "Cut" if "x" in norm_chord else "Copied"
                        detail = f'{verb} to clipboard ("{preview}")' if preview else f"{verb} to clipboard"
                        self.last_delta = PostActionDelta(changed=True, summary=detail)
                        return done_receipt("changed", detail)
                if is_paste_chord and verify_settle:
                    # Give target app a short moment to render pasted text before settle check.
                    if stop.wait(0.06):
                        return done_receipt("stopped", "Interrupted during paste settle")
            elif op == "open":
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                if self.cursor_capture_excluded and bubble_label:
                    self._pointer("follow", bubble_label)
                else:
                    self._pointer("hide", None)
                resolved = self.driver.open_app(action.text, stop=stop)
                if not verify_settle:
                    return done_receipt("ok", f"Opened {resolved}")
                delta = self.verify_settle_delta(
                    obs,
                    before_hwnd,
                    stop,
                    timeout_s=self.open_settle_timeout_s,
                    before_state=before_state,
                )
                if stop.is_set():
                    return done_receipt("stopped", "Interrupted during verification")
                status = "changed" if delta.changed else "unchanged"
                return done_receipt(
                    status,
                    f"Opened {resolved} {delta.summary}",
                    delta.global_delta_pct,
                    delta.hwnd_changed,
                )
            elif op == "url":
                if stop.is_set():
                    return done_receipt("stopped", "Cancelled before actuation")
                if self.cursor_capture_excluded and bubble_label:
                    self._pointer("follow", bubble_label)
                else:
                    self._pointer("hide", None)
                self.driver.open_url(action.text, stop=stop)
                if not verify_settle:
                    return done_receipt("ok", f"Opened {action.text}")
                delta = self.verify_settle_delta(
                    obs,
                    before_hwnd,
                    stop,
                    timeout_s=self.open_settle_timeout_s,
                    before_state=before_state,
                )
                if stop.is_set():
                    return done_receipt("stopped", "Interrupted during verification")
                status = "changed" if delta.changed else "unchanged"
                return done_receipt(
                    status,
                    f"Opened {action.text} {delta.summary}",
                    delta.global_delta_pct,
                    delta.hwnd_changed,
                )
            else:
                return done_receipt("failed", f"Unsupported op: {op}")
        except ProtectedUiError as exc:
            self._pointer("hide", None)
            return done_receipt("blocked", str(exc))
        except Exception as exc:
            self._pointer("hide", None)
            if stop.is_set():
                return done_receipt("stopped", str(exc) or "Stopped")
            return done_receipt("failed", str(exc) or type(exc).__name__)

        # Hide the AgentCursor badge BEFORE settle probes unless capture-excluded via WDA_EXCLUDEFROMCAPTURE.
        if pointer_shown and not self.cursor_capture_excluded:
            self._pointer("hide", None)
            if verify_settle and self.cursor_hide_settle_s > 0 and op != "move":
                stop.wait(self.cursor_hide_settle_s)

        if stop.is_set():
            return done_receipt("stopped", "Interrupted during actuation")

        if not verify_settle or op == "move":
            return done_receipt("ok", f"Dispatched {op}")

        # Action-aware fast settle budgets (Benson Expected modes), bounded by self.settle_timeout_s.
        if op == "type":
            eff_budget = min(self.settle_timeout_s, 0.12)
        elif op in ("scroll", "hscroll"):
            eff_budget = min(self.settle_timeout_s, 0.18)
        else:
            eff_budget = self.settle_timeout_s
        delta = self.verify_settle_delta(
            obs,
            before_hwnd,
            stop,
            timeout_s=eff_budget,
            click_px=click_px,
            before_state=before_state,
        )
        if stop.is_set():
            return done_receipt("stopped", "Interrupted during verification")

        if delta.changed:
            return done_receipt("changed", f"Verified {op} {delta.summary}", delta.global_delta_pct, delta.hwnd_changed)
        # If neither visual probe nor structural state reader was wired, report "ok" (dispatch-only).
        if self.quick_probe_fn is None and self.quick_frame_fn is None and self.light_state_fn is None:
            return done_receipt("ok", f"Dispatched {op}", delta.global_delta_pct, delta.hwnd_changed)
        return done_receipt("unchanged", f"No change after {op} {delta.summary}", delta.global_delta_pct, delta.hwnd_changed)
