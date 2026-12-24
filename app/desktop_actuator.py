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

import os
import threading
import time
from typing import Callable, Optional, Protocol, Tuple

from cua_protocol import (
    AgentAction,
    AgentObservation,
    MAX_WAIT_MS,
    MIN_WAIT_MS,
    StepReceipt,
    is_risky_action,
    norm_to_screen,
)

DEFAULT_CURSOR_TOLERANCE_PX = 5
DEFAULT_SETTLE_TIMEOUT_S = 0.45
DEFAULT_SETTLE_POLL_S = 0.06
DEFAULT_PIXEL_CHANGE_THRESHOLD = 0.35

# Win32 virtual key codes for RIL v1 `key!combo`.
_VK_MAP = {
    "backspace": 0x08,
    "bs": 0x08,
    "tab": 0x09,
    "return": 0x0D,
    "enter": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "menu": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "page_up": 0x21,
    "pagedown": 0x22,
    "page_down": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "windows": 0x5B,
    "lwin": 0x5B,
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
    "minus": 0xBD,
    "plus": 0xBB,
    "equal": 0xBB,
    "comma": 0xBC,
    "period": 0xBE,
    "slash": 0xBF,
}

_MOD_VKS = frozenset({0x10, 0x11, 0x12, 0x5B})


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
    """Production Win32 input driver built on `windows_mouse.py` and `windows_direct.py`."""

    def foreground_hwnd(self) -> int:
        from app.windows_mouse import foreground
        return int(foreground() or 0)

    def _make_mouse(self, hwnd: int, stop: threading.Event, tolerance: int, budget_s: float = 4.0):
        from app.windows_mouse import Mouse, foreground

        active = foreground()
        if hwnd and active != hwnd:
            raise RuntimeError("Foreground window changed since capture.")
        if not active:
            raise RuntimeError("No foreground window available.")
        return Mouse(active, stop, time.monotonic() + budget_s, cursor_tolerance_px=tolerance)

    def _move_fast(self, mouse, pt: Tuple[int, int]) -> None:
        from app.windows_mouse import Input, MouseInput, Payload, emit, metric

        mouse.check()
        x, y = [int((n - metric(76 + j) + 0.5) * 65536 / metric(78 + j)) for j, n in enumerate(pt)]
        emit(Input(0, Payload(mouse=MouseInput(dx=x, dy=y, flags=0xE001))))
        mouse.last = pt
        time.sleep(0.012)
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

        mouse = self._make_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))
        down_flag, up_flag = (0x0008, 0x0010) if button == "right" else (0x0002, 0x0004)
        for i in range(max(1, clicks)):
            mouse.check()
            emit(Input(0, Payload(mouse=MouseInput(flags=down_flag))))
            time.sleep(0.025)
            emit(Input(0, Payload(mouse=MouseInput(flags=up_flag))))
            if i + 1 < clicks:
                time.sleep(0.04)
        time.sleep(0.04)

    def move(self, px: int, py: int, *, hwnd: int, stop: threading.Event, tolerance: int) -> None:
        mouse = self._make_mouse(hwnd, stop, tolerance)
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
        mouse = self._make_mouse(hwnd, stop, tolerance, budget_s=8.0)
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
    ) -> None:
        from app.windows_mouse import Input, MouseInput, Payload, emit

        mouse = self._make_mouse(hwnd, stop, tolerance)
        self._move_fast(mouse, (px, py))
        mouse.check()
        # DWORD mask for signed wheel delta in Win32 MOUSEINPUT.mouseData
        data = wheel_delta & 0xFFFFFFFF
        emit(Input(0, Payload(mouse=MouseInput(data=data, flags=0x0800))))
        time.sleep(0.03)

    def type_text(self, text: str, *, hwnd: int, stop: threading.Event, tolerance: int) -> None:
        mouse = self._make_mouse(hwnd, stop, tolerance, budget_s=10.0)
        mouse.type_text(text)

    def press_keys(self, vks: Tuple[int, ...], *, hwnd: int, stop: threading.Event, tolerance: int) -> None:
        from app.windows_mouse import Input, KeyboardInput, Payload, emit

        mouse = self._make_mouse(hwnd, stop, tolerance)
        events = [
            Input(1, Payload(key=KeyboardInput(key=vk, flags=flags)))
            for flags, seq in ((0, vks), (2, reversed(vks)))
            for vk in seq
        ]
        mouse.check()
        emit(*events)
        time.sleep(0.03)

    def open_app(self, app_name: str, *, stop: threading.Event) -> str:
        from app.windows_direct import app_id

        if stop.is_set():
            raise RuntimeError("Stopped.")
        resolved_name, ident = app_id(app_name)
        if stop.is_set():
            raise RuntimeError("Stopped.")
        os.startfile("shell:AppsFolder\\" + ident)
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
        cursor_tolerance_px: int = DEFAULT_CURSOR_TOLERANCE_PX,
        settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
        settle_poll_s: float = DEFAULT_SETTLE_POLL_S,
        pixel_change_threshold: float = DEFAULT_PIXEL_CHANGE_THRESHOLD,
    ) -> None:
        self.driver = driver or Win32InputDriver()
        self.pointer_callback = pointer_callback
        self.confirm_risky = confirm_risky
        self.quick_frame_fn = quick_frame_fn
        self.cursor_tolerance_px = max(0, int(cursor_tolerance_px))
        self.settle_timeout_s = max(0.0, float(settle_timeout_s))
        self.settle_poll_s = max(0.01, float(settle_poll_s))
        self.pixel_change_threshold = float(pixel_change_threshold)

    def _pointer(self, kind: str, data: object = None) -> None:
        if self.pointer_callback is not None:
            try:
                self.pointer_callback(kind, data)
            except Exception:
                pass

    def _resolve_target_px(self, action: AgentAction, obs: AgentObservation) -> Tuple[int, int]:
        if obs.frame is None:
            raise ValueError("Observation has no ScreenFrame for coordinate grounding")
        if action.target_id is not None:
            for node in obs.nodes:
                if node.id == action.target_id:
                    cx, cy = node.center
                    return norm_to_screen(cx, cy, obs.frame)
            raise ValueError(f"Unknown UI anchor @{action.target_id}")
        if action.x is None or action.y is None:
            raise ValueError(f"Action {action.op} missing target coordinates")
        return norm_to_screen(action.x, action.y, obs.frame)

    def _verify_settle(
        self,
        obs: AgentObservation,
        before_hwnd: int,
        stop: threading.Event,
    ) -> Tuple[float, bool]:
        """Early-exit verification waiting briefly for a visual or focus change."""
        if self.settle_timeout_s <= 0:
            return 0.0, False
        before_phash = obs.frame.phash if obs.frame is not None else ""
        rect = obs.frame.monitor_rect if obs.frame is not None else None
        deadline = time.monotonic() + self.settle_timeout_s
        last_delta = 0.0
        while not stop.is_set():
            now_hwnd = self.driver.foreground_hwnd()
            focus_changed = bool(before_hwnd and now_hwnd and now_hwnd != before_hwnd)
            if self.quick_frame_fn is not None:
                try:
                    probe = self.quick_frame_fn(rect=rect, hwnd=now_hwnd or obs.hwnd)
                    last_delta = float(getattr(probe, "delta_pct", 0.0))
                    phash_changed = bool(before_phash and getattr(probe, "phash", "") != before_phash)
                    if focus_changed or last_delta >= self.pixel_change_threshold or phash_changed:
                        return max(last_delta, 1.0 if phash_changed and last_delta == 0.0 else last_delta), focus_changed
                except Exception:
                    pass
            elif focus_changed:
                return 0.0, True
            if time.monotonic() >= deadline:
                break
            if stop.wait(self.settle_poll_s):
                break
        return last_delta, False

    def execute(
        self,
        action: AgentAction,
        obs: AgentObservation,
        stop: threading.Event,
        *,
        verify_settle: bool = True,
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
            ms = max(MIN_WAIT_MS, min(MAX_WAIT_MS, int(action.ms or 250)))
            if stop.wait(ms / 1000.0):
                return done_receipt("stopped", "Wait interrupted")
            return done_receipt("ok", f"Waited {ms} ms")

        before_hwnd = self.driver.foreground_hwnd() or obs.hwnd
        tol = self.cursor_tolerance_px

        try:
            if op in ("click", "double", "right"):
                px, py = self._resolve_target_px(action, obs)
                self._pointer("aim", (px, py))
                self.driver.click(
                    px,
                    py,
                    button="right" if op == "right" else "left",
                    clicks=2 if op == "double" else 1,
                    hwnd=obs.hwnd,
                    stop=stop,
                    tolerance=tol,
                )
            elif op == "move":
                px, py = self._resolve_target_px(action, obs)
                self._pointer("aim", (px, py))
                self.driver.move(px, py, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "drag":
                if obs.frame is None or None in (action.x, action.y, action.x2, action.y2):
                    raise ValueError("drag requires ScreenFrame and x,y,x2,y2")
                x1, y1 = norm_to_screen(action.x, action.y, obs.frame)
                x2, y2 = norm_to_screen(action.x2, action.y2, obs.frame)
                self._pointer("follow", None)
                self.driver.drag(x1, y1, x2, y2, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "scroll":
                px, py = self._resolve_target_px(action, obs)
                raw_dy = int(action.dy or 0)
                wheel_delta = raw_dy * 120 if abs(raw_dy) <= 20 else raw_dy
                self._pointer("aim", (px, py))
                self.driver.scroll(px, py, wheel_delta, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "type":
                self._pointer("follow", None)
                self.driver.type_text(action.text, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "key":
                vks = resolve_vk_chord(action.keys)
                self.driver.press_keys(vks, hwnd=obs.hwnd, stop=stop, tolerance=tol)
            elif op == "open":
                self._pointer("hide", None)
                resolved = self.driver.open_app(action.text, stop=stop)
                delta, focused = self._verify_settle(obs, before_hwnd, stop) if verify_settle else (0.0, False)
                return done_receipt("changed" if (focused or delta >= self.pixel_change_threshold) else "ok",
                                    f"Opened {resolved}", delta, focused)
            elif op == "url":
                self._pointer("hide", None)
                self.driver.open_url(action.text, stop=stop)
                delta, focused = self._verify_settle(obs, before_hwnd, stop) if verify_settle else (0.0, False)
                return done_receipt("changed" if (focused or delta >= self.pixel_change_threshold) else "ok",
                                    f"Opened {action.text}", delta, focused)
            else:
                return done_receipt("failed", f"Unsupported op: {op}")
        except Exception as exc:
            self._pointer("hide", None)
            if stop.is_set():
                return done_receipt("stopped", str(exc) or "Stopped")
            return done_receipt("failed", str(exc) or type(exc).__name__)

        if stop.is_set():
            self._pointer("hide", None)
            return done_receipt("stopped", "Interrupted during actuation")

        if not verify_settle or op == "move":
            return done_receipt("ok", f"Dispatched {op}")

        delta, focused = self._verify_settle(obs, before_hwnd, stop)
        if stop.is_set():
            self._pointer("hide", None)
            return done_receipt("stopped", "Interrupted during verification")

        if focused or delta >= self.pixel_change_threshold:
            return done_receipt("changed", f"Verified {op}", delta, focused)
        # If no visual probe was wired, report "ok" (dispatch-only) rather than false "unchanged".
        if self.quick_frame_fn is None:
            return done_receipt("ok", f"Dispatched {op}", delta, focused)
        return done_receipt("unchanged", f"No visual change after {op}", delta, focused)
