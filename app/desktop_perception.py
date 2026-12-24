"""Fast real-time Windows desktop perception: DPI-aware capture + bounded UIA.

Provides:
  - Per-Monitor v2 DPI awareness (`enable_dpi_awareness`) so Win32, UIA, capture,
    and SendInput share one physical coordinate space.
  - Fast screen capture (`ScreenCapturer`) using `mss` if installed else
    `PIL.ImageGrab`, snapped to 16px multiples (default 960x544 API / 640x384 local),
    JPEG Q80, fast pixel-diff `delta_pct`, and 64-bit difference `phash`.
  - `BoundedUiaScanner`: persistent COM STA worker thread with a 250 ms soft budget
    returning top-K (<=24) visible enabled interactive `UiNode` anchors with password
    redaction, NEVER throwing "Too many controls" on dense web pages.
  - Optional Set-of-Marks (`annotate_som`) frame overlay helper.
"""
from __future__ import annotations

import base64
from collections import deque
import ctypes as ct
from ctypes import wintypes as w
import io
import queue
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageGrab

from cua_protocol import (
    AgentObservation,
    ScreenFrame,
    StepSummary,
    UiNode,
    screen_to_norm,
)

API_TARGET_SIZE = (960, 544)
LOCAL_TARGET_SIZE = (640, 384)
DEFAULT_JPEG_QUALITY = 80
DEFAULT_UIA_BUDGET_S = 0.25
DEFAULT_MAX_UI_NODES = 24
DEFAULT_MAX_UIA_VISITED = 450

_INTERACTIVE_ROLES = {
    "ButtonControl": "button",
    "HyperlinkControl": "link",
    "TabItemControl": "tab",
    "ListItemControl": "item",
    "TreeItemControl": "item",
    "DataItemControl": "item",
    "MenuItemControl": "menu",
    "EditControl": "field",
    "DocumentControl": "field",
    "ComboBoxControl": "combo",
    "CheckBoxControl": "checkbox",
    "RadioButtonControl": "radio",
    "SliderControl": "slider",
    "SplitButtonControl": "button",
}

_ROLE_PRIORITY = {
    "button": 5,
    "field": 5,
    "link": 4,
    "tab": 4,
    "menu": 4,
    "combo": 4,
    "checkbox": 3,
    "radio": 3,
    "item": 3,
    "slider": 2,
}

_dpi_initialized = False


def enable_dpi_awareness() -> bool:
    """Enable Per-Monitor v2 DPI awareness on Windows safely (idempotent)."""
    global _dpi_initialized
    if _dpi_initialized:
        return True
    try:
        user32 = ct.WinDLL("user32", use_last_error=True)
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = (w.HANDLE,)
        fn.restype = w.BOOL
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == -4
        fn(ct.c_void_p(-4))
        _dpi_initialized = True
        return True
    except (AttributeError, OSError):
        return False


def monitor_dpi_scale(hwnd: int = 0) -> float:
    """Return DPI scale factor for `hwnd` (1.0 == 96 DPI)."""
    try:
        user32 = ct.WinDLL("user32", use_last_error=True)
        if hwnd:
            fn = user32.GetDpiForWindow
            fn.argtypes = (w.HWND,)
            fn.restype = w.UINT
            dpi = fn(hwnd)
            if dpi > 0:
                return round(dpi / 96.0, 3)
        fn_sys = user32.GetDpiForSystem
        fn_sys.argtypes = ()
        fn_sys.restype = w.UINT
        dpi = fn_sys()
        if dpi > 0:
            return round(dpi / 96.0, 3)
    except (AttributeError, OSError):
        pass
    return 1.0


def primary_monitor_rect(hwnd: int = 0) -> Tuple[int, int, int, int]:
    """Return physical (left, top, right, bottom) of the monitor hosting `hwnd`."""
    try:
        user32 = ct.WinDLL("user32", use_last_error=True)

        class MonitorInfo(ct.Structure):
            _fields_ = [
                ("cbSize", w.DWORD),
                ("rcMonitor", w.RECT),
                ("rcWork", w.RECT),
                ("dwFlags", w.DWORD),
            ]

        if hwnd:
            mfw = user32.MonitorFromWindow
            mfw.argtypes = (w.HWND, w.DWORD)
            mfw.restype = w.HANDLE
            hmon = mfw(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
            if hmon:
                info = MonitorInfo()
                info.cbSize = ct.sizeof(MonitorInfo)
                gmi = user32.GetMonitorInfoW
                gmi.argtypes = (w.HANDLE, ct.POINTER(MonitorInfo))
                gmi.restype = w.BOOL
                if gmi(hmon, ct.byref(info)):
                    r = info.rcMonitor
                    if r.right > r.left and r.bottom > r.top:
                        return int(r.left), int(r.top), int(r.right), int(r.bottom)
        gsm = user32.GetSystemMetrics
        gsm.argtypes = (ct.c_int,)
        gsm.restype = ct.c_int
        w_px = gsm(0)
        h_px = gsm(1)
        if w_px > 0 and h_px > 0:
            return 0, 0, int(w_px), int(h_px)
    except (AttributeError, OSError):
        pass
    return 0, 0, 1920, 1080


def snap_dim(value: int, multiple: int = 16, minimum: int = 64) -> int:
    """Snap a pixel dimension down/nearest to a ViT-friendly patch multiple."""
    snapped = max(minimum, int(round(value / multiple) * multiple))
    return snapped


def fit_snapped_size(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    multiple: int = 16,
) -> Tuple[int, int]:
    """Compute resized dimensions fitting within (target_w, target_h), snapped to `multiple`."""
    if src_w <= 0 or src_h <= 0:
        return snap_dim(target_w, multiple), snap_dim(target_h, multiple)
    scale = min(target_w / src_w, target_h / src_h, 1.0)
    out_w = snap_dim(max(multiple, int(round(src_w * scale))), multiple)
    out_h = snap_dim(max(multiple, int(round(src_h * scale))), multiple)
    return min(out_w, snap_dim(target_w, multiple)), min(out_h, snap_dim(target_h, multiple))


def _thumb_gray(image: Image.Image) -> np.ndarray:
    small = image.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.int16)


def compute_frame_delta(prev_thumb: Optional[np.ndarray], curr_thumb: np.ndarray, threshold: int = 12) -> float:
    """Percentage [0.0..100.0] of pixels whose luminance changed above `threshold`."""
    if prev_thumb is None or prev_thumb.shape != curr_thumb.shape:
        return 100.0
    diff = np.abs(curr_thumb - prev_thumb) > threshold
    return round(float(np.mean(diff) * 100.0), 2)


def compute_phash(image: Image.Image) -> str:
    """Fast 64-bit difference hash (dHash) returned as 16 lowercase hex chars."""
    tiny = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def encode_jpeg_b64(image: Image.Image, quality: int = DEFAULT_JPEG_QUALITY) -> str:
    """Encode an RGB PIL image as JPEG base64."""
    buf = io.BytesIO()
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    rgb.save(buf, format="JPEG", quality=int(quality), optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def annotate_som(image: Image.Image, nodes: Sequence[UiNode]) -> Image.Image:
    """Draw compact Set-of-Marks @id badges onto a copy of `image` (never mutates live screen)."""
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w_img, h_img = annotated.size
    for node in nodes:
        x1, y1, x2, y2 = node.box
        px1 = round(x1 * (w_img - 1) / 1000)
        py1 = round(y1 * (h_img - 1) / 1000)
        px2 = round(x2 * (w_img - 1) / 1000)
        py2 = round(y2 * (h_img - 1) / 1000)
        draw.rectangle((px1, py1, px2, py2), outline="#00e5c0", width=1)
        label = f"@{node.id}"
        tw = 6 * len(label) + 6
        th = 13
        bx1 = max(0, min(w_img - tw, px1))
        by1 = max(0, min(h_img - th, py1 - th if py1 >= th else py1))
        draw.rectangle((bx1, by1, bx1 + tw, by1 + th), fill="#091c30", outline="#00e5c0")
        draw.text((bx1 + 3, by1 + 1), label, fill="#ffffff")
    return annotated


class ScreenCapturer:
    """Fast DPI-aware screen capturer using `mss` if available else `PIL.ImageGrab`."""

    def __init__(
        self,
        target_size: Tuple[int, int] = API_TARGET_SIZE,
        *,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        grab_fn: Optional[Callable[[Tuple[int, int, int, int]], Image.Image]] = None,
    ) -> None:
        enable_dpi_awareness()
        self.target_size = (snap_dim(target_size[0]), snap_dim(target_size[1]))
        self.jpeg_quality = int(jpeg_quality)
        self._grab_fn = grab_fn
        self._mss = None
        self._mss_lock = threading.Lock()
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_rect: Optional[Tuple[int, int, int, int]] = None
        if grab_fn is None:
            try:
                import mss  # type: ignore
                self._mss = mss.mss()
            except Exception:
                self._mss = None

    def _grab_raw(self, rect: Tuple[int, int, int, int]) -> Image.Image:
        if self._grab_fn is not None:
            return self._grab_fn(rect)
        left, top, right, bottom = rect
        width = max(1, right - left)
        height = max(1, bottom - top)
        if self._mss is not None:
            with self._mss_lock:
                if self._mss is not None:
                    shot = self._mss.grab({"left": left, "top": top, "width": width, "height": height})
                    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        return ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True).convert("RGB")

    def capture(
        self,
        rect: Optional[Tuple[int, int, int, int]] = None,
        *,
        hwnd: int = 0,
        dpi_scale: Optional[float] = None,
        som_nodes: Sequence[UiNode] = (),
        update_reference: bool = True,
    ) -> ScreenFrame:
        """Grab, snap-resize, compute pixel delta & phash, and JPEG-encode one frame."""
        monitor_rect = rect or primary_monitor_rect(hwnd)
        raw = self._grab_raw(monitor_rect)
        out_w, out_h = fit_snapped_size(raw.width, raw.height, self.target_size[0], self.target_size[1], 16)
        resized = raw if (raw.width, raw.height) == (out_w, out_h) else raw.resize((out_w, out_h), Image.Resampling.BILINEAR)
        thumb = _thumb_gray(resized)
        prev = self._prev_thumb if self._prev_rect == monitor_rect else None
        delta_pct = compute_frame_delta(prev, thumb)
        if update_reference:
            self._prev_thumb = thumb
            self._prev_rect = monitor_rect
        phash = compute_phash(resized)
        to_encode = annotate_som(resized, som_nodes) if som_nodes else resized
        jpeg_b64 = encode_jpeg_b64(to_encode, quality=self.jpeg_quality)
        scale = monitor_dpi_scale(hwnd) if dpi_scale is None else float(dpi_scale)
        return ScreenFrame(
            jpeg_b64=jpeg_b64,
            width=out_w,
            height=out_h,
            monitor_rect=monitor_rect,
            dpi_scale=scale,
            ts=time.monotonic(),
            phash=phash,
            delta_pct=delta_pct,
        )

    def reset_delta(self) -> None:
        self._prev_thumb = None
        self._prev_rect = None

    def close(self) -> None:
        with self._mss_lock:
            if self._mss is not None:
                try:
                    self._mss.close()
                except Exception:
                    pass
                self._mss = None


class BoundedUiaScanner:
    """Persistent COM STA worker scanning top-K visible interactive controls within a soft budget.

    Never throws "Too many controls" on large web/Electron windows: stops cleanly
    when `budget_s` or `max_visited` is reached and ranks the best <= `max_nodes`
    interactive controls.
    """

    def __init__(
        self,
        *,
        max_nodes: int = DEFAULT_MAX_UI_NODES,
        budget_s: float = DEFAULT_UIA_BUDGET_S,
        max_visited: int = DEFAULT_MAX_UIA_VISITED,
        scan_fn: Optional[Callable[[int, Tuple[int, int, int, int], int, float], Tuple[UiNode, ...]]] = None,
    ) -> None:
        self.max_nodes = max(1, int(max_nodes))
        self.budget_s = max(0.02, float(budget_s))
        self.max_visited = max(50, int(max_visited))
        self._scan_fn = scan_fn
        self._requests: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._closed = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if scan_fn is None:
            self._thread = threading.Thread(target=self._worker, name="cua-uia-sta", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        try:
            import uiautomation as u
        except Exception:
            while not self._closed.is_set():
                req = self._requests.get()
                if req is None:
                    return
                _, _, _, _, reply = req
                reply.put(())
            return

        with u.UIAutomationInitializerInThread():
            while not self._closed.is_set():
                req = self._requests.get()
                if req is None:
                    return
                hwnd, rect, max_nodes, budget_s, reply = req
                try:
                    nodes = self._scan_uia(u, hwnd, rect, max_nodes, budget_s)
                except Exception:
                    nodes = ()
                reply.put(nodes)

    def _scan_uia(
        self,
        u,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        max_nodes: int,
        budget_s: float,
    ) -> Tuple[UiNode, ...]:
        if not hwnd:
            return ()
        root = u.ControlFromHandle(hwnd)
        if not root:
            return ()
        m_left, m_top, m_right, m_bottom = rect
        deadline = time.monotonic() + budget_s
        pending = deque([(root, "", 0)])
        raw_candidates: List[Tuple[int, int, int, str, str, Tuple[int, int, int, int], Tuple[str, ...], str, str]] = []
        seen_boxes = set()
        visited = 0

        while pending and visited < self.max_visited and time.monotonic() < deadline:
            ctrl, parent_name, depth = pending.popleft()
            visited += 1
            try:
                if depth > 0 and ctrl.IsOffscreen:
                    continue
                ctype = ctrl.ControlTypeName
                is_pwd = bool(ctrl.IsPassword)
                enabled = bool(ctrl.IsEnabled)
                role = _INTERACTIVE_ROLES.get(ctype)
                name = ""
                if not is_pwd:
                    name = (ctrl.Name or "").strip()[:80]
                if role and enabled:
                    br = ctrl.BoundingRectangle
                    x1 = max(m_left, int(br.left))
                    y1 = max(m_top, int(br.top))
                    x2 = min(m_right, int(br.right))
                    y2 = min(m_bottom, int(br.bottom))
                    if x2 - x1 >= 4 and y2 - y1 >= 4:
                        nx1, ny1 = screen_to_norm(x1, y1, rect)
                        nx2, ny2 = screen_to_norm(x2, y2, rect)
                        if nx2 > nx1 and ny2 > ny1:
                            box_key = (role, name.casefold(), nx1 // 4, ny1 // 4, nx2 // 4, ny2 // 4)
                            if box_key not in seen_boxes:
                                seen_boxes.add(box_key)
                                states: List[str] = []
                                focused = bool(ctrl.HasKeyboardFocus)
                                if focused:
                                    states.append("focused")
                                if is_pwd:
                                    states.append("password")
                                if role == "field":
                                    states.append("editable")
                                priority = _ROLE_PRIORITY.get(role, 1)
                                if focused:
                                    priority += 4
                                if name:
                                    priority += 2
                                # Prefer named controls or focused/editable fields.
                                if name or role == "field" or is_pwd:
                                    raw_candidates.append(
                                        (priority, ny1, nx1, role, name, (nx1, ny1, nx2, ny2), tuple(states), "", parent_name)
                                    )
                # Traverse children unless inside an edit field or past safe depth.
                if role != "field" and depth < 32:
                    next_parent = name if (name and ctype in ("GroupControl", "PaneControl", "ListControl", "ToolBarControl", "MenuControl")) else parent_name
                    for child in ctrl.GetChildren():
                        if time.monotonic() >= deadline:
                            break
                        pending.append((child, next_parent, depth + 1))
            except Exception:
                continue

        # Sort by priority desc, then reading order (top-to-bottom, left-to-right).
        raw_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen = raw_candidates[:max_nodes]
        # Re-sort chosen controls in reading order so @1..@K flow top-to-bottom visually.
        chosen.sort(key=lambda item: (item[1], item[2]))
        return tuple(
            UiNode(
                id=idx,
                role=role,
                name=name,
                box=box,
                states=states,
                value=value,
                parent=parent,
            )
            for idx, (_, _, _, role, name, box, states, value, parent) in enumerate(chosen, 1)
        )

    def scan(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        *,
        max_nodes: Optional[int] = None,
        budget_s: Optional[float] = None,
    ) -> Tuple[UiNode, ...]:
        """Return up to `max_nodes` interactive UiNodes within `budget_s` (never raises on dense trees)."""
        limit = self.max_nodes if max_nodes is None else max(1, int(max_nodes))
        budget = self.budget_s if budget_s is None else max(0.02, float(budget_s))
        if self._scan_fn is not None:
            try:
                nodes = self._scan_fn(hwnd, rect, limit, budget)
                return tuple(nodes[:limit])
            except Exception:
                return ()
        if self._closed.is_set() or not hwnd:
            return ()
        reply: "queue.Queue[Tuple[UiNode, ...]]" = queue.Queue(maxsize=1)
        self._requests.put((hwnd, rect, limit, budget, reply))
        try:
            return reply.get(timeout=budget + 0.15)
        except queue.Empty:
            return ()

    def close(self) -> None:
        if not self._closed.is_set():
            self._closed.set()
            self._requests.put(None)
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=1.0)


class DesktopPerception:
    """Unified real-time observation producer combining fast capture and bounded UIA."""

    def __init__(
        self,
        *,
        target_size: Tuple[int, int] = API_TARGET_SIZE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        max_ui_nodes: int = DEFAULT_MAX_UI_NODES,
        uia_budget_s: float = DEFAULT_UIA_BUDGET_S,
        capturer: Optional[ScreenCapturer] = None,
        scanner: Optional[BoundedUiaScanner] = None,
        window_info_fn: Optional[Callable[[], Tuple[int, str, str, Tuple[int, int, int, int], Tuple[int, int], str]]] = None,
    ) -> None:
        enable_dpi_awareness()
        self.capturer = capturer or ScreenCapturer(target_size=target_size, jpeg_quality=jpeg_quality)
        self.scanner = scanner or BoundedUiaScanner(max_nodes=max_ui_nodes, budget_s=uia_budget_s)
        self._window_info_fn = window_info_fn
        self._observer = None

    def _read_window_info(self) -> Tuple[int, str, str, Tuple[int, int, int, int], Tuple[int, int], str]:
        if self._window_info_fn is not None:
            return self._window_info_fn()
        from app.windows_mouse import cursor, foreground, identity
        from app.windows_observer import WindowObserver, capture_target, executable

        if self._observer is None:
            self._observer = WindowObserver()
        hwnd = foreground()
        bound = None
        if hwnd:
            try:
                pid, title, _ = identity(hwnd)
                bound = (pid, title)
            except RuntimeError:
                hwnd = 0
        if not hwnd:
            target = capture_target()
            if target:
                hwnd, bound = target
        app_exe = "desktop"
        title = ""
        target_tag = ""
        if hwnd and bound:
            title = bound[1]
            try:
                app_exe = executable(bound)
            except Exception:
                app_exe = "unknown"
            try:
                target_tag = self._observer.snapshot(hwnd).target_tag
            except Exception:
                target_tag = ""
        rect = primary_monitor_rect(hwnd)
        try:
            cur_px = cursor()
        except Exception:
            cur_px = (rect[0], rect[1])
        return hwnd, app_exe, title, rect, cur_px, target_tag

    def capture(
        self,
        goal: str,
        *,
        turn_id: str = "turn-0",
        epoch: int = 0,
        step: int = 1,
        max_steps: int = 15,
        history: Sequence[StepSummary] = (),
        include_ui: bool = True,
        som: bool = False,
    ) -> AgentObservation:
        """Capture one unified observation (screen frame + bounded UIA anchors + metadata)."""
        hwnd, app_exe, title, rect, cur_px, target_tag = self._read_window_info()
        cursor_norm = screen_to_norm(cur_px[0], cur_px[1], rect)

        # Overlap bounded UIA scan with screen capture when Som isn't needed before encoding,
        # or run UIA first when SoM overlay must be painted onto the JPEG.
        nodes: Tuple[UiNode, ...] = ()
        if include_ui and som:
            nodes = self.scanner.scan(hwnd, rect)
            frame = self.capturer.capture(rect=rect, hwnd=hwnd, som_nodes=nodes)
        elif include_ui:
            result_box: List[Tuple[UiNode, ...]] = []
            t = threading.Thread(
                target=lambda: result_box.append(self.scanner.scan(hwnd, rect)),
                daemon=True,
            )
            t.start()
            frame = self.capturer.capture(rect=rect, hwnd=hwnd)
            t.join(timeout=self.scanner.budget_s + 0.15)
            nodes = result_box[0] if result_box else ()
        else:
            frame = self.capturer.capture(rect=rect, hwnd=hwnd)

        return AgentObservation(
            turn_id=turn_id,
            epoch=epoch,
            step=step,
            max_steps=max_steps,
            goal=goal,
            app_exe=app_exe,
            window_title=title,
            cursor_norm=cursor_norm,
            frame=frame,
            nodes=nodes,
            history=tuple(history),
            delta_pct=frame.delta_pct,
            hwnd=hwnd,
            target_tag=target_tag,
        )

    def quick_frame(self, rect: Optional[Tuple[int, int, int, int]] = None, *, hwnd: int = 0) -> ScreenFrame:
        """Capture a lightweight frame without mutating the turn-to-turn reference thumbnail."""
        return self.capturer.capture(rect=rect, hwnd=hwnd, update_reference=False)

    def reset(self) -> None:
        self.capturer.reset_delta()

    def close(self) -> None:
        self.scanner.close()
        self.capturer.close()
