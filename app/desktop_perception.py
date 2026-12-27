"""Fast real-time Windows desktop perception: DPI-aware capture + bounded UIA.

Provides:
  - Per-Monitor v2 DPI awareness (`enable_dpi_awareness`) so Win32, UIA, capture,
    and SendInput share one physical coordinate space.
  - Fast screen capture (`ScreenCapturer`) using `mss` if installed (thread-local)
    else `PIL.ImageGrab`, model-aware `smart_resize` (`VisionProfile`), Lanczos
    resampling, JPEG Q88 4:4:4 (or PNG), pixel-diff `delta_pct`, and 64-bit dHash.
  - `BoundedUiaScanner`: persistent COM STA worker thread with a split 250 ms soft
    budget returning top-K (<=24) visible enabled interactive `UiNode` anchors with
    states/values and password redaction, NEVER throwing "Too many controls".
  - Optional Set-of-Marks (`annotate_som`) frame overlay helper.
"""
from __future__ import annotations

import base64
from collections import deque
import ctypes as ct
from ctypes import wintypes as w
from dataclasses import dataclass, replace
import io
import math
import os
import queue
import re
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple
import warnings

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
DEFAULT_JPEG_QUALITY = 88
DEFAULT_UIA_BUDGET_S = 0.25
DEFAULT_MAX_UI_NODES = 24
DEFAULT_MAX_UIA_VISITED = 450


@dataclass(frozen=True)
class QuickProbe:
    """Zero-encode lightweight frame snapshot for sub-10ms settle verification."""

    thumb_gray: np.ndarray
    phash: str
    monitor_rect: Tuple[int, int, int, int]
    ts: float
    delta_pct: float = 0.0
    roi_delta_pct: float = 0.0
    tile_grid: Optional[np.ndarray] = None
    raw_pil: Optional[Image.Image] = None


@dataclass(frozen=True)
class _CachedControlRef:
    """Lightweight live control reference for native UIA pattern invocation."""

    hwnd: int
    runtime_id: Tuple[int, ...]
    role: str
    name: str
    box: Tuple[int, int, int, int]
    patterns: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VisionProfile:
    """Model-family image resizing and encoding profile."""

    name: str
    factor: int
    min_pixels: int
    max_pixels: int
    max_edge: Optional[int] = None
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    image_format: str = "jpeg"
    jpeg_subsampling: int = 0

    def target_size_for(self, src_w: int, src_h: int) -> Tuple[int, int]:
        return smart_resize(
            src_w,
            src_h,
            factor=self.factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            max_edge=self.max_edge,
        )

    def estimate_tokens(self, width: int, height: int) -> int:
        f = max(1, int(self.factor))
        return max(0, (int(width) // f) * (int(height) // f))


DESKFORGE_VISION_PROFILE = VisionProfile(
    name="deskforge",
    factor=32,
    min_pixels=262_144,
    max_pixels=1_327_104,  # 1536x864 on 16:9 (1,296 tokens, 0.00% AR error)
    max_edge=None,
    jpeg_quality=88,
    image_format="jpeg",
)

DESKFORGE_CPU_VIT_PROFILE = VisionProfile(
    name="deskforge-cpu",
    factor=32,
    min_pixels=204_800,
    max_pixels=589_824,  # 1024x576 on 16:9 (576 tokens, 0.00% AR error)
    max_edge=None,
    jpeg_quality=88,
    image_format="jpeg",
)

LOCAL_9B_VISION_PROFILE = VisionProfile(
    name="local-9b",
    factor=32,
    min_pixels=204_800,
    max_pixels=589_824,  # 1024x576 on 16:9 (576 tokens, 0.00% AR error)
    max_edge=None,
    jpeg_quality=88,
    image_format="jpeg",
)

MISTRAL_VISION_PROFILE = VisionProfile(
    name="mistral",
    factor=28,
    min_pixels=196_000,
    max_pixels=940_000,  # 1288x728 on 16:9 (1,196 tokens, 0.49% AR error)
    max_edge=1540,
    jpeg_quality=88,
    image_format="jpeg",
)

MISTRAL_ROUTINE_PROFILE = replace(MISTRAL_VISION_PROFILE, name="mistral-routine", max_pixels=565_000)

# Keep full detail for reading, precision work and recovery.
_ROUTINE_ACTION = re.compile(
    r"^(?:please[, ]+)?(?:click|double[ -]click|right[ -]click|open|launch|switch to|"
    r"scroll|go to|navigate to|press|focus|select|move to)\s+", re.I,
)
_NEEDS_DETAIL = re.compile(
    r"\b(?:read|small|tiny|icon|text|field|form|answer|resume|cv|type|write|"
    r"extract|compare|find|draw|drag|then|until|and)\b", re.I,
)


def routine_action(goal: str) -> bool:
    goal = goal.strip()
    return bool(len(goal) <= 90 and _ROUTINE_ACTION.match(goal) and not _NEEDS_DETAIL.search(goal))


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
        if bool(fn(ct.c_void_p(-4))):
            _dpi_initialized = True
            return True
        if ct.get_last_error() == 5:  # ERROR_ACCESS_DENIED: already set for process
            _dpi_initialized = True
            return True
    except (AttributeError, OSError):
        pass
    try:
        shcore = ct.WinDLL("shcore", use_last_error=True)
        sfa = shcore.SetProcessDpiAwareness
        sfa.argtypes = (ct.c_int,)
        sfa.restype = ct.c_long
        hr = sfa(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        if hr == 0 or hr == -2147024891:  # S_OK or E_ACCESSDENIED (already set)
            _dpi_initialized = True
            return True
    except (AttributeError, OSError):
        pass
    try:
        user32 = ct.WinDLL("user32", use_last_error=True)
        spd = user32.SetProcessDPIAware
        spd.argtypes = ()
        spd.restype = w.BOOL
        if bool(spd()):
            _dpi_initialized = True
            return True
    except (AttributeError, OSError):
        pass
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
        else:
            pt = w.POINT()
            gcp = user32.GetCursorPos
            gcp.argtypes = (ct.POINTER(w.POINT),)
            gcp.restype = w.BOOL
            if gcp(ct.byref(pt)):
                mfp = user32.MonitorFromPoint
                mfp.argtypes = (w.POINT, w.DWORD)
                mfp.restype = w.HANDLE
                hmon = mfp(pt, 2)  # MONITOR_DEFAULTTONEAREST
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


def smart_resize(
    src_w: int,
    src_h: int,
    *,
    factor: int = 32,
    min_pixels: int = 204_800,
    max_pixels: int = 1_327_104,
    max_edge: Optional[int] = None,
) -> Tuple[int, int]:
    """Aspect-preserving patch-aligned resize with zero letterboxing.

    Finds `(w, h)` both divisible by `factor` satisfying
    `min_pixels <= w * h <= max_pixels` (and `max(w, h) <= max_edge` if set),
    polishing among valid `(w +/- factor, h +/- factor)` neighbors to minimize
    relative aspect-ratio distortion.
    """
    f = max(1, int(factor))
    min_px = max(f * f, int(min_pixels))
    max_px = max(min_px, int(max_pixels))
    if src_w <= 0 or src_h <= 0:
        # Fallback to a clean 16:9 default within max_pixels.
        src_w, src_h = 1920, 1080
    src_ar = src_w / src_h
    src_area = src_w * src_h

    no_upscale = src_area >= min_px and src_w >= f and src_h >= f
    s = 1.0
    if src_area > max_px:
        s = min(s, math.sqrt(max_px / src_area))
    elif src_area < min_px:
        s = math.sqrt(min_px / src_area)
    if max_edge is not None and max_edge > 0:
        s = min(s, int(max_edge) / max(src_w, src_h))

    if s == 1.0 and no_upscale:
        w_bar = max(f, (src_w // f) * f)
        h_bar = max(f, (src_h // f) * f)
    else:
        w_bar = max(f, int(round((src_w * s) / f)) * f)
        h_bar = max(f, int(round((src_h * s) / f)) * f)
        if no_upscale:
            w_bar = min(w_bar, (src_w // f) * f)
            h_bar = min(h_bar, (src_h // f) * f)

    def _valid(cw: int, ch: int) -> bool:
        if cw < f or ch < f:
            return False
        if cw % f != 0 or ch % f != 0:
            return False
        if no_upscale and (cw > src_w or ch > src_h):
            return False
        area = cw * ch
        if area < min_px or area > max_px:
            return False
        if max_edge is not None and max_edge > 0 and max(cw, ch) > int(max_edge):
            return False
        return True

    if w_bar * h_bar > max_px:
        beta = math.sqrt((w_bar * h_bar) / max_px)
        w_bar = max(f, int(math.floor((w_bar / beta) / f)) * f)
        h_bar = max(f, int(math.floor((h_bar / beta) / f)) * f)
    if max_edge is not None and max_edge > 0 and max(w_bar, h_bar) > int(max_edge):
        edge_s = int(max_edge) / max(w_bar, h_bar)
        w_bar = max(f, int(math.floor((w_bar * edge_s) / f)) * f)
        h_bar = max(f, int(math.floor((h_bar * edge_s) / f)) * f)
    while w_bar * h_bar < min_px:
        next_w = w_bar + f
        next_h = h_bar + f
        cand_w_ok = next_w * h_bar <= max_px and (max_edge is None or next_w <= int(max_edge))
        cand_h_ok = w_bar * next_h <= max_px and (max_edge is None or next_h <= int(max_edge))
        if not cand_w_ok and not cand_h_ok:
            break
        err_w = abs((next_w / h_bar) - src_ar) if cand_w_ok else float("inf")
        err_h = abs((w_bar / next_h) - src_ar) if cand_h_ok else float("inf")
        if err_w <= err_h:
            w_bar = next_w
        else:
            h_bar = next_h

    # Aspect-ratio neighbor polish among the 3x3 factor grid around (w_bar, h_bar).
    candidates = [
        (w_bar + dw, h_bar + dh)
        for dw in (-f, 0, f)
        for dh in (-f, 0, f)
        if _valid(w_bar + dw, h_bar + dh)
    ]
    if candidates:
        best_w, best_h = min(
            candidates,
            key=lambda wh: (abs((wh[0] / wh[1]) - src_ar) / src_ar, -(wh[0] * wh[1])),
        )
        return int(best_w), int(best_h)
    return int(w_bar), int(h_bar)


def _thumb_gray(image: Image.Image) -> np.ndarray:
    small = image.convert("L").resize((128, 72), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.int16)


def compute_frame_delta(prev_thumb: Optional[np.ndarray], curr_thumb: np.ndarray, threshold: int = 12) -> float:
    """Percentage [0.0..100.0] of pixels whose luminance changed above `threshold`."""
    if prev_thumb is None or prev_thumb.shape != curr_thumb.shape:
        return 100.0
    diff = np.abs(curr_thumb - prev_thumb) > threshold
    return round(float(np.mean(diff) * 100.0), 2)


def _compute_tile_grid(thumb_gray: np.ndarray, tiles_x: int = 16, tiles_y: int = 9) -> np.ndarray:
    """Downsample 128x72 luma array into a compact (tiles_y, tiles_x) mean grid."""
    h, w = thumb_gray.shape[:2]
    ty = max(1, h // tiles_y)
    tx = max(1, w // tiles_x)
    cropped = thumb_gray[: ty * tiles_y, : tx * tiles_x]
    return cropped.reshape(tiles_y, ty, tiles_x, tx).mean(axis=(1, 3)).astype(np.int16)


def compute_phash(image: Image.Image) -> str:
    """Fast 64-bit difference hash (dHash) returned as 16 lowercase hex chars."""
    tiny = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def encode_jpeg_b64(
    image: Image.Image,
    quality: int = DEFAULT_JPEG_QUALITY,
    *,
    subsampling: int = 0,
) -> str:
    """Encode an RGB PIL image as JPEG base64 (default 4:4:4 chroma for sharp UI text)."""
    buf = io.BytesIO()
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    rgb.save(buf, format="JPEG", quality=int(quality), subsampling=int(subsampling), optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_png_b64(image: Image.Image) -> str:
    """Encode an RGB PIL image as lossless PNG base64."""
    buf = io.BytesIO()
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    rgb.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_frame_b64(
    image: Image.Image,
    *,
    image_format: str = "jpeg",
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    jpeg_subsampling: int = 0,
) -> Tuple[str, str]:
    """Encode a PIL frame returning `(base64_str, mime_type)`."""
    fmt = (image_format or "jpeg").strip().lower()
    if fmt == "png":
        return encode_png_b64(image), "image/png"
    return encode_jpeg_b64(image, quality=jpeg_quality, subsampling=jpeg_subsampling), "image/jpeg"


def annotate_retry_marker(image: Image.Image, norm_xy: Tuple[int, int]) -> Image.Image:
    """Draw a high-contrast red crosshair ring at the previous missed click location."""
    marked = image.copy().convert("RGB")
    draw = ImageDraw.Draw(marked)
    w_img, h_img = marked.size
    nx = max(0, min(1000, int(norm_xy[0])))
    ny = max(0, min(1000, int(norm_xy[1])))
    cx = round(nx * (w_img - 1) / 1000)
    cy = round(ny * (h_img - 1) / 1000)
    r = max(10, min(18, round(min(w_img, h_img) * 0.02)))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline="#ff2d2d", width=2)
    arm = r + 5
    draw.line((cx - arm, cy, cx - r // 2, cy), fill="#ff2d2d", width=2)
    draw.line((cx + r // 2, cy, cx + arm, cy), fill="#ff2d2d", width=2)
    draw.line((cx, cy - arm, cx, cy - r // 2), fill="#ff2d2d", width=2)
    draw.line((cx, cy + r // 2, cx, cy + arm), fill="#ff2d2d", width=2)
    return marked


def diff_ui_nodes(before: Sequence[UiNode], after: Sequence[UiNode], *, max_chars: int = 140) -> str:
    """Compute a compact structural ScreenReceipt diff between two UIA node lists."""
    def _key(n: UiNode) -> Tuple[str, str]:
        return (n.role, (n.name or "").strip())

    def _fmt(n: UiNode) -> str:
        nm = (n.name or "").strip()[:20]
        return f'{n.role} "{nm}"' if nm else n.role

    before_map: dict[Tuple[str, str], UiNode] = {}
    after_map: dict[Tuple[str, str], UiNode] = {}
    for n in before or ():
        if n.name or n.role == "field":
            before_map.setdefault(_key(n), n)
    for n in after or ():
        if n.name or n.role == "field":
            after_map.setdefault(_key(n), n)

    added = [_fmt(n) for k, n in after_map.items() if k not in before_map]
    removed = [_fmt(n) for k, n in before_map.items() if k not in after_map]
    changed = []
    for k, an in after_map.items():
        bn = before_map.get(k)
        if bn is None:
            continue
        if an.states != bn.states or an.value != bn.value:
            delta_bits = []
            new_s = set(an.states) - set(bn.states)
            if new_s:
                delta_bits.append(",".join(sorted(new_s)))
            if an.value != bn.value and an.value:
                delta_bits.append(f'val="{an.value[:16]}"')
            if delta_bits:
                changed.append(f"{_fmt(an)} ({'; '.join(delta_bits)})")

    parts = []
    if added:
        parts.append("+[" + ", ".join(added[:3]) + "]")
    if removed:
        parts.append("-[" + ", ".join(removed[:3]) + "]")
    if changed:
        parts.append("chg: " + ", ".join(changed[:2]))
    if not parts:
        return ""
    summary = "UI: " + "; ".join(parts)
    if len(summary) > max_chars:
        return summary[: max_chars - 1].rstrip() + "…"
    return summary


class _StableNodeIdTracker:
    """Assigns monotonic, turn-stable @id values in 1..99 (matching RIL_GBNF)."""

    def __init__(self) -> None:
        self._ids: dict[tuple, int] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._ids.clear()
        self._next_id = 1

    def assign(self, key: tuple) -> int:
        existing = self._ids.get(key)
        if existing is not None:
            return existing
        if self._next_id > 99:
            # Compact by reclaiming stale slot starting from 1.
            used = set(self._ids.values())
            for cand in range(1, 100):
                if cand not in used:
                    self._ids[key] = cand
                    return cand
            self._ids.clear()
            self._next_id = 1
        assigned = self._next_id
        self._next_id += 1
        self._ids[key] = assigned
        return assigned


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
    """Fast DPI-aware screen capturer using thread-local `mss` if available else `PIL.ImageGrab`."""

    def __init__(
        self,
        target_size: Tuple[int, int] = API_TARGET_SIZE,
        *,
        jpeg_quality: Optional[int] = None,
        profile: Optional[VisionProfile] = None,
        image_format: Optional[str] = None,
        grab_fn: Optional[Callable[[Tuple[int, int, int, int]], Image.Image]] = None,
    ) -> None:
        enable_dpi_awareness()
        self.profile = profile
        self.target_size = (snap_dim(target_size[0]), snap_dim(target_size[1]))
        if jpeg_quality is not None:
            self.jpeg_quality = int(jpeg_quality)
        elif profile is not None:
            self.jpeg_quality = int(profile.jpeg_quality)
        else:
            self.jpeg_quality = DEFAULT_JPEG_QUALITY
        if image_format is not None:
            self.image_format = image_format.strip().lower()
        elif profile is not None:
            self.image_format = profile.image_format.strip().lower()
        else:
            self.image_format = "jpeg"
        self._grab_fn = grab_fn
        self._mss_local = threading.local()
        self._mss_instances: List[object] = []
        self._mss_lock = threading.Lock()
        self._closed = False
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_rect: Optional[Tuple[int, int, int, int]] = None
        self._last_settled_pil: Optional[Image.Image] = None
        self._last_settled_rect: Optional[Tuple[int, int, int, int]] = None
        self._last_settled_ts: float = 0.0

    def _get_thread_mss(self):
        if self._closed:
            return None
        inst = getattr(self._mss_local, "inst", None)
        if inst is not None:
            return inst
        try:
            import mss  # type: ignore
            inst = mss.mss()
        except Exception:
            self._mss_local.inst = None
            return None
        with self._mss_lock:
            if self._closed:
                try:
                    inst.close()
                except Exception:
                    pass
                self._mss_local.inst = None
                return None
            self._mss_local.inst = inst
            self._mss_instances.append(inst)
        return inst

    def _grab_raw(self, rect: Tuple[int, int, int, int]) -> Image.Image:
        if self._grab_fn is not None:
            return self._grab_fn(rect)
        left, top, right, bottom = rect
        width = max(1, right - left)
        height = max(1, bottom - top)
        inst = self._get_thread_mss()
        if inst is not None:
            shot = inst.grab({"left": left, "top": top, "width": width, "height": height})
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        return ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True).convert("RGB")

    def capture_raw_thumb(
        self,
        rect: Optional[Tuple[int, int, int, int]] = None,
        *,
        hwnd: int = 0,
        cache_settled: bool = False,
        clear_settled: bool = False,
    ) -> QuickProbe:
        """Zero-encode lightweight frame probe for fast dirty-region settle checks."""
        monitor_rect = rect or primary_monitor_rect(hwnd)
        raw = self._grab_raw(monitor_rect)
        now = time.monotonic()
        thumb = _thumb_gray(raw)
        tile_grid = _compute_tile_grid(thumb)
        prev = self._prev_thumb if self._prev_rect == monitor_rect else None
        delta_pct = compute_frame_delta(prev, thumb)
        phash = compute_phash(raw)
        if clear_settled:
            self._last_settled_pil = None
            self._last_settled_rect = None
            self._last_settled_ts = 0.0
        elif cache_settled:
            self._last_settled_pil = raw
            self._last_settled_rect = monitor_rect
            self._last_settled_ts = now
        return QuickProbe(
            thumb_gray=thumb,
            phash=phash,
            monitor_rect=monitor_rect,
            ts=now,
            delta_pct=delta_pct,
            tile_grid=tile_grid,
            raw_pil=raw,
        )

    def capture(
        self,
        rect: Optional[Tuple[int, int, int, int]] = None,
        *,
        hwnd: int = 0,
        dpi_scale: Optional[float] = None,
        som_nodes: Sequence[UiNode] = (),
        update_reference: bool = True,
        retry_marker_norm: Optional[Tuple[int, int]] = None,
        quality_override: Optional[int] = None,
        subsampling_override: Optional[int] = None,
        reuse_settled_max_s: float = 0.15,
        resize_profile: Optional[VisionProfile] = None,
        resolve_overlay: Optional[Callable[[], Tuple[Sequence[UiNode], bool]]] = None,
    ) -> ScreenFrame:
        """Grab, Lanczos-resize, compute pixel delta & phash, and encode one frame."""
        monitor_rect = rect or primary_monitor_rect(hwnd)
        now = time.monotonic()
        if (
            self._grab_fn is None
            and reuse_settled_max_s > 0
            and self._last_settled_pil is not None
            and self._last_settled_rect == monitor_rect
            and (now - self._last_settled_ts) <= reuse_settled_max_s
        ):
            raw = self._last_settled_pil
            now = self._last_settled_ts
        else:
            raw = self._grab_raw(monitor_rect)
        # Only explicitly settled probes can be reused, once. A regular capture
        # must never act as the post-input verification frame.
        self._last_settled_pil = None
        expected_w = max(1, monitor_rect[2] - monitor_rect[0])
        expected_h = max(1, monitor_rect[3] - monitor_rect[1])
        src_size = (int(raw.width), int(raw.height))
        if self._grab_fn is None and src_size != (expected_w, expected_h):
            warnings.warn(
                f"Capture size {src_size} does not match monitor_rect size {(expected_w, expected_h)}; "
                "DPI virtualization may be active.",
                RuntimeWarning,
                stacklevel=2,
            )
        profile = resize_profile or self.profile
        if profile is not None:
            out_w, out_h = profile.target_size_for(raw.width, raw.height)
        else:
            out_w, out_h = fit_snapped_size(raw.width, raw.height, self.target_size[0], self.target_size[1], 16)
        resized = (
            raw
            if (raw.width, raw.height) == (out_w, out_h)
            else raw.resize((out_w, out_h), Image.Resampling.LANCZOS)
        )
        thumb = _thumb_gray(resized)
        prev = self._prev_thumb if self._prev_rect == monitor_rect else None
        delta_pct = compute_frame_delta(prev, thumb)
        if update_reference:
            self._prev_thumb = thumb
            self._prev_rect = monitor_rect
        phash = compute_phash(resized)
        if resolve_overlay is not None:
            som_nodes, compact = resolve_overlay()
            if compact:
                quality_override, subsampling_override = 76, 2
        to_encode = annotate_som(resized, som_nodes) if som_nodes else resized
        if retry_marker_norm is not None:
            to_encode = annotate_retry_marker(to_encode, retry_marker_norm)
        eff_q = self.jpeg_quality if quality_override is None else int(quality_override)
        eff_sub = (
            getattr(self.profile, "jpeg_subsampling", 0)
            if subsampling_override is None
            else int(subsampling_override)
        )
        data_b64, mime_type = encode_frame_b64(
            to_encode,
            image_format=self.image_format,
            jpeg_quality=eff_q,
            jpeg_subsampling=eff_sub,
        )
        scale = monitor_dpi_scale(hwnd) if dpi_scale is None else float(dpi_scale)
        return ScreenFrame(
            jpeg_b64=data_b64,
            width=out_w,
            height=out_h,
            monitor_rect=monitor_rect,
            dpi_scale=scale,
            ts=now,
            phash=phash,
            delta_pct=delta_pct,
            mime_type=mime_type,
            src_size=src_size,
        )

    def reset_delta(self) -> None:
        self._prev_thumb = None
        self._prev_rect = None
        self._last_settled_pil = None
        self._last_settled_rect = None
        self._last_settled_ts = 0.0

    def scan_visible_texts(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        *,
        exclude_top_px: int = 0,
        budget_s: float = 0.16,
    ) -> Tuple[str, ...]:
        """Return visible on-screen UIA content texts inside `rect` within `budget_s`."""
        if self._closed.is_set() or not hwnd or self._scan_fn is not None:
            return ()
        budget = max(0.03, float(budget_s))
        reply: "queue.Queue[Tuple[str, ...]]" = queue.Queue(maxsize=1)
        self._requests.put(("__texts__", hwnd, rect, int(exclude_top_px), budget, reply))
        try:
            return reply.get(timeout=budget + 0.15)
        except queue.Empty:
            return ()

    def close(self) -> None:
        with self._mss_lock:
            self._closed = True
            instances = list(self._mss_instances)
            self._mss_instances.clear()
        for inst in instances:
            try:
                inst.close()
            except Exception:
                pass
        self._mss_local = threading.local()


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
        self._id_tracker = _StableNodeIdTracker()
        self._control_refs: dict[int, _CachedControlRef] = {}
        self._refs_lock = threading.Lock()
        self._uia = None
        self._uiac = None
        self._sta_elements: dict[int, object] = {}
        self._requests: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._closed = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if scan_fn is None:
            self._thread = threading.Thread(target=self._worker, name="cua-uia-sta", daemon=True)
            self._thread.start()

    def reset_ids(self) -> None:
        self._id_tracker.reset()
        with self._refs_lock:
            self._control_refs.clear()

    def get_control_ref(self, node_id: int) -> Optional[_CachedControlRef]:
        with self._refs_lock:
            return self._control_refs.get(int(node_id))

    @staticmethod
    def _same_pid_popups(hwnd: int, limit: int = 3) -> List[int]:
        """Return visible top-level popup/menu HWNDs sharing PID with `hwnd`."""
        if not hwnd:
            return []
        try:
            user32 = ct.WinDLL("user32", use_last_error=True)
            target_pid = w.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ct.byref(target_pid))
            if not target_pid.value:
                return []
            found: List[int] = []
            cb_type = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)

            @cb_type
            def _enum(h, _):
                if len(found) >= limit:
                    return False
                if h == hwnd or not user32.IsWindowVisible(h):
                    return True
                pid = w.DWORD()
                user32.GetWindowThreadProcessId(h, ct.byref(pid))
                if pid.value != target_pid.value:
                    return True
                cls_buf = ct.create_unicode_buffer(64)
                user32.GetClassNameW(h, cls_buf, len(cls_buf))
                cls_name = cls_buf.value
                # Focus on menus, dialogs, dropdowns, toolbars.
                ex_style = int(user32.GetWindowLongW(h, -20) or 0)
                if cls_name == "#32768" or (ex_style & 0x00000080) or user32.GetWindow(h, 4) == hwnd:
                    found.append(int(h))
                return True

            user32.EnumWindows(_enum, 0)
            return found
        except Exception:
            return []

    @staticmethod
    def _label_beside(
        box: Tuple[int, int, int, int],
        text_labels: Sequence[Tuple[str, Tuple[int, int, int, int]]],
    ) -> str:
        """Find a nearby static text label for an unnamed field/combo (Benson LabelBeside)."""
        x1, y1, x2, y2 = box
        best_dist = float("inf")
        best_name = ""
        for label, (lx1, ly1, lx2, ly2) in text_labels:
            # Same horizontal row, to the left within 160 norm px.
            v_overlap = min(y2, ly2) - max(y1, ly1)
            if v_overlap >= 4 and lx2 <= x1 + 6:
                dist = x1 - lx2
                if 0 <= dist <= 160 and dist < best_dist:
                    best_dist = dist
                    best_name = label
            # Directly above within 40 norm px.
            elif abs(lx1 - x1) <= 45 and ly2 <= y1 + 4:
                dist = (y1 - ly2) + 20
                if 0 <= (y1 - ly2) <= 40 and dist < best_dist:
                    best_dist = dist
                    best_name = label
        return best_name

    def _finalize_candidates(
        self,
        hwnd: int,
        raw_candidates: list,
        max_nodes: int,
        text_labels: Sequence[Tuple[str, Tuple[int, int, int, int]]] = (),
        *,
        store_sta_elements: bool = False,
    ) -> Tuple[UiNode, ...]:
        """Rank, apply LabelBeside, sort in reading order, and assign stable 1..99 IDs."""
        raw_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen = raw_candidates[:max_nodes]
        chosen.sort(key=lambda item: (item[1], item[2]))
        nodes: List[UiNode] = []
        refs: dict[int, _CachedControlRef] = {}
        sta_els: dict[int, object] = {}
        for item in chosen:
            priority, ny1, nx1, role, name, box, states, value, parent_name = item[:9]
            rid = item[9] if len(item) > 9 else ()
            patterns = item[10] if len(item) > 10 else ()
            item_hwnd = item[11] if len(item) > 11 else hwnd
            live_el = item[12] if len(item) > 12 else None
            if not name and role in ("field", "combo") and text_labels:
                inferred = self._label_beside(box, text_labels)
                if inferred:
                    name = inferred[:80]
            if rid:
                stable_key = (item_hwnd, rid)
            else:
                stable_key = (item_hwnd, role, name.casefold(), box[0] // 8, box[1] // 8)
            nid = self._id_tracker.assign(stable_key)
            # Avoid accidental duplicate IDs inside a single frame.
            while nid in refs and len(refs) < 99:
                nid = (nid % 99) + 1
            nodes.append(
                UiNode(
                    id=nid,
                    role=role,
                    name=name,
                    box=box,
                    states=states,
                    value=value,
                    parent=parent_name,
                )
            )
            refs[nid] = _CachedControlRef(
                hwnd=item_hwnd,
                runtime_id=rid,
                role=role,
                name=name,
                box=box,
                patterns=patterns,
            )
            if store_sta_elements and live_el is not None:
                sta_els[nid] = live_el
        if store_sta_elements:
            self._sta_elements = sta_els
        with self._refs_lock:
            self._control_refs = refs
        return tuple(nodes)

    def _ensure_uia_com(self, budget_s: float):
        """Lazily initialize and cache CUIAutomation8 on the persistent STA worker thread."""
        if self._uia is not None and self._uiac is not None:
            return self._uia, self._uiac
        try:
            import comtypes.client  # type: ignore
            from comtypes.gen import UIAutomationClient as uiac  # type: ignore
        except Exception:
            import comtypes.client  # type: ignore
            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as uiac  # type: ignore
        uia = comtypes.client.CreateObject(
            "{e22ad333-b25f-460c-83d0-0581107395c9}",
            interface=uiac.IUIAutomation,
        )
        try:
            uia2 = uia.QueryInterface(uiac.IUIAutomation2)
            uia2.TransactionTimeout = int(max(500, min(2500, budget_s * 4000)))
            uia2.ConnectionTimeout = 1000
            try:
                uia2.AutoSetFocus = 0
            except Exception:
                pass
        except Exception:
            pass
        self._uia = uia
        self._uiac = uiac
        return uia, uiac

    def _scan_uia_cached(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        max_nodes: int,
        budget_s: float,
    ) -> Optional[Tuple[UiNode, ...]]:
        """Single-call batched CUIAutomation8 BuildUpdatedCache tree read (0 per-node IPC)."""
        try:
            uia, _uiac = self._ensure_uia_com(budget_s)
        except Exception:
            return None
        try:
            cache_req = uia.CreateCacheRequest()
            cache_req.TreeScope = 7  # Element | Children | Descendants
            # IMPORTANT: Do NOT filter out IsOffscreen==True at TreeFilter level —
            # WinUI/XAML containers (e.g. Shell_TrayWnd) report IsOffscreen=True even
            # when their visible child buttons are on-screen!
            cache_req.TreeFilter = uia.ControlViewCondition

            for prop_id in (
                30003,  # ControlType
                30005,  # Name
                30001,  # BoundingRectangle
                30010,  # IsEnabled
                30022,  # IsOffscreen
                30019,  # IsPassword
                30008,  # HasKeyboardFocus
                30000,  # RuntimeId
                30045,  # ValueValue
                30128,  # ToggleToggleState
                30079,  # SelectionItemIsSelected
                30070,  # ExpandCollapseExpandCollapseState
                30031,  # IsInvokePatternAvailable
                30041,  # IsTogglePatternAvailable
                30036,  # IsSelectionItemPatternAvailable
                30028,  # IsExpandCollapsePatternAvailable
                30043,  # IsValuePatternAvailable
            ):
                try:
                    cache_req.AddProperty(prop_id)
                except Exception:
                    pass

            type_map = {
                50000: "button",
                50005: "link",
                50019: "tab",
                50007: "item",
                50024: "item",
                50029: "item",
                50011: "menu",
                50004: "field",
                50030: "field",
                50003: "combo",
                50002: "checkbox",
                50013: "radio",
                50015: "slider",
                50031: "button",
            }
            m_left, m_top, m_right, m_bottom = rect
            deadline = time.monotonic() + budget_s
            raw_candidates: list = []
            text_labels: List[Tuple[str, Tuple[int, int, int, int]]] = []
            seen_boxes = set()
            visited = 0
            max_cached_visited = max(self.max_visited, 1500)
            self._sta_elements = {}

            def _is_true(val) -> bool:
                return (val is True) or (type(val) is int and val != 0)

            def _as_int(val) -> Optional[int]:
                return val if (isinstance(val, int) and not isinstance(val, bool)) else None

            target_hwnds = [hwnd, *self._same_pid_popups(hwnd, limit=3)]
            for scan_hwnd in target_hwnds:
                if time.monotonic() >= deadline or visited >= max_cached_visited:
                    break
                try:
                    root = uia.ElementFromHandleBuildCache(scan_hwnd, cache_req)
                except Exception:
                    continue
                if not root:
                    continue
                stack = [(root, "", 0)]
                while stack and visited < max_cached_visited and time.monotonic() < deadline:
                    el, parent_name, depth = stack.pop()
                    visited += 1
                    try:
                        is_offscreen = _is_true(el.CachedIsOffscreen)
                        cid = int(el.CachedControlType)
                        is_pwd = _is_true(el.CachedIsPassword)
                        enabled = _is_true(el.CachedIsEnabled)
                        focused = _is_true(el.CachedHasKeyboardFocus)
                        name = "" if is_pwd else (el.CachedName or "").strip()[:80]
                        br = el.CachedBoundingRectangle
                        x1 = max(m_left, int(br.left))
                        y1 = max(m_top, int(br.top))
                        x2 = min(m_right, int(br.right))
                        y2 = min(m_bottom, int(br.bottom))
                        if not is_offscreen and cid == 50020 and name and x2 > x1 and y2 > y1:  # TextControl
                            nx1, ny1 = screen_to_norm(x1, y1, rect)
                            nx2, ny2 = screen_to_norm(x2, y2, rect)
                            if nx2 > nx1 and ny2 > ny1:
                                text_labels.append((name, (nx1, ny1, nx2, ny2)))
                        role = type_map.get(cid)
                        if not is_offscreen and role and enabled and (x2 - x1 >= 4) and (y2 - y1 >= 4):
                            nx1, ny1 = screen_to_norm(x1, y1, rect)
                            nx2, ny2 = screen_to_norm(x2, y2, rect)
                            if nx2 > nx1 and ny2 > ny1:
                                box_key = (role, name.casefold(), nx1 // 4, ny1 // 4, nx2 // 4, ny2 // 4)
                                if box_key not in seen_boxes:
                                    seen_boxes.add(box_key)
                                    states: List[str] = []
                                    value = ""
                                    patterns: List[str] = []
                                    if cid == 50030:
                                        states.append("document")
                                    if focused:
                                        states.append("focused")
                                    if is_pwd:
                                        states.append("password")
                                    if role == "field":
                                        states.append("editable")
                                    try:
                                        if _is_true(el.GetCachedPropertyValue(30031)):
                                            patterns.append("invoke")
                                        if _is_true(el.GetCachedPropertyValue(30041)):
                                            patterns.append("toggle")
                                            ts = _as_int(el.GetCachedPropertyValue(30128))
                                            if ts == 1:
                                                states.append("checked")
                                            elif ts == 0:
                                                states.append("unchecked")
                                        if _is_true(el.GetCachedPropertyValue(30036)):
                                            patterns.append("select")
                                            if _is_true(el.GetCachedPropertyValue(30079)):
                                                states.append("selected")
                                        if _is_true(el.GetCachedPropertyValue(30028)):
                                            patterns.append("expand")
                                            es = _as_int(el.GetCachedPropertyValue(30070))
                                            if es == 1:
                                                states.append("expanded")
                                            elif es == 0:
                                                states.append("collapsed")
                                        if not is_pwd and role in ("field", "combo", "slider") and _is_true(el.GetCachedPropertyValue(30043)):
                                            raw_val = el.GetCachedPropertyValue(30045)
                                            if isinstance(raw_val, str):
                                                cleaned = " ".join(raw_val.split())
                                                if cleaned:
                                                    value = cleaned[:32]
                                    except Exception:
                                        pass
                                    try:
                                        raw_rid = el.GetCachedPropertyValue(30000)
                                        rid = tuple(int(v) for v in raw_rid) if raw_rid else ()
                                    except Exception:
                                        rid = ()
                                    priority = _ROLE_PRIORITY.get(role, 1)
                                    if focused:
                                        priority += 4
                                    if "selected" in states:
                                        priority += 1
                                    if name:
                                        priority += 2
                                    if scan_hwnd != hwnd:
                                        priority += 2  # Prioritize active popup/menu controls!
                                    if name or role == "field" or is_pwd:
                                        raw_candidates.append(
                                            (priority, ny1, nx1, role, name, (nx1, ny1, nx2, ny2), tuple(states), value, parent_name, rid, tuple(patterns), scan_hwnd, el)
                                        )
                        # Always traverse cached children even if container reported IsOffscreen=True.
                        if cid != 50004 and not is_pwd and depth < 32:
                            next_parent = (
                                name if (name and cid in (50026, 50033, 50008, 50021, 50009)) else parent_name
                            )
                            children = el.GetCachedChildren()
                            if children:
                                for idx in range(children.Length - 1, -1, -1):
                                    stack.append((children.GetElement(idx), next_parent, depth + 1))
                    except Exception:
                        continue
            if not raw_candidates:
                return None
            return self._finalize_candidates(hwnd, raw_candidates, max_nodes, text_labels, store_sta_elements=True)
        except Exception:
            return None

    def _invoke_on_sta(self, node: UiNode, obs: AgentObservation) -> Tuple[bool, str]:
        """Direct native UIA pattern invocation using STA-cached live COM element (0 ms search)."""
        ref = self.get_control_ref(node.id)
        if ref is None or not ref.runtime_id:
            return False, "No cached RuntimeId"
        if ref.role in ("field", "link", "slider"):
            return False, f"Skipping UIA invoke for {ref.role}"
        if (ref.name, ref.role, ref.box) != (node.name, node.role, node.box):
            return False, "UIA target changed"
        el = self._sta_elements.get(node.id)
        if el is None or self._uiac is None:
            return False, "No cached live element"
        try:
            if not bool(el.CurrentIsEnabled):
                return False, "Live control disabled"
            live_rid = tuple(int(v) for v in (el.GetRuntimeId() or ()))
            if live_rid != ref.runtime_id:
                return False, "Live control identity changed"
            uiac = self._uiac
            try:
                if bool(el.CurrentIsOffscreen):
                    raw_sip = el.GetCurrentPattern(10017)  # ScrollItemPattern
                    if raw_sip:
                        sip = raw_sip.QueryInterface(uiac.IUIAutomationScrollItemPattern)
                        sip.ScrollIntoView()
            except Exception:
                pass

            def _try_toggle() -> bool:
                raw_pat = el.GetCurrentPattern(10015)  # TogglePattern
                if not raw_pat:
                    return False
                pat = raw_pat.QueryInterface(uiac.IUIAutomationTogglePattern)
                pat.Toggle()
                return True

            def _try_select() -> bool:
                raw_pat = el.GetCurrentPattern(10010)  # SelectionItemPattern
                if not raw_pat:
                    return False
                pat = raw_pat.QueryInterface(uiac.IUIAutomationSelectionItemPattern)
                pat.Select()
                return True

            def _try_expand() -> bool:
                raw_pat = el.GetCurrentPattern(10005)  # ExpandCollapsePattern
                if not raw_pat:
                    return False
                pat = raw_pat.QueryInterface(uiac.IUIAutomationExpandCollapsePattern)
                if int(pat.CurrentExpandCollapseState) == 0:
                    pat.Expand()
                else:
                    pat.Collapse()
                return True

            def _try_invoke() -> bool:
                raw_pat = el.GetCurrentPattern(10000)  # InvokePattern
                if not raw_pat:
                    return False
                pat = raw_pat.QueryInterface(uiac.IUIAutomationInvokePattern)
                pat.Invoke()
                return True

            if ref.role == "checkbox" and _try_toggle():
                return True, f"UIA Toggle '{ref.name or ref.role}'"
            if ref.role in ("tab", "radio", "item") and _try_select():
                return True, f"UIA Select '{ref.name or ref.role}'"
            if ref.role in ("menu", "combo") and _try_expand():
                return True, f"UIA ExpandCollapse '{ref.name or ref.role}'"
            if _try_invoke():
                return True, f"UIA Invoke '{ref.name or ref.role}'"
            if ref.role == "button" and _try_toggle():
                return True, f"UIA Toggle '{ref.name or ref.role}'"
            return False, "No supported UIA action pattern"
        except Exception as exc:
            return False, str(exc) or "UIA invoke failed"

    def try_invoke_node(self, node: UiNode, obs: AgentObservation, *, timeout_s: float = 0.25) -> Tuple[bool, str]:
        """Request native UIA pattern invocation on the persistent STA worker thread."""
        if self._closed.is_set() or self._scan_fn is not None:
            return False, "UIA invoke unavailable"
        ref = self.get_control_ref(node.id)
        if ref is None or not ref.runtime_id:
            return False, "No cached RuntimeId"
        if ref.role in ("field", "link", "slider"):
            return False, f"Skipping UIA invoke for {ref.role}"
        reply: "queue.Queue[Tuple[bool, str]]" = queue.Queue(maxsize=1)
        self._requests.put(("__invoke__", node, obs, reply))
        try:
            return reply.get(timeout=timeout_s)
        except queue.Empty:
            return False, "UIA invoke timed out"

    def _worker(self) -> None:
        try:
            import uiautomation as u
        except Exception:
            while not self._closed.is_set():
                req = self._requests.get()
                if req is None:
                    return
                if req[0] == "__invoke__":
                    req[3].put((False, "uiautomation unavailable"))
                elif req[0] == "__texts__":
                    req[5].put(())
                else:
                    req[4].put(())
            return

        with u.UIAutomationInitializerInThread():
            while not self._closed.is_set():
                req = self._requests.get()
                if req is None:
                    return
                if req[0] == "__invoke__":
                    _, node, obs, reply = req
                    try:
                        reply.put(self._invoke_on_sta(node, obs))
                    except Exception as exc:
                        reply.put((False, str(exc)))
                    continue
                if req[0] == "__texts__":
                    _, hwnd, rect, exclude_top_px, budget_s, reply = req
                    try:
                        reply.put(self._scan_visible_texts_on_sta(hwnd, rect, exclude_top_px, budget_s))
                    except Exception:
                        reply.put(())
                    continue
                hwnd, rect, max_nodes, budget_s, reply = req
                try:
                    cached = self._scan_uia_cached(hwnd, rect, max_nodes, budget_s)
                    nodes = cached if cached is not None else self._scan_uia(u, hwnd, rect, max_nodes, budget_s)
                except Exception:
                    nodes = ()
                reply.put(nodes)

    def _scan_visible_texts_on_sta(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        exclude_top_px: int,
        budget_s: float,
    ) -> Tuple[str, ...]:
        """Single-IPC cached UIA scan returning visible content text strings inside viewport."""
        if not hwnd:
            return ()
        try:
            uia, _uiac = self._ensure_uia_com(budget_s)
        except Exception:
            return ()
        try:
            cache_req = uia.CreateCacheRequest()
            cache_req.TreeScope = 7  # Element | Children | Descendants
            cache_req.TreeFilter = uia.ControlViewCondition
            for prop_id in (30003, 30005, 30001, 30022, 30019, 30043, 30045):
                try:
                    cache_req.AddProperty(prop_id)
                except Exception:
                    pass
            root = uia.ElementFromHandleBuildCache(hwnd, cache_req)
            if not root:
                return ()
            m_left, m_top, m_right, m_bottom = rect
            # Resolve actual window top so exclude_top_px clips browser tabs/address bar accurately.
            win_top = m_top
            try:
                rbr = root.CachedBoundingRectangle
                if int(rbr.bottom) > int(rbr.top):
                    win_top = max(m_top, int(rbr.top))
            except Exception:
                pass
            content_top = win_top + max(0, int(exclude_top_px))
            deadline = time.monotonic() + budget_s
            texts: List[str] = []
            seen: set[str] = set()
            visited = 0
            max_visited = max(self.max_visited, 1800)

            def _is_true(val) -> bool:
                return (val is True) or (type(val) is int and val != 0)

            stack = [(root, 0)]
            while stack and visited < max_visited and time.monotonic() < deadline:
                el, depth = stack.pop()
                visited += 1
                try:
                    is_offscreen = _is_true(el.CachedIsOffscreen)
                    cid = int(el.CachedControlType)
                    is_pwd = _is_true(el.CachedIsPassword)
                    if not is_offscreen and not is_pwd and cid != 50019:  # skip TabItemControl
                        br = el.CachedBoundingRectangle
                        x1, y1, x2, y2 = int(br.left), int(br.top), int(br.right), int(br.bottom)
                        # Require element to intersect the visible content viewport below browser chrome.
                        if (
                            x2 > m_left
                            and x1 < m_right
                            and y2 > content_top
                            and y1 < m_bottom
                            and (x2 - x1) >= 2
                            and (y2 - y1) >= 2
                        ):
                            name = " ".join((el.CachedName or "").split()).strip()
                            if name and len(name) >= 2:
                                short = name[:160]
                                key = short.casefold()
                                if key not in seen:
                                    seen.add(key)
                                    texts.append(short)
                            if cid in (50004, 50030):  # Edit / Document value
                                try:
                                    if _is_true(el.GetCachedPropertyValue(30043)):
                                        val = el.GetCachedPropertyValue(30045)
                                        if isinstance(val, str):
                                            vclean = " ".join(val.split()).strip()[:120]
                                            if vclean and vclean.casefold() not in seen:
                                                seen.add(vclean.casefold())
                                                texts.append(vclean)
                                except Exception:
                                    pass
                    if depth < 36 and cid != 50019:
                        children = el.GetCachedChildren()
                        if children:
                            for idx in range(children.Length - 1, -1, -1):
                                stack.append((children.GetElement(idx), depth + 1))
                except Exception:
                    continue
            return tuple(texts)
        except Exception:
            return ()

    @staticmethod
    def _read_control_states_and_value(ctrl, role: str, is_pwd: bool, focused: bool) -> Tuple[Tuple[str, ...], str]:
        states: List[str] = []
        value = ""
        if focused:
            states.append("focused")
        if is_pwd:
            states.append("password")
        if role == "field":
            states.append("editable")
        try:
            sel = ctrl.GetSelectionItemPattern()
            if sel is not None and bool(sel.IsSelected):
                states.append("selected")
        except Exception:
            pass
        try:
            tog = ctrl.GetTogglePattern()
            if tog is not None:
                tstate = tog.ToggleState
                if tstate == 1:
                    states.append("checked")
                elif tstate == 0:
                    states.append("unchecked")
        except Exception:
            pass
        try:
            exp = ctrl.GetExpandCollapsePattern()
            if exp is not None:
                estate = exp.ExpandCollapseState
                if estate == 1:
                    states.append("expanded")
                elif estate == 0:
                    states.append("collapsed")
        except Exception:
            pass
        if not is_pwd and role in ("field", "combo", "slider"):
            try:
                vp = ctrl.GetValuePattern()
                if vp is not None:
                    raw_val = vp.Value
                    if isinstance(raw_val, str):
                        cleaned = " ".join(raw_val.split())
                        if cleaned:
                            value = cleaned[:32]
            except Exception:
                pass
        return tuple(states), value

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
        now = time.monotonic()
        deadline = now + budget_s
        # Split BFS budget: ~32% (80 ms @ 250 ms) shallow chrome, ~68% (170 ms) focused/document subtree.
        chrome_deadline = now + min(0.08, budget_s * 0.32)
        pending = deque([(root, "", 0)])
        deferred = deque()
        raw_candidates: List[Tuple[int, int, int, str, str, Tuple[int, int, int, int], Tuple[str, ...], str, str]] = []
        seen_boxes = set()
        visited = 0

        def _visit_item(ctrl, parent_name: str, depth: int, allow_deep_enqueue: bool) -> None:
            nonlocal visited
            visited += 1
            try:
                if depth > 0 and ctrl.IsOffscreen:
                    return
                ctype = ctrl.ControlTypeName
                is_pwd = bool(ctrl.IsPassword)
                enabled = bool(ctrl.IsEnabled)
                role = _INTERACTIVE_ROLES.get(ctype)
                focused = bool(ctrl.HasKeyboardFocus)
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
                                states, value = self._read_control_states_and_value(ctrl, role, is_pwd, focused)
                                if ctype == "DocumentControl":
                                    states += ("document",)
                                priority = _ROLE_PRIORITY.get(role, 1)
                                if focused:
                                    priority += 4
                                if "selected" in states:
                                    priority += 1
                                if name:
                                    priority += 2
                                # Prefer named controls or focused/editable fields.
                                if name or role == "field" or is_pwd:
                                    raw_candidates.append(
                                        (priority, ny1, nx1, role, name, (nx1, ny1, nx2, ny2), states, value, parent_name)
                                    )
                # Traverse children unless inside an edit field or past safe depth.
                if ctype != "EditControl" and not is_pwd and depth < 32:
                    next_parent = (
                        name
                        if (name and ctype in ("GroupControl", "PaneControl", "ListControl", "ToolBarControl", "MenuControl"))
                        else parent_name
                    )
                    children = ctrl.GetChildren()
                    if allow_deep_enqueue:
                        for child in children:
                            if time.monotonic() >= deadline:
                                break
                            if focused or ctype == "DocumentControl":
                                pending.appendleft((child, next_parent, depth + 1))
                            else:
                                pending.append((child, next_parent, depth + 1))
                    else:
                        for child in children:
                            if time.monotonic() >= deadline:
                                break
                            if depth + 1 <= 4:
                                pending.append((child, next_parent, depth + 1))
                            elif focused or ctype == "DocumentControl":
                                deferred.appendleft((child, next_parent, depth + 1))
                            else:
                                deferred.append((child, next_parent, depth + 1))
            except Exception:
                return

        # Phase 1: shallow chrome pass (tabs, address bars, toolbars, buttons).
        while pending and visited < self.max_visited and time.monotonic() < chrome_deadline:
            ctrl, parent_name, depth = pending.popleft()
            _visit_item(ctrl, parent_name, depth, allow_deep_enqueue=False)

        # Phase 2: remaining budget prioritized toward focused/document subtrees.
        pending.extend(deferred)
        while pending and visited < self.max_visited and time.monotonic() < deadline:
            ctrl, parent_name, depth = pending.popleft()
            _visit_item(ctrl, parent_name, depth, allow_deep_enqueue=True)

        # Sort by priority desc, then reading order (top-to-bottom, left-to-right).
        return self._finalize_candidates(hwnd, raw_candidates, max_nodes)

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

    def scan_visible_texts(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        *,
        exclude_top_px: int = 0,
        budget_s: float = 0.16,
    ) -> Tuple[str, ...]:
        """Return visible on-screen UIA content texts inside `rect` within `budget_s`."""
        if self._closed.is_set() or not hwnd or self._scan_fn is not None:
            return ()
        budget = max(0.03, float(budget_s))
        reply: "queue.Queue[Tuple[str, ...]]" = queue.Queue(maxsize=1)
        self._requests.put(("__texts__", hwnd, rect, int(exclude_top_px), budget, reply))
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
        jpeg_quality: Optional[int] = None,
        profile: Optional[VisionProfile] = None,
        image_format: Optional[str] = None,
        max_ui_nodes: Optional[int] = None,
        uia_budget_s: float = DEFAULT_UIA_BUDGET_S,
        capturer: Optional[ScreenCapturer] = None,
        scanner: Optional[BoundedUiaScanner] = None,
        window_info_fn: Optional[Callable[[], Tuple[int, str, str, Tuple[int, int, int, int], Tuple[int, int], str]]] = None,
    ) -> None:
        enable_dpi_awareness()
        self.profile = profile
        self.capturer = capturer or ScreenCapturer(
            target_size=target_size,
            jpeg_quality=jpeg_quality,
            profile=profile,
            image_format=image_format,
        )
        eff_max_nodes = (
            (48 if profile is MISTRAL_VISION_PROFILE else DEFAULT_MAX_UI_NODES)
            if max_ui_nodes is None
            else int(max_ui_nodes)
        )
        self.scanner = scanner or BoundedUiaScanner(max_nodes=eff_max_nodes, budget_s=uia_budget_s)
        self._window_info_fn = window_info_fn
        self._observer = None
        self._prewarm_cache: Optional[Tuple[float, int, str, Tuple[UiNode, ...]]] = None
        self._prewarm_lock = threading.Lock()

    @staticmethod
    def _classify_window_state(hwnd: int, app_exe: str, is_shell: bool) -> str:
        if not hwnd or is_shell or app_exe == "desktop":
            return "desktop"
        try:
            user32 = ct.WinDLL("user32", use_last_error=True)
            is_iconic = user32.IsIconic
            is_iconic.argtypes = (w.HWND,)
            is_iconic.restype = w.BOOL
            if is_iconic(hwnd):
                return "minimized"
            is_zoomed = user32.IsZoomed
            is_zoomed.argtypes = (w.HWND,)
            is_zoomed.restype = w.BOOL
            if is_zoomed(hwnd):
                return "maximized"
            get_fg = user32.GetForegroundWindow
            get_fg.argtypes = ()
            get_fg.restype = w.HWND
            if int(get_fg() or 0) == int(hwnd):
                return "focused"
        except Exception:
            pass
        return "normal"

    def _read_window_info(self) -> Tuple[int, str, str, Tuple[int, int, int, int], Tuple[int, int], str]:
        if self._window_info_fn is not None:
            return self._window_info_fn()
        from app.windows_mouse import cursor, foreground
        from app.windows_observer import WindowObserver, capture_target, executable
        try:
            from app.windows_focus import is_shell_window, safe_identity
        except Exception:
            is_shell_window = None
            safe_identity = None

        if self._observer is None:
            self._observer = WindowObserver()
        own_pid = os.getpid()
        hwnd = foreground()
        bound = None
        cls_name = ""
        if hwnd:
            try:
                if safe_identity is not None:
                    pid, title, _, cls_name = safe_identity(hwnd)
                else:
                    from app.windows_mouse import identity
                    pid, title, _ = identity(hwnd)
                if pid == own_pid:
                    hwnd = 0
                    cls_name = ""
                else:
                    bound = (pid, title)
            except RuntimeError:
                hwnd = 0
                cls_name = ""
        if not hwnd:
            cls_name = ""
            target = capture_target()
            if target:
                t_hwnd, t_bound = target
                if t_bound and t_bound[0] != own_pid:
                    hwnd, bound = t_hwnd, t_bound
        app_exe = "desktop"
        title = ""
        target_tag = ""
        if hwnd and bound:
            title = bound[1]
            shell = bool(is_shell_window(hwnd, cls_name)) if is_shell_window is not None else False
            if shell and not title:
                app_exe = "desktop"
                title = cls_name or "Desktop"
            else:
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

    def _read_window_context(self, hwnd: int, app_exe: str) -> Tuple[str, Tuple[str, ...]]:
        if self._window_info_fn is not None:
            return "", ()
        is_shell = False
        open_windows: Tuple[str, ...] = ()
        try:
            from app.windows_focus import is_shell_window, list_top_windows
            if hwnd:
                is_shell = bool(is_shell_window(hwnd))
            summaries = list_top_windows(exclude_pid=os.getpid(), max_items=6)
            formatted = []
            for s in summaries:
                label = s.exe or s.title or "app"
                if s.title and s.title.casefold() != label.casefold():
                    short_title = s.title[:28] + ("…" if len(s.title) > 28 else "")
                    formatted.append(f"{label}: {short_title} ({s.state})")
                else:
                    formatted.append(f"{label} ({s.state})")
            open_windows = tuple(formatted)
        except Exception:
            pass
        window_state = self._classify_window_state(hwnd, app_exe, is_shell)
        return window_state, open_windows

    @staticmethod
    def _focused_node_signature(nodes: Sequence[UiNode]) -> str:
        for node in nodes:
            if "focused" in node.states:
                name = node.name[:40]
                if "password" in node.states:
                    return f"{node.role} (password)"
                if node.value:
                    return f'{node.role} "{name}" val="{node.value[:24]}"'
                return f'{node.role} "{name}"'
        return ""

    def form_target_current(self, obs: AgentObservation, node: Optional[UiNode]) -> bool:
        """Recheck the blank field after inference without encoding another image."""
        try:
            hwnd, exe, title, rect, _, tag = self._read_window_info()
            if (hwnd, exe, title, tag) != (obs.hwnd, obs.app_exe, obs.window_title, obs.target_tag):
                return False
            expected = node or next((n for n in obs.nodes if "focused" in n.states), None)
            return expected is not None and expected in self.scanner.scan(hwnd, rect)
        except Exception:
            return False

    def prewarm_uia(self) -> None:
        """Speculatively warm the UIA tree on the foreground HWND during live partial speech."""
        def _run():
            try:
                hwnd, _app_exe, title, rect, _cur, _tag = self._read_window_info()
                if not hwnd:
                    return
                nodes = self.scanner.scan(hwnd, rect)
                with self._prewarm_lock:
                    self._prewarm_cache = (time.monotonic(), int(hwnd), str(title or ""), nodes)
            except Exception:
                pass

        threading.Thread(target=_run, name="cua-uia-prewarm", daemon=True).start()

    def try_invoke_node(self, node: UiNode, obs: AgentObservation) -> Tuple[bool, str]:
        """Delegate native UIA pattern invocation to the scanner STA worker."""
        fn = getattr(self.scanner, "try_invoke_node", None)
        if not callable(fn):
            return False, "UIA invoke unavailable"
        return fn(node, obs)

    def visible_texts(
        self,
        hwnd: int,
        rect: Optional[Tuple[int, int, int, int]] = None,
        *,
        app_exe: str = "",
        budget_s: float = 0.16,
    ) -> Tuple[str, ...]:
        """Return visible UIA content text strings for `hwnd`, clipping browser tab/address chrome."""
        fn = getattr(self.scanner, "scan_visible_texts", None)
        if not callable(fn) or not hwnd:
            return ()
        eff_rect = rect or primary_monitor_rect(hwnd)
        exe_low = (app_exe or "").strip().casefold()
        is_browser = exe_low in (
            "brave.exe", "chrome.exe", "msedge.exe", "firefox.exe", "opera.exe", "vivaldi.exe"
        )
        exclude_top = 115 if is_browser else 32
        try:
            return fn(hwnd, eff_rect, exclude_top_px=exclude_top, budget_s=budget_s)
        except Exception:
            return ()

    def _consume_prewarm_nodes(self, hwnd: int, title: str, max_age_s: float = 0.25) -> Optional[Tuple[UiNode, ...]]:
        with self._prewarm_lock:
            cached = self._prewarm_cache
            self._prewarm_cache = None
        if cached is None:
            return None
        ts, c_hwnd, c_title, nodes = cached
        if (time.monotonic() - ts) <= max_age_s and int(hwnd) == c_hwnd and str(title or "") == c_title:
            return nodes
        return None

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
        retry_marker_norm: Optional[Tuple[int, int]] = None,
        adaptive_quality: bool = False,
    ) -> AgentObservation:
        """Capture one unified observation (screen frame + bounded UIA anchors + metadata)."""
        hwnd, app_exe, title, rect, cur_px, target_tag = self._read_window_info()
        window_state, open_windows = self._read_window_context(hwnd, app_exe)
        cursor_norm = screen_to_norm(cur_px[0], cur_px[1], rect)

        nodes: Tuple[UiNode, ...] = ()
        extra_cap_kw: dict = {}
        if retry_marker_norm is not None:
            extra_cap_kw["retry_marker_norm"] = retry_marker_norm
        if (adaptive_quality and retry_marker_norm is None and routine_action(goal)
                and not (history and history[-1].status in ("unchanged", "failed", "blocked"))):
            if self.profile is DESKFORGE_VISION_PROFILE and os.getenv("DESKFORGE_FULL_DETAIL") != "1":
                extra_cap_kw["resize_profile"] = DESKFORGE_CPU_VIT_PROFILE
            elif self.profile is MISTRAL_VISION_PROFILE and os.getenv("MISTRAL_FULL_DETAIL") != "1":
                extra_cap_kw["resize_profile"] = MISTRAL_ROUTINE_PROFILE

        # Grab, resize and hash on the capture thread while UIA runs on its STA.
        # Only the overlay and adaptive JPEG parameters depend on the result.
        if include_ui:
            prewarmed = self._consume_prewarm_nodes(hwnd, title)
            result = []
            if prewarmed is None:
                thread = threading.Thread(
                    target=lambda: result.append(self.scanner.scan(hwnd, rect)), daemon=True,
                )
                thread.start()

            def resolve_nodes():
                nonlocal nodes
                if prewarmed is None:
                    thread.join(timeout=self.scanner.budget_s + 0.15)
                    nodes = result[0] if result else ()
                else:
                    nodes = prewarmed
                compact = (adaptive_quality and self.profile is MISTRAL_VISION_PROFILE
                           and retry_marker_norm is None and len(nodes) >= 6)
                return (nodes if som else ()), compact

            if som or adaptive_quality:
                extra_cap_kw["resolve_overlay"] = resolve_nodes

        frame = self.capturer.capture(rect=rect, hwnd=hwnd, **extra_cap_kw)
        if include_ui and not (som or adaptive_quality):
            resolve_nodes()

        focused_control = self._focused_node_signature(nodes)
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
            window_state=window_state,
            open_windows=open_windows,
            focused_control=focused_control,
        )

    def quick_probe(
        self,
        rect: Optional[Tuple[int, int, int, int]] = None,
        *,
        hwnd: int = 0,
        cache_settled: bool = False,
        clear_settled: bool = False,
    ) -> QuickProbe:
        """Zero-encode lightweight frame probe for fast settle verification."""
        return self.capturer.capture_raw_thumb(
            rect=rect, hwnd=hwnd, cache_settled=cache_settled, clear_settled=clear_settled
        )

    def quick_frame(self, rect: Optional[Tuple[int, int, int, int]] = None, *, hwnd: int = 0) -> ScreenFrame:
        """Capture a lightweight frame without mutating the turn-to-turn reference thumbnail."""
        return self.capturer.capture(rect=rect, hwnd=hwnd, update_reference=False)

    @staticmethod
    def _read_gui_focus_sig(hwnd: int) -> object:
        """Fast (<0.5ms) pure-Win32 focused control + caret signature via GetGUIThreadInfo."""
        if not hwnd:
            return None
        try:
            user32 = ct.WinDLL("user32", use_last_error=True)

            class _GuiInfo(ct.Structure):
                _fields_ = [
                    ("cbSize", w.DWORD),
                    ("flags", w.DWORD),
                    ("hwndActive", w.HWND),
                    ("hwndFocus", w.HWND),
                    ("hwndCapture", w.HWND),
                    ("hwndMenuOwner", w.HWND),
                    ("hwndMoveSize", w.HWND),
                    ("hwndCaret", w.HWND),
                    ("rcCaret", w.RECT),
                ]

            tid = int(user32.GetWindowThreadProcessId(hwnd, None) or 0)
            info = _GuiInfo()
            info.cbSize = ct.sizeof(_GuiInfo)
            if tid and user32.GetGUIThreadInfo(tid, ct.byref(info)):
                r = info.rcCaret
                return (
                    int(info.hwndFocus or 0),
                    (int(r.left), int(r.top), int(r.right), int(r.bottom)),
                )
        except Exception:
            pass
        return None

    def light_state(self, hwnd: int = 0) -> Tuple[int, str, str, bool, object]:
        """Fast (<3 ms) pure-Win32 structural window snapshot for post-action settle verification."""
        if self._window_info_fn is not None:
            w_hwnd, app_exe, title, _rect, _cur, _tag = self._window_info_fn()
            eff = int(w_hwnd or hwnd or 0)
            return (eff, app_exe or "", title or "", False, None)
        try:
            from app.windows_focus import is_iconic, is_shell_window, safe_identity
            from app.windows_mouse import foreground
            from app.windows_observer import executable

            eff_hwnd = int(hwnd or foreground() or 0)
            if not eff_hwnd:
                return (0, "", "", False, None)
            pid, title, _rect, cls = safe_identity(eff_hwnd)
            if pid == os.getpid():
                return (eff_hwnd, "", title or "", bool(is_iconic(eff_hwnd)), None)
            shell = bool(is_shell_window(eff_hwnd, cls))
            if shell and not title:
                app_exe = "desktop"
            else:
                try:
                    app_exe = executable((pid, title))
                except Exception:
                    app_exe = ""
            focus_sig = self._read_gui_focus_sig(eff_hwnd)
            return (eff_hwnd, app_exe, title or "", bool(is_iconic(eff_hwnd)), focus_sig)
        except Exception:
            return (int(hwnd or 0), "", "", False, None)

    def reset(self) -> None:
        self.capturer.reset_delta()
        if hasattr(self.scanner, "reset_ids"):
            self.scanner.reset_ids()
        with self._prewarm_lock:
            self._prewarm_cache = None

    def scan_visible_texts(
        self,
        hwnd: int,
        rect: Tuple[int, int, int, int],
        *,
        exclude_top_px: int = 0,
        budget_s: float = 0.16,
    ) -> Tuple[str, ...]:
        """Return visible on-screen UIA content texts inside `rect` within `budget_s`."""
        if self._closed.is_set() or not hwnd or self._scan_fn is not None:
            return ()
        budget = max(0.03, float(budget_s))
        reply: "queue.Queue[Tuple[str, ...]]" = queue.Queue(maxsize=1)
        self._requests.put(("__texts__", hwnd, rect, int(exclude_top_px), budget, reply))
        try:
            return reply.get(timeout=budget + 0.15)
        except queue.Empty:
            return ()

    def close(self) -> None:
        self.scanner.close()
        self.capturer.close()
