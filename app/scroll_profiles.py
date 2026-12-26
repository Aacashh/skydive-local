"""Site- and app-aware smooth scroll profiles and eased wheel delta planning."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional, Tuple

_BROWSER_SUFFIX_RE = re.compile(
    r"\s+[-–—]\s+(?:google chrome|brave(?: browser)?|microsoft edge|mozilla firefox|opera|vivaldi)\s*$",
    re.I,
)
_SHORTS_RE = re.compile(r"\b(?:shorts|tiktok|reels)\b", re.I)
_CHAT_RE = re.compile(r"\b(?:whatsapp|discord|slack|telegram|teams)\b", re.I)
_READING_RE = re.compile(
    r"\b(?:notion|wikipedia|github|docs|documentation|article|medium|substack|"
    r"arxiv|stackoverflow|stack overflow|mdn|confluence|obsidian|acrobat|"
    r"sumatrapdf|foxit|winword|word)\b|\.pdf\b",
    re.I,
)
_FEED_RE = re.compile(
    r"\b(?:youtube|twitter|reddit|linkedin|hacker news|ycombinator|news\.ycombinator|"
    r"google|facebook|instagram|threads|bluesky|x\.com)\b|\s/\s*x\b|^x\b",
    re.I,
)

_LIGHT_INTENSITY_RE = re.compile(r"\b(?:a little|little|bit|slightly)\b", re.I)
_HEAVY_INTENSITY_RE = re.compile(r"\b(?:a lot|more|far|way)\b", re.I)


@dataclass(frozen=True)
class ScrollProfile:
    """Scroll tuning profile for a specific site, app, or viewport region."""

    name: str
    total_notches: int
    steps: int
    interval_ms: int
    mode: str = "wheel"
    key: str = ""


def parse_scroll_intensity(text: str) -> float:
    """Map natural-language scroll modifiers to a scale multiplier."""
    if not text:
        return 1.0
    if _LIGHT_INTENSITY_RE.search(text):
        return 0.45
    if _HEAVY_INTENSITY_RE.search(text):
        return 1.8
    return 1.0


def _clean_title(window_title: str) -> str:
    if not window_title:
        return ""
    return _BROWSER_SUFFIX_RE.sub("", window_title).strip()


def select_scroll_profile(
    *,
    app_exe: str = "",
    window_title: str = "",
    url_hint: str = "",
    goal: str = "",
    norm_x: Optional[int] = None,
    direction: str = "down",
    section: str = "",
    intensity_override: Optional[float] = None,
) -> ScrollProfile:
    """Choose a natural scroll profile from app, window title, URL, cursor X, section, and goal."""
    intensity = float(intensity_override) if intensity_override is not None else parse_scroll_intensity(goal)
    dir_key = "up" if (direction or "").strip().casefold() == "up" else "down"
    exe = (app_exe or "").casefold()
    title = _clean_title(window_title)
    ctx = f"{title} {url_hint}".strip()
    sec = (section or "").strip().casefold()

    if _SHORTS_RE.search(ctx) and sec != "comments":
        return ScrollProfile(
            name="shorts_reel",
            total_notches=1,
            steps=1,
            interval_ms=0,
            mode="key",
            key=dir_key,
        )

    max_notches = 24 if intensity_override is not None else 18

    def _scaled(name: str, base_notches: int, steps: int, interval_ms: int) -> ScrollProfile:
        notches = max(2, min(max_notches, round(base_notches * intensity)))
        return ScrollProfile(
            name=name,
            total_notches=notches,
            steps=steps,
            interval_ms=interval_ms,
        )

    if (
        sec in ("chat_list", "sidebar_left", "sidebar_right")
        or _CHAT_RE.search(exe)
        or _CHAT_RE.search(ctx)
        or (norm_x is not None and norm_x < 280)
    ):
        return _scaled("chat_sidebar", 4, 5, 22)

    if _READING_RE.search(exe) or _READING_RE.search(ctx) or sec == "comments":
        return _scaled("reading", 6, 6, 22)

    if _FEED_RE.search(ctx) or sec == "feed":
        return _scaled("feed", 8, 7, 20)

    return _scaled("default", 5, 5, 20)


def ease_wheel_deltas(total_delta: int, steps: int) -> Tuple[int, ...]:
    """Split a wheel delta into smooth ease-in-out integer sub-deltas summing exactly to total_delta."""
    total = int(total_delta)
    if total == 0:
        return ()
    n = max(1, int(steps))
    sign = 1 if total > 0 else -1
    mag = abs(total)
    if n == 1 or mag == 1:
        return (total,)

    effective = min(n, mag)
    # Cubic smoothstep CDF produces small ticks at start/end and larger ticks mid-scroll.
    cum = [
        round(mag * (3.0 * (i / effective) ** 2 - 2.0 * (i / effective) ** 3))
        for i in range(effective + 1)
    ]
    raw = [max(1, cum[i] - cum[i - 1]) for i in range(1, effective + 1)]

    diff = sum(raw) - mag
    while diff > 0:
        j = max(range(effective), key=lambda k: raw[k])
        if raw[j] <= 1:
            break
        raw[j] -= 1
        diff -= 1
    idx = effective // 2
    while diff < 0:
        raw[idx] += 1
        diff += 1
        idx = (idx + 1) % effective

    return tuple(sign * v for v in raw)
