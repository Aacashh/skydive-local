"""Context-aware, section-targeted, and continuous scrolling state machine.

Pure Python stdlib (OS-free, <1 ms per call). Provides:
  - Spatial section targeting across chat apps (chat list vs active chat messages),
    browsers (YouTube watch/comments/recommendations, X/Twitter feed/trending,
    Gmail/Outlook folders/inbox/reading pane), IDEs (explorer/editor/terminal),
    Windows Settings, File Explorer, and cursor-local scrolling ("scroll here").
  - Ongoing ``ScrollSession`` memory tracking direction, window, section, active
    chat name, repeat count, and live continuous-scroll state (60 s TTL).
  - Natural follow-up intuition so repeated scroll phrases ("down down down",
    "down down down keep going", "keep scrolling", "keep going", "more",
    "faster", "slower", "other way") execute directly without clarifying prompts.
  - Broad stop-related word recognition (``is_scroll_stop_command``) that halts
    continuous scrolling immediately without shutting off the microphone, while
    keeping explicit mic-pause phrases (``is_mic_pause_command``) distinct.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time
from typing import Optional, Tuple

from app.quick_commands import quick_command
from app.scroll_profiles import parse_scroll_intensity

__all__ = [
    "ScrollCommand",
    "ScrollTarget",
    "ScrollSession",
    "DEFAULT_SCROLL_TTL_S",
    "is_mic_pause_command",
    "is_scroll_stop_command",
    "parse_scroll_command",
    "matches_scroll_target",
    "resolve_scroll_target",
    "infer_section_from_point",
]

DEFAULT_SCROLL_TTL_S = 60.0

_LEAD_FILLER_RE = re.compile(
    r"^(?:(?:hey|ok|okay|alright|all right|please|kindly|um+|uh+|ah+|oh+|well|so|just|now|and|then|"
    r"(?:can|could|would)\s+you)[, .…]+)+",
    re.I,
)
_TRAIL_FILLER_RE = re.compile(r"(?:[, ]+(?:please|for me|now))?[.!?,… ]*$", re.I)

# Explicit commands that genuinely mean "turn off / pause the microphone".
_MIC_PAUSE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|please|um|uh|ah)[, ]+)*"
    r"(?:"
    r"(?:pause|stop)\s+(?:listening|the\s+agent|agent|the\s+mic|mic|microphone)|"
    r"mute\s+(?:the\s+)?(?:mic|microphone)|"
    r"turn\s+off\s+(?:the\s+)?(?:mic|microphone)"
    r")(?:[, ]+please)?[.!?]*$",
    re.I,
)

# Natural stop-related words & phrases that immediately halt continuous scrolling
# while keeping voice listening alive.
_SCROLL_STOP_RE = re.compile(
    r"^(?:(?:hey|ok|okay|alright|all\s+right|please|um+|uh+|ah+|oh+|no|nah|woah|whoa)[, .…]+)*"
    r"(?:"
    r"stop(?:\s+(?:it|that|this|scrolling|the\s+scroll|the\s+scrolling|everything|now|right\s+now|right\s+there|right\s+here|there|here))?|"
    r"halt(?:\s+(?:it|that|scrolling|now))?|"
    r"freeze(?:\s+(?:it|there|here|right\s+there))?|"
    r"pause(?:\s+(?:it|that|this|scrolling|the\s+scroll|now))?|"
    r"cancel(?:\s+(?:it|that|this|scrolling|now))?|"
    r"abort(?:\s+(?:it|that|this|scrolling))?|"
    r"quit(?:\s+(?:it|that|scrolling))?|"
    r"never\s*mind|forget\s+it|"
    r"(?:that'?s|that\s+is)?\s*enough|"
    r"hold(?:\s+(?:on|it|up|there|right\s+there))?|"
    r"wait(?:\s+(?:a\s+sec(?:ond)?|up|there|right\s+there|a\s+bit|a\s+moment))?|"
    r"hang\s+on|"
    r"woah|whoa|easy|"
    r"right\s+(?:there|here)|"
    r"(?:stay\s+)?(?:there|here)|"
    r"(?:that'?s|that\s+is)\s+(?:good|great|perfect|fine|it|all|enough|plenty)|"
    r"good(?:\s+(?:there|here|enough))?|"
    r"perfect|great|nice|plenty|"
    r"done|got\s+it|found\s+it|i\s+see\s+it|that\s+one|"
    r"okay|ok|alright|all\s+right|no"
    r")(?:[, ]+(?:please|stop|thanks|thank\s+you))?[.!?… ]*$",
    re.I,
)

# Multi-step / compound clauses that should NOT be hijacked by pure Tier-0 scroll.
_COMPOUND_NON_SCROLL_RE = re.compile(
    r"\b(?:and\s+(?:then\s+)?(?:click|open|play|watch|type|write|search|select|choose|pick|send|reply|press|close|copy|paste|save|delete|find|go\s+to)|"
    r"then\s+(?:click|open|play|watch|type|write|search|select|choose|pick|send|reply|press|close|copy|paste|save|delete|find|go\s+to)|"
    r"to\s+(?:find|see|look\s+for|the\s+(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\b))\b|[;]",
    re.I,
)

# Continuous scroll-until-visible pattern: "keep scrolling down till you see LinkedIn",
# "scroll down until you find the resume section", "keep going till you see submit".
_SCROLL_UNTIL_RE = re.compile(
    r"^(?P<prefix>"
    r"(?:keep(?:\s+on)?\s+scrolling|continue\s+scrolling|auto[- ]?scroll|scroll(?:\s+continuously)?|keep(?:\s+on)?\s+going)"
    r"(?:\s+(?:up|down|upwards?|downwards?|faster|slower|slowly|quickly|gently|a\s+bit|a\s+little|more|further|the\s+[a-z]+|in\s+[a-z']+))*"
    r")\s+(?:until|till|'til|til)\s+"
    r"(?:(?:you|we|i)\s+(?:can\s+)?(?:see|find|reach|get\s+to|hit|spot|come\s+across)|it\s+(?:shows|says|reaches)|seeing|finding)\s+"
    r"(?P<target>.+)$",
    re.I,
)

_UNTIL_STOPWORDS = frozenset({
    "the", "a", "an", "my", "this", "that", "your", "our", "some",
    "section", "field", "box", "textbox", "text", "input", "button",
    "link", "question", "part", "area", "option", "item", "label",
    "heading", "header", "title", "prompt", "entry", "tab", "page",
    "called", "named", "titled", "saying", "labeled", "labelled",
    "on", "in", "of", "for", "to", "with", "at", "about",
})

_CHAT_APP_RE = re.compile(
    r"\b(?:whatsapp|discord|slack|telegram|teams|ms-teams|messenger|signal|chatgpt|claude)\b",
    re.I,
)
_DISCORD_SLACK_RE = re.compile(r"\b(?:discord|slack|teams|ms-teams)\b", re.I)
_YOUTUBE_RE = re.compile(r"\byou ?tube\b", re.I)
_SHORTS_RE = re.compile(r"\b(?:shorts|tiktok|reels)\b", re.I)
_TWITTER_RE = re.compile(r"\b(?:twitter|x\.com)\b|\s/\s*x\b|^x\b", re.I)
_MAIL_RE = re.compile(r"\b(?:gmail|outlook|thunderbird|proton\s*mail|inbox)\b", re.I)
_IDE_RE = re.compile(r"\b(?:code\.exe|cursor\.exe|visual\s+studio\s+code|pycharm|idea64|windsurf)\b", re.I)
_SETTINGS_RE = re.compile(r"\b(?:systemsettings|windows\s+settings)\b", re.I)
_EXPLORER_RE = re.compile(r"\bexplorer\.exe\b", re.I)

_GENERIC_CHAT_PREFIXES = frozenset({
    "this", "the", "my", "current", "active", "main", "open", "opened", "that", "here", "our",
})

# Named chat extractor: "in Alice's chat", "in the team chat", "in chat with Bob", "Alice's chat"
_NAMED_CHAT_POSSESSIVE_RE = re.compile(
    r"(?:\b(?:in|on|inside)\s+(?:the\s+)?|^)([a-z][a-z0-9_-]{0,24}(?:\s+[a-z][a-z0-9_-]{0,24})?)(?:'s|’s)\s+(?:chat|conversation|messages|thread|dm)\b",
    re.I,
)
_NAMED_CHAT_WITH_RE = re.compile(
    r"\b(?:in|on|inside)?\s*(?:the\s+)?(?:chat|conversation|messages|thread|dm)\s+with\s+([a-z][a-z0-9 ._-]{0,28}?)(?=\s+(?:up|down|more|a\s+little|a\s+bit|a\s+lot|slightly|faster|slower|continuously|please)\b|$)",
    re.I,
)
_NAMED_CHAT_IN_RE = re.compile(
    r"\b(?:in|inside)\s+(?:the\s+)?([a-z][a-z0-9_-]{1,24})\s+(?:chat|conversation|channel|thread|dm)\b",
    re.I,
)

# Section detection patterns (ordered from most specific to general).
_SECTION_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("cursor", re.compile(r"\b(?:right\s+here|here|under\s+(?:the\s+)?(?:cursor|mouse|pointer)|where\s+(?:my\s+)?(?:cursor|mouse)\s+is)\b", re.I)),
    ("chat_list", re.compile(r"\b(?:chat\s+list|chats\s+list|conversation\s+list|conversations\s+list|all\s+chats|my\s+chats|the\s+chats|chats|channels|channel\s+list|dm\s+list|dms|direct\s+messages\s+list)\b", re.I)),
    ("comments", re.compile(r"\b(?:comments?(?:\s+section|\s+box|\s+area|\s+list)?|replies\s+section)\b", re.I)),
    ("sidebar_right", re.compile(r"\b(?:right\s+(?:side(?:bar)?|pane|panel|column|section|menu|list)|recommendations?|recommended|suggested(?:\s+videos)?|up\s+next|related(?:\s+videos)?|trending|who\s+to\s+follow|member(?:s)?\s+list|outline|details?\s+pane)\b", re.I)),
    ("sidebar_left", re.compile(r"\b(?:left\s+(?:side(?:bar)?|pane|panel|column|section|menu|nav(?:igation)?|list)|side\s*bar|side\s+menu|side\s+panel|nav(?:igation)?(?:\s+(?:bar|pane|panel|menu))?|explorer|file\s+(?:tree|list|explorer)|folders?|labels?|categories|table\s+of\s+contents|toc|playlist|menu)\b", re.I)),
    ("bottom_panel", re.compile(r"\b(?:terminal|output|console|debug\s+console|problems?\s+panel|bottom\s+(?:pane|panel|section))\b", re.I)),
    ("chat_messages", re.compile(r"\b(?:(?:this|the|my|current|active)\s+(?:chat|conversation|thread|dm)|in\s+(?:the\s+)?chat|messages?|chat\s+(?:messages?|history|window|pane|area|box)|conversation|thread)\b", re.I)),
    ("feed", re.compile(r"\b(?:feed|tweets?|posts?|timeline|results?|search\s+results?|videos?|home\s+feed|news\s+feed|stories|inbox|emails?|list)\b", re.I)),
    ("main", re.compile(r"\b(?:page|main(?:\s+(?:page|area|pane|panel|section|content|column|view|window))?|middle|center|centre|article|document|doc|pdf|editor|code|content|screen|window|it)\b", re.I)),
)

_SECTION_LABELS = {
    "chat_list": "chat list",
    "chat_messages": "chat messages",
    "sidebar_left": "left sidebar",
    "sidebar_right": "right sidebar",
    "comments": "comments",
    "bottom_panel": "bottom panel",
    "feed": "feed",
    "main": "page",
    "cursor": "cursor",
}

_KEEP_SCROLLING_RE = re.compile(
    r"^(?:keep(?:\s+on)?\s+scrolling|continue\s+scrolling|auto[- ]?scroll|scroll\s+continuously|"
    r"don'?t\s+stop\s+scrolling|keep\s+scrolling\s+on)\b(.*)$",
    re.I,
)
_CONTINUOUS_PHRASE_RE = re.compile(
    r"\b(?:keep\s+(?:on\s+)?going|keep\s+(?:on\s+)?scrolling|continue\s+scrolling|"
    r"go\s+on|don'?t\s+stop|auto[- ]?scroll|continuously)\b",
    re.I,
)
_EXPLICIT_SCROLL_RE = re.compile(r"^scroll\b(.*)$", re.I)

_FASTER_RE = re.compile(r"\b(?:faster|quicker|speed\s+up|rapidly|quickly)\b", re.I)
_SLOWER_RE = re.compile(r"\b(?:slower|slowly|slow\s+down|gently|carefully)\b", re.I)
_REVERSE_RE = re.compile(r"\b(?:other\s+way|the\s+other\s+way|opposite\s+way|reverse|flip|back\s+the\s+other\s+way)\b", re.I)

_DIR_WORD_RE = re.compile(r"\b(up|down|upwards?|downwards?|higher|lower)\b", re.I)

# Short repeat / follow-up tokens allowed in bare directional chains like "down down down keep going"
_CHAIN_ALLOWED_TOKENS = frozenset({
    "down", "downward", "downwards", "up", "upward", "upwards",
    "scroll", "scrolling", "go", "going", "keep", "on", "more", "further",
    "a", "bit", "little", "lot", "way", "slightly", "again", "faster", "slower",
    "lower", "higher", "back", "please", "it", "the", "page", "here", "continuously",
    "continue", "dont", "don't", "stop", "just", "yes", "yeah", "yep",
})

_FOLLOWUP_CONTINUOUS_RE = re.compile(
    r"^(?:keep(?:\s+on)?\s+going|go\s+on|don'?t\s+stop|keep\s+it\s+going|"
    r"keep\s+going\s+(?:up|down|more|further|faster|slower))(?:\s+(?:up|down|more|further|faster|slower|a\s+bit|a\s+little))?$",
    re.I,
)
_FOLLOWUP_MORE_RE = re.compile(
    r"^(?:(?:a\s+(?:little|bit)\s+)?more|some\s+more|much\s+more|way\s+more|"
    r"(?:a\s+(?:little|bit)\s+)?further|one\s+more|again|keep|continue|"
    r"more\s+more(?:\s+more)?)$",
    re.I,
)
_FOLLOWUP_SPEED_RE = re.compile(
    r"^(?:(?:go|a\s+bit|a\s+little|much)\s+)?(faster|slower|speed\s+up|slow\s+down)$",
    re.I,
)
_FOLLOWUP_SINGLE_DIR_RE = re.compile(
    r"^(?:(?:go|move|back|go\s+back|a\s+bit|a\s+little|way|further)\s+)*"
    r"(up|down|higher|lower)"
    r"(?:\s+(?:a\s+little|a\s+bit|slightly|a\s+lot|more|further|faster|slower|please))*$",
    re.I,
)


@dataclass(frozen=True)
class ScrollCommand:
    """Parsed scroll command ready for immediate or continuous execution."""

    direction: str  # "down" | "up"
    continuous: bool = False
    repeat_count: int = 1
    intensity: float = 1.0
    section: str = ""
    chat_name: str = ""
    speed_delta: float = 0.0
    live_adjust: bool = False
    reason: str = ""
    until_text: str = ""


@dataclass(frozen=True)
class ScrollTarget:
    """Resolved spatial wheel point (window-relative fractions) and context label."""

    fx: float
    fy: float
    section: str
    label: str
    use_cursor: bool = False
    needs_chat_switch: bool = False


class ScrollSession:
    """Thread-safe ongoing scroll context for intuition, section lock, and continuous scrolling."""

    def __init__(self, *, ttl_s: float = DEFAULT_SCROLL_TTL_S) -> None:
        self._lock = threading.Lock()
        self.ttl_s = float(ttl_s)
        self.direction: str = "down"
        self.hwnd: int = 0
        self.app_exe: str = ""
        self.window_title: str = ""
        self.section: str = ""
        self.chat_name: str = ""
        self.target_fx: float = 0.50
        self.target_fy: float = 0.52
        self.repeat_count: int = 0
        self.last_scroll_at: float = 0.0
        self.continuous_active: bool = False
        self.speed_scale: float = 1.0

    def is_recent(
        self,
        now: Optional[float] = None,
        *,
        hwnd: int = 0,
        app_exe: str = "",
    ) -> bool:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.continuous_active:
                return True
            if self.last_scroll_at <= 0.0:
                return False
            if (ts - self.last_scroll_at) > self.ttl_s:
                return False
            if hwnd and self.hwnd and int(hwnd) != int(self.hwnd):
                cur_exe = (app_exe or "").strip().casefold()
                prev_exe = (self.app_exe or "").strip().casefold()
                if cur_exe and prev_exe and cur_exe != prev_exe:
                    return False
            return True

    def same_window(self, *, hwnd: int = 0, app_exe: str = "", window_title: str = "") -> bool:
        with self._lock:
            if hwnd and self.hwnd:
                if int(hwnd) != int(self.hwnd):
                    return False
                if window_title and self.window_title and window_title != self.window_title:
                    return False
                return True
            cur_exe = (app_exe or "").strip().casefold()
            prev_exe = (self.app_exe or "").strip().casefold()
            if cur_exe and prev_exe:
                return cur_exe == prev_exe
            return False

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "direction": self.direction,
                "hwnd": self.hwnd,
                "app_exe": self.app_exe,
                "window_title": self.window_title,
                "section": self.section,
                "chat_name": self.chat_name,
                "target_fx": self.target_fx,
                "target_fy": self.target_fy,
                "repeat_count": self.repeat_count,
                "last_scroll_at": self.last_scroll_at,
                "continuous_active": self.continuous_active,
                "speed_scale": self.speed_scale,
            }

    def record_scroll(
        self,
        *,
        direction: str,
        hwnd: int = 0,
        app_exe: str = "",
        window_title: str = "",
        section: str = "",
        chat_name: str = "",
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        d = "up" if (direction or "").strip().casefold() == "up" else "down"
        with self._lock:
            same = (
                self.last_scroll_at > 0.0
                and (ts - self.last_scroll_at) <= self.ttl_s
                and (not hwnd or not self.hwnd or int(hwnd) == int(self.hwnd))
            )
            self.direction = d
            if hwnd:
                self.hwnd = int(hwnd)
            if app_exe:
                self.app_exe = app_exe
            if window_title:
                self.window_title = window_title
            if section:
                self.section = section
            if chat_name:
                self.chat_name = chat_name
            elif not same:
                self.chat_name = ""
            if fx is not None:
                self.target_fx = max(0.05, min(0.95, float(fx)))
            if fy is not None:
                self.target_fy = max(0.08, min(0.92, float(fy)))
            self.repeat_count = (self.repeat_count + 1) if same else 1
            self.last_scroll_at = ts

    def record_cua_scroll(
        self,
        *,
        dy: int,
        norm_x: Optional[int] = None,
        norm_y: Optional[int] = None,
        hwnd: int = 0,
        app_exe: str = "",
        window_title: str = "",
        now: Optional[float] = None,
    ) -> None:
        """Record a scroll dispatched by the CUA loop so subsequent voice follow-ups inherit it."""
        direction = "up" if int(dy or 0) > 0 else "down"
        fx = (max(0, min(1000, int(norm_x))) / 1000.0) if norm_x is not None else None
        fy = (max(0, min(1000, int(norm_y))) / 1000.0) if norm_y is not None else None
        section = infer_section_from_point(
            fx if fx is not None else 0.5,
            fy if fy is not None else 0.52,
            app_exe=app_exe,
            window_title=window_title,
        )
        self.record_scroll(
            direction=direction,
            hwnd=hwnd,
            app_exe=app_exe,
            window_title=window_title,
            section=section,
            fx=fx,
            fy=fy,
            now=now,
        )

    def on_non_scroll_action(
        self,
        *,
        hwnd: int = 0,
        app_exe: str = "",
        window_title: str = "",
    ) -> None:
        """Reset section lock when a non-scroll command changes focus/view while keeping intuition."""
        with self._lock:
            self.continuous_active = False
            self.speed_scale = 1.0
            self.repeat_count = 0
            self.section = ""
            self.chat_name = ""
            if hwnd:
                self.hwnd = int(hwnd)
            if app_exe:
                self.app_exe = app_exe
            if window_title:
                self.window_title = window_title

    def start_continuous(
        self,
        direction: str,
        *,
        speed_scale: float = 1.0,
        now: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        d = "up" if (direction or "").strip().casefold() == "up" else "down"
        with self._lock:
            self.direction = d
            self.continuous_active = True
            self.speed_scale = max(0.4, min(2.5, float(speed_scale)))
            self.last_scroll_at = ts

    def adjust_continuous(
        self,
        *,
        direction: Optional[str] = None,
        speed_delta: float = 0.0,
        now: Optional[float] = None,
    ) -> Tuple[str, float]:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if direction in ("up", "down"):
                self.direction = direction
            if speed_delta:
                self.speed_scale = max(0.4, min(2.5, self.speed_scale + float(speed_delta)))
            self.last_scroll_at = ts
            return self.direction, self.speed_scale

    def stop_continuous(self, *, now: Optional[float] = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self.continuous_active = False
            self.speed_scale = 1.0
            if self.last_scroll_at > 0.0:
                self.last_scroll_at = ts

    def clear(self) -> None:
        with self._lock:
            self.direction = "down"
            self.hwnd = 0
            self.app_exe = ""
            self.window_title = ""
            self.section = ""
            self.chat_name = ""
            self.target_fx = 0.50
            self.target_fy = 0.52
            self.repeat_count = 0
            self.last_scroll_at = 0.0
            self.continuous_active = False
            self.speed_scale = 1.0


def _clean_phrase(text: str) -> str:
    s = " ".join((text or "").strip().replace("’", "'").split())
    s = _LEAD_FILLER_RE.sub("", s)
    s = _TRAIL_FILLER_RE.sub("", s)
    return " ".join(s.split()).strip()


def is_mic_pause_command(text: str) -> bool:
    """True only when the user explicitly asks to pause/stop listening or mute the mic."""
    clean = " ".join((text or "").strip().replace("’", "'").split())
    if not clean:
        return False
    return bool(_MIC_PAUSE_RE.fullmatch(clean))


def is_scroll_stop_command(text: str) -> bool:
    """True if ``text`` is any stop-related word/phrase meant to halt continuous scrolling."""
    clean = " ".join((text or "").strip().replace("’", "'").split())
    if not clean:
        return False
    # Never hijack explicit media playback commands ("stop the video", "pause YouTube").
    if quick_command(clean) is not None:
        return False
    if is_mic_pause_command(clean):
        return False
    return bool(_SCROLL_STOP_RE.fullmatch(clean))


def _extract_chat_name(text: str) -> str:
    for rx in (_NAMED_CHAT_POSSESSIVE_RE, _NAMED_CHAT_WITH_RE, _NAMED_CHAT_IN_RE):
        m = rx.search(text)
        if not m:
            continue
        cand = " ".join(m.group(1).strip(" ,.'\"").split())
        if not cand:
            continue
        low = cand.casefold()
        if low in _GENERIC_CHAT_PREFIXES or low in ("up", "down", "more", "left", "right", "page", "list", "all"):
            continue
        return cand
    return ""


def _extract_section(text: str) -> Tuple[str, str]:
    """Return ``(section, chat_name)`` extracted from natural scroll phrasing."""
    chat_name = _extract_chat_name(text)
    if chat_name:
        return "chat_messages", chat_name
    for sec, rx in _SECTION_PATTERNS:
        if rx.search(text):
            return sec, ""
    return "", ""


def _dir_from_token(tok: str) -> Optional[str]:
    t = tok.casefold()
    if t in ("up", "upward", "upwards", "higher"):
        return "up"
    if t in ("down", "downward", "downwards", "lower"):
        return "down"
    return None


def _extract_directions(text: str) -> Tuple[str, ...]:
    dirs = []
    for m in _DIR_WORD_RE.finditer(text):
        d = _dir_from_token(m.group(1))
        if d:
            dirs.append(d)
    return tuple(dirs)


def _scale_for_repeats(base_intensity: float, repeat_count: int) -> float:
    if repeat_count <= 1:
        return base_intensity
    if repeat_count == 2:
        return min(2.4, max(base_intensity, 1.5))
    return min(2.8, max(base_intensity, 1.5 + 0.35 * (repeat_count - 1)))


def parse_scroll_command(
    text: str,
    session: Optional[ScrollSession] = None,
    *,
    hwnd: int = 0,
    app_exe: str = "",
    window_title: str = "",
    now: Optional[float] = None,
) -> Optional[ScrollCommand]:
    """Parse an explicit, continuous, repeated, or ongoing-session scroll command.

    Returns ``None`` if the utterance is not a scroll command or should be handled
    by another subsystem (e.g. ``scroll to the top`` quick command or compound tasks).
    """
    raw = " ".join((text or "").strip().replace("’", "'").split())
    if not raw:
        return None
    # Keep "scroll to the top" / "scroll to the bottom" on quick_command (Ctrl+Home / Ctrl+End)
    # unless user specifies a sub-section.
    if quick_command(raw) is not None:
        return None
    if _COMPOUND_NON_SCROLL_RE.search(raw):
        return None

    clean = _clean_phrase(raw)
    if not clean:
        return None
    low = clean.casefold()

    # Never hijack explicit non-scroll verbs ("type scroll down", "search for down").
    if re.match(r"^(?:type|write|search|find|click|open|launch|close|press|draw|paint|calculate|remember|forget|draft|compose|reply|send|play|pause|mute|unmute)\b", low):
        return None

    sess = session
    snap = sess.snapshot() if sess is not None else {}
    default_dir = snap.get("direction", "down") if snap else "down"
    recent = bool(sess is not None and sess.is_recent(now, hwnd=hwnd, app_exe=app_exe))
    cont_active = bool(snap.get("continuous_active", False))

    # 0. Continuous scroll-until-visible ("keep scrolling down till you see LinkedIn")
    if m_until := _SCROLL_UNTIL_RE.match(clean):
        prefix = m_until.group("prefix").strip()
        target_raw = m_until.group("target").strip(" \"'“”‘’.,!?")
        if target_raw and len(target_raw) <= 100:
            # Bare "keep going until..." requires a recent/active scroll session,
            # while explicit "scroll..." / "keep scrolling..." works anytime.
            if re.match(r"^keep(?:\s+on)?\s+going\b", prefix, re.I) and not (recent or cont_active):
                return None
            # Let quick_command or normal end-of-page handle "bottom" / "top" cleanly.
            dirs = _extract_directions(prefix)
            direction = dirs[-1] if dirs else default_dir
            section, chat_name = _extract_section(prefix)
            speed_delta = 0.35 if _FASTER_RE.search(prefix) else (-0.35 if _SLOWER_RE.search(prefix) else 0.0)
            intensity = parse_scroll_intensity(prefix)
            return ScrollCommand(
                direction=direction,
                continuous=True,
                repeat_count=1,
                intensity=intensity,
                section=section,
                chat_name=chat_name,
                speed_delta=speed_delta,
                live_adjust=False,
                reason="scroll_until",
                until_text=target_raw,
            )

    # 1. Explicit "keep scrolling ..." / "continue scrolling ..." / "auto scroll ..." (works ANYTIME)
    if _KEEP_SCROLLING_RE.match(clean):
        dirs = _extract_directions(clean)
        direction = dirs[-1] if dirs else default_dir
        section, chat_name = _extract_section(clean)
        speed_delta = 0.35 if _FASTER_RE.search(clean) else (-0.35 if _SLOWER_RE.search(clean) else 0.0)
        intensity = parse_scroll_intensity(clean)
        if speed_delta > 0:
            intensity = max(intensity, 1.45)
        elif speed_delta < 0:
            intensity = min(intensity, 0.6)
        return ScrollCommand(
            direction=direction,
            continuous=True,
            repeat_count=max(1, len(dirs)),
            intensity=intensity,
            section=section,
            chat_name=chat_name,
            speed_delta=speed_delta,
            live_adjust=cont_active,
            reason="keep_scrolling",
        )

    # 2. Repeated scroll/direction chains (e.g. "scroll down. scroll down.", "down down down",
    #    "down down down keep going", "up up keep scrolling"). Works ANYTIME when >=2 direction
    #    tokens or paired with "keep going"/"keep scrolling".
    norm_tokens = [t for t in re.findall(r"[a-z']+", low) if t]
    dir_list = [d for tok in norm_tokens if (d := _dir_from_token(tok))]
    has_cont = bool(_CONTINUOUS_PHRASE_RE.search(low))
    if dir_list and all(t in _CHAIN_ALLOWED_TOKENS for t in norm_tokens):
        # Single bare "down"/"up" without "scroll" or "keep going" requires an active/recent session.
        has_scroll_word = any(t in ("scroll", "scrolling") for t in norm_tokens)
        if len(dir_list) >= 2 or has_cont or has_scroll_word or recent or cont_active:
            direction = dir_list[-1]
            # Count trailing consecutive occurrences of the winning direction (or total matches).
            rep_count = sum(1 for d in dir_list if d == direction)
            base_int = parse_scroll_intensity(clean)
            speed_delta = 0.35 if _FASTER_RE.search(clean) else (-0.35 if _SLOWER_RE.search(clean) else 0.0)
            if speed_delta > 0:
                base_int = max(base_int, 1.5)
            elif speed_delta < 0:
                base_int = min(base_int, 0.55)
            return ScrollCommand(
                direction=direction,
                continuous=has_cont or (cont_active and len(dir_list) == 1 and not has_scroll_word),
                repeat_count=max(1, rep_count),
                intensity=_scale_for_repeats(base_int, rep_count),
                section="cursor" if "here" in norm_tokens else "",
                speed_delta=speed_delta,
                live_adjust=cont_active,
                reason="repeated_chain" if len(dir_list) >= 2 else ("continuous_dir" if has_cont else "scroll_chain"),
            )

    # 3. Explicit "scroll ..." with optional direction, section, chat name, and intensity (works ANYTIME)
    if _EXPLICIT_SCROLL_RE.match(clean):
        # Reject "scroll to <arbitrary non-section item>" like "scroll to pricing" -> let CUA find it.
        if re.search(r"\bscroll(?:\s+(?:up|down))?\s+to\b", low):
            sec_probe, chat_probe = _extract_section(clean)
            if not sec_probe and not chat_probe:
                return None
        dirs = _extract_directions(clean)
        section, chat_name = _extract_section(clean)
        # Reject unknown long tails when there is neither a direction nor a recognized section/modifier.
        has_modifier = bool(
            dirs
            or section
            or chat_name
            or _FASTER_RE.search(clean)
            or _SLOWER_RE.search(clean)
            or _REVERSE_RE.search(clean)
            or re.search(r"\b(?:more|further|again|little|bit|slightly|lot|way)\b", low)
        )
        if not has_modifier:
            return None
        if _REVERSE_RE.search(clean):
            direction = "up" if default_dir == "down" else "down"
        else:
            direction = dirs[-1] if dirs else default_dir
        base_int = parse_scroll_intensity(clean)
        speed_delta = 0.35 if _FASTER_RE.search(clean) else (-0.35 if _SLOWER_RE.search(clean) else 0.0)
        if speed_delta > 0:
            base_int = max(base_int, 1.6)
        elif speed_delta < 0:
            base_int = min(base_int, 0.5)
        rep = max(1, len(dirs))
        return ScrollCommand(
            direction=direction,
            continuous=has_cont,
            repeat_count=rep,
            intensity=_scale_for_repeats(base_int, rep),
            section=section,
            chat_name=chat_name,
            speed_delta=speed_delta,
            live_adjust=cont_active,
            reason="explicit_scroll",
        )

    # 4. Ongoing-session follow-ups (ONLY when a scroll session is active or recent!)
    if not (recent or cont_active):
        return None

    # 4a. "keep going" / "go on" / "don't stop" -> continuous in remembered direction
    if _FOLLOWUP_CONTINUOUS_RE.fullmatch(clean):
        dirs = _extract_directions(clean)
        direction = dirs[-1] if dirs else default_dir
        speed_delta = 0.35 if _FASTER_RE.search(clean) else (-0.35 if _SLOWER_RE.search(clean) else 0.0)
        return ScrollCommand(
            direction=direction,
            continuous=True,
            repeat_count=1,
            intensity=1.2 if speed_delta > 0 else (0.6 if speed_delta < 0 else 1.0),
            speed_delta=speed_delta,
            live_adjust=cont_active,
            reason="followup_keep_going",
        )

    # 4b. "other way" / "reverse" / "flip" -> invert direction
    if _REVERSE_RE.fullmatch(clean):
        flipped = "up" if default_dir == "down" else "down"
        return ScrollCommand(
            direction=flipped,
            continuous=cont_active,
            repeat_count=1,
            intensity=1.0,
            live_adjust=cont_active,
            reason="followup_reverse",
        )

    # 4c. "faster" / "slower" / "speed up" / "slow down"
    if m := _FOLLOWUP_SPEED_RE.fullmatch(clean):
        tok = m.group(1).casefold()
        faster = tok in ("faster", "speed up")
        return ScrollCommand(
            direction=default_dir,
            continuous=cont_active,
            repeat_count=1,
            intensity=1.8 if faster else 0.45,
            speed_delta=0.35 if faster else -0.35,
            live_adjust=cont_active,
            reason="followup_speed",
        )

    # 4d. "more" / "a bit more" / "further" / "again"
    if _FOLLOWUP_MORE_RE.fullmatch(clean):
        base_int = parse_scroll_intensity(clean)
        if re.search(r"\b(?:a\s+bit|a\s+little)\b", low):
            base_int = 0.55
        elif re.search(r"\b(?:much|way)\b", low):
            base_int = 1.8
        elif low == "more":
            base_int = 1.15
        return ScrollCommand(
            direction=default_dir,
            continuous=False,
            repeat_count=1,
            intensity=base_int,
            live_adjust=False,
            reason="followup_more",
        )

    # 4e. Single direction follow-up: "down", "up", "go down", "back up", "lower", "higher"
    if m := _FOLLOWUP_SINGLE_DIR_RE.fullmatch(clean):
        direction = _dir_from_token(m.group(1)) or default_dir
        base_int = parse_scroll_intensity(clean)
        return ScrollCommand(
            direction=direction,
            continuous=cont_active,
            repeat_count=1,
            intensity=base_int,
            live_adjust=cont_active,
            reason="followup_direction",
        )

    return None


def _norm_match_str(text: str) -> str:
    s = (text or "").casefold().replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split()).strip()


def matches_scroll_target(visible_texts: Tuple[str, ...] | list[str], query: str) -> Optional[str]:
    """Return the matched visible label if ``query`` appears on screen, else ``None``.

    Handles filler wrappers ("the submit button" -> "submit"), ASR word splits
    ("linked in" -> "linkedin"), and multi-token form questions.
    """
    q_norm = _norm_match_str(query)
    if not q_norm or not visible_texts:
        return None
    q_compact = q_norm.replace(" ", "")
    raw_tokens = q_norm.split()
    sig_tokens = [t for t in raw_tokens if len(t) >= 2 and t not in _UNTIL_STOPWORDS]
    if not sig_tokens:
        sig_tokens = [t for t in raw_tokens if t]
    core_phrase = " ".join(sig_tokens)
    core_compact = core_phrase.replace(" ", "")

    cleaned_items: list[Tuple[str, str, str]] = []
    for item in visible_texts:
        raw_s = (item or "").strip()
        if not raw_s:
            continue
        norm_s = _norm_match_str(raw_s)
        if not norm_s:
            continue
        cleaned_items.append((raw_s, norm_s, norm_s.replace(" ", "")))

    if not cleaned_items:
        return None

    # Pass 1: Direct phrase or whitespace-collapsed match within a single visible element.
    for raw_s, norm_s, compact_s in cleaned_items:
        if q_norm in norm_s or (len(q_compact) >= 4 and q_compact in compact_s):
            return raw_s
        if core_phrase and (core_phrase in norm_s or (len(core_compact) >= 4 and core_compact in compact_s)):
            return raw_s

    # Pass 2: All significant tokens appear in one element (handles reordered/extra words like
    # query="linkedin profile" matching "Your LinkedIn URL / Profile *").
    if len(sig_tokens) >= 2:
        for raw_s, norm_s, compact_s in cleaned_items:
            if all((tok in norm_s or (len(tok) >= 4 and tok in compact_s)) for tok in sig_tokens):
                return raw_s

    # Pass 3: Multi-element span (e.g. a form question split across adjacent text nodes).
    joined_norm = " ".join(norm_s for _, norm_s, _ in cleaned_items)
    joined_compact = joined_norm.replace(" ", "")
    if core_phrase and (core_phrase in joined_norm or (len(core_compact) >= 5 and core_compact in joined_compact)):
        for raw_s, norm_s, _ in cleaned_items:
            if any(tok in norm_s for tok in sig_tokens):
                return raw_s
        return query.strip()

    return None


def infer_section_from_point(
    fx: float,
    fy: float,
    *,
    app_exe: str = "",
    window_title: str = "",
) -> str:
    """Infer semantic section label from normalized window coordinates."""
    ctx = f"{app_exe or ''} {window_title or ''}"
    if _CHAT_APP_RE.search(ctx):
        if fx < 0.30:
            return "chat_list"
        if _DISCORD_SLACK_RE.search(ctx) and fx > 0.80:
            return "sidebar_right"
        return "chat_messages"
    if _IDE_RE.search(ctx):
        if fy > 0.72:
            return "bottom_panel"
        if fx < 0.24:
            return "sidebar_left"
        if fx > 0.78:
            return "sidebar_right"
        return "main"
    if fx < 0.24:
        return "sidebar_left"
    if fx > 0.76:
        return "sidebar_right"
    if fy > 0.78:
        return "bottom_panel"
    return "main"


def _is_youtube_watch_page(window_title: str) -> bool:
    t = (window_title or "").strip()
    if not _YOUTUBE_RE.search(t) or _SHORTS_RE.search(t):
        return False
    # Remove browser suffix (" - Brave", " - Google Chrome", etc.)
    cleaned = re.sub(r"\s+[-–—]\s+(?:google chrome|brave(?: browser)?|microsoft edge|mozilla firefox|opera|vivaldi)\s*$", "", t, flags=re.I).strip()
    low = cleaned.casefold()
    if low in ("youtube", "home - youtube", "subscriptions - youtube", "history - youtube", "explore - youtube"):
        return False
    return " - youtube" in low


def resolve_scroll_target(
    cmd: ScrollCommand,
    session: Optional[ScrollSession] = None,
    *,
    hwnd: int = 0,
    app_exe: str = "",
    window_title: str = "",
) -> ScrollTarget:
    """Resolve the best window-relative ``(fx, fy)`` point and semantic section for ``cmd``."""
    ctx = f"{app_exe or ''} {window_title or ''}".strip()
    is_chat_app = bool(_CHAT_APP_RE.search(ctx))
    is_discord_slack = bool(_DISCORD_SLACK_RE.search(ctx))
    is_youtube = bool(_YOUTUBE_RE.search(ctx))
    is_yt_watch = _is_youtube_watch_page(window_title)
    is_twitter = bool(_TWITTER_RE.search(ctx))
    is_mail = bool(_MAIL_RE.search(ctx))
    is_ide = bool(_IDE_RE.search(ctx))
    is_settings = bool(_SETTINGS_RE.search(ctx))
    is_explorer = bool(_EXPLORER_RE.search(app_exe or "")) and (window_title or "").strip().casefold() not in ("", "program manager", "desktop")

    # 1. Explicit named chat check (e.g. "scroll up in Bob's chat")
    if cmd.chat_name:
        want = cmd.chat_name.casefold()
        title_cf = (window_title or "").casefold()
        sess_chat = (session.chat_name.casefold() if session is not None else "")
        matches_active = bool(is_chat_app and (want in title_cf or (sess_chat and want == sess_chat)))
        if not matches_active:
            # Don't blindly scroll the wrong chat! Signal caller to let CUA switch to that chat first.
            return ScrollTarget(
                fx=0.65,
                fy=0.52,
                section="chat_messages",
                label=f"{cmd.chat_name}'s chat",
                needs_chat_switch=True,
            )
        fx, fy = (0.58, 0.52) if is_discord_slack else (0.65, 0.52)
        return ScrollTarget(
            fx=fx,
            fy=fy,
            section="chat_messages",
            label=f"{cmd.chat_name}'s chat",
        )

    # 2. Explicit "scroll here" -> keep current pointer if inside window
    if cmd.section == "cursor":
        return ScrollTarget(fx=0.50, fy=0.52, section="cursor", label="here", use_cursor=True)

    # 3. Determine effective section: explicit > active same-window session > app default
    section = cmd.section
    if not section and session is not None and session.same_window(hwnd=hwnd, app_exe=app_exe, window_title=window_title):
        snap = session.snapshot()
        if snap.get("section"):
            saved_sec = snap["section"]
            saved_chat = snap.get("chat_name", "")
            label = f"{saved_chat}'s chat" if saved_chat else _SECTION_LABELS.get(saved_sec, saved_sec)
            return ScrollTarget(
                fx=float(snap.get("target_fx", 0.50)),
                fy=float(snap.get("target_fy", 0.52)),
                section=saved_sec,
                label=label,
                use_cursor=(saved_sec == "cursor"),
            )

    # 4. Layout coordinate map per app family & section
    if is_chat_app:
        if section in ("chat_list", "sidebar_left"):
            fx, fy = (0.15, 0.52) if is_discord_slack else (0.17, 0.52)
            return ScrollTarget(fx=fx, fy=fy, section="chat_list", label="chat list")
        if section == "sidebar_right":
            return ScrollTarget(fx=0.88, fy=0.52, section="sidebar_right", label="right sidebar")
        # Default in chat apps is the active conversation/messages pane (avoid dead-center border!).
        fx, fy = (0.58, 0.52) if is_discord_slack else (0.65, 0.52)
        return ScrollTarget(fx=fx, fy=fy, section="chat_messages", label="chat messages")

    if is_youtube:
        if _SHORTS_RE.search(ctx) and section == "comments":
            return ScrollTarget(fx=0.72, fy=0.55, section="comments", label="comments")
        if section == "comments":
            return ScrollTarget(fx=0.36, fy=0.72, section="comments", label="comments")
        if section == "sidebar_right":
            return ScrollTarget(fx=0.84, fy=0.55, section="sidebar_right", label="recommendations")
        if section == "sidebar_left":
            return ScrollTarget(fx=0.09, fy=0.52, section="sidebar_left", label="left menu")
        if is_yt_watch:
            return ScrollTarget(fx=0.38, fy=0.60, section="main", label="page")
        return ScrollTarget(fx=0.55, fy=0.52, section="feed", label="feed")

    if is_twitter:
        if section == "sidebar_left":
            return ScrollTarget(fx=0.14, fy=0.52, section="sidebar_left", label="left sidebar")
        if section == "sidebar_right":
            return ScrollTarget(fx=0.82, fy=0.52, section="sidebar_right", label="right sidebar")
        return ScrollTarget(fx=0.48, fy=0.52, section="feed", label="feed")

    if is_mail:
        if section == "sidebar_left":
            return ScrollTarget(fx=0.10, fy=0.52, section="sidebar_left", label="folders")
        if section == "chat_list":
            return ScrollTarget(fx=0.30, fy=0.52, section="chat_list", label="mail list")
        if section == "sidebar_right":
            return ScrollTarget(fx=0.82, fy=0.52, section="sidebar_right", label="right panel")
        if section in ("chat_messages", "main"):
            return ScrollTarget(fx=0.62, fy=0.52, section="main", label="message")
        return ScrollTarget(fx=0.52, fy=0.52, section="feed", label="inbox")

    if is_ide:
        if section == "sidebar_left":
            return ScrollTarget(fx=0.12, fy=0.52, section="sidebar_left", label="explorer")
        if section == "bottom_panel":
            return ScrollTarget(fx=0.55, fy=0.84, section="bottom_panel", label="terminal")
        if section == "sidebar_right":
            return ScrollTarget(fx=0.87, fy=0.52, section="sidebar_right", label="right sidebar")
        return ScrollTarget(fx=0.55, fy=0.45, section="main", label="editor")

    if is_settings:
        if section == "sidebar_left":
            return ScrollTarget(fx=0.16, fy=0.52, section="sidebar_left", label="categories")
        return ScrollTarget(fx=0.62, fy=0.52, section="main", label="settings")

    if is_explorer:
        if section == "sidebar_left":
            return ScrollTarget(fx=0.12, fy=0.52, section="sidebar_left", label="navigation")
        return ScrollTarget(fx=0.58, fy=0.52, section="main", label="files")

    # Generic browser / reading / app fallback
    if section == "sidebar_left" or section == "chat_list":
        return ScrollTarget(fx=0.15, fy=0.52, section="sidebar_left", label="left sidebar")
    if section == "sidebar_right":
        return ScrollTarget(fx=0.84, fy=0.52, section="sidebar_right", label="right sidebar")
    if section == "comments":
        return ScrollTarget(fx=0.45, fy=0.65, section="comments", label="comments")
    if section == "bottom_panel":
        return ScrollTarget(fx=0.50, fy=0.84, section="bottom_panel", label="bottom panel")
    eff_sec = section or "main"
    return ScrollTarget(fx=0.50, fy=0.52, section=eff_sec, label=_SECTION_LABELS.get(eff_sec, "page"))
