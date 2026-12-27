"""Closed-loop real-time CUA orchestrator (`observe -> decide -> guard -> act -> verify`).

Features:
  - O(1) visual context per step: sends only the current `ScreenFrame` + rolling
    ring buffer of the last `max_history` (default 8) compact `StepSummary` lines.
  - Streaming RIL execution hook: executes chained sub-actions immediately as the
    backend yields them via `on_action(action)` (on `>` / `»`), while dynamically
    refreshing `obs.hwnd` across focus-changing sub-actions and supporting
    non-streaming backends cleanly without double execution.
  - Spatial + semantic `LoopDetector` with hard-once guards (`refresh`, `minimize`,
    identical `type` on unchanged screen), A-B-A-B cycle detection, idempotent
    `open`/`selected` hints, and two-stage recovery escalation (soft `recovery_hint`
    nudge -> hard `stuck` stop).
  - Multi-signal post-action settle verification (`verify_settle_delta` preferred,
    `_verify_settle` fallback) with post-settle `on_step` telemetry.
  - Optional zero-GPU persistent memory hooks (`memory_retriever`,
    `memory_consolidator`, `allow_personal_memory`).
  - Immediate barge-in cancellation (`cancel()` sets `stop` AND calls
    `backend.cancel_inflight()` to abort blocked sockets/inference in ms).
  - Full `turn_trace.Trace` span recording (`perception`, `selection`, `actuation`).
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
import re
import threading
import time
from typing import Any, Callable, Deque, List, Optional, Tuple

from cua_protocol import (
    AgentAction,
    AgentObservation,
    PolicyBackend,
    StepReceipt,
    StepSummary,
    UiNode,
    format_ril,
    format_ril_subaction,
    is_risky_action,
    norm_to_screen,
)
from app.resume_context import next_field, page_request
from app.clipboard_util import read_clipboard_text, sanitize_clipboard_preview

DEFAULT_MAX_STEPS = 15
DEFAULT_MAX_HISTORY = 8
DEFAULT_MAX_UNCHANGED_REPEATS = 2
DEFAULT_MAX_CONSECUTIVE_UNCHANGED = 3
DEFAULT_LOOP_WINDOW = 6
DEFAULT_SPATIAL_MATCH_NORM_PX = 28.0
DEFAULT_REPEAT_SPOT_NORM_PX = 32.0
CLICK_JITTER_NORM_PX = 12  # 1.2% of the normalized screen span

_POINTER_OPS = frozenset({"click", "double", "right", "middle", "triple"})

_COMPOUND_OR_WORKFLOW_RE = re.compile(
    r"\b(?:then|twice|repeatedly|until|times|each|both|afterwards|and then)\b|"
    r"\band\s+(?:click|type|write|press|open|select|enter|scroll|search|play|watch|drag|send|fill|draft|draw|go|visit|navigate|submit|close|add|replace|follow|like|reply|comment|share|subscribe)\b|"
    r"\b(?:type|write|fill|send|draft|message|reply|draw|paint|sketch|calculate|compute|search|find|look up|scroll|drag|copy|paste|add|append|replace|delete|edit|rename|list|create|make|new tab|another tab|wait)\b|[;]",
    re.IGNORECASE,
)
_TEXT_ENTRY_GOAL_RE = re.compile(
    r"\b(?:search|type|write|fill|draft|send|reply|message|note|append|replace|list)\b",
    re.IGNORECASE,
)
_DRAW_GOAL_RE = re.compile(r"\b(?:draw|paint|sketch|line|stroke)\b", re.IGNORECASE)
_CLIPBOARD_GOAL_RE = re.compile(
    r"\b(?:copy|copied|paste|pasted|clipboard|link|url|linkedin|github|portfolio|profile|address|fill)\b",
    re.IGNORECASE,
)
_NAV_STOPWORDS = frozenset({
    "the", "a", "an", "to", "of", "on", "in", "at", "for", "from", "my", "this", "that",
    "open", "go", "goto", "switch", "navigate", "show", "select", "view", "visit", "please",
    "page", "tab", "window", "app", "site", "website", "browser", "profile", "channel",
    "section", "button", "link", "menu", "icon", "item", "feed", "screen", "view", "click",
    "brave", "chrome", "edge", "firefox", "twitter", "youtube", "whatsapp", "ok", "okay",
})


def _single_click_request(goal: str) -> bool:
    # A label can contain "and" (e.g. Bluetooth and devices).
    text = goal.strip().casefold().rstrip(".!?")
    return bool(re.match(r"^(?:please[, ]+)?click\s+\S", text) and not re.search(
        r"\b(?:then|twice|repeatedly|until|times|each|both|afterwards)\b|"
        r"\band\s+(?:click|type|press|open|select|enter|scroll|search|play|drag|send)\b|[;]",
        text))


def _direct_click(obs: AgentObservation) -> Optional[AgentAction]:
    """Exact, unique visible label only. Dispatch through the normal actuator."""
    label = re.sub(r"^(?:please[, ]+)?click\s+(?:on\s+)?", "", obs.goal.strip(), flags=re.I)
    label = " ".join(label.rstrip(".!?").strip(' "').casefold().split())
    matches = [n for n in obs.nodes if " ".join(n.name.casefold().split()) == label]
    if len(matches) != 1 or not label:
        return None
    node = matches[0]
    x1, y1, x2, y2 = node.box
    if (node.role not in ("button", "tab", "menu", "radio", "checkbox")
            or set(node.states) & {"disabled", "password", "offscreen"}
            or not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000)):
        return None
    action = AgentAction("click", target_id=node.id)
    return None if is_risky_action(action, obs) else action


def _is_refresh_goal(goal: str) -> bool:
    text = " ".join((goal or "").strip().casefold().split()).rstrip(".!?,")
    if not text or _COMPOUND_OR_WORKFLOW_RE.search(text):
        return False
    return bool(re.match(r"^(?:(?:please|ok|okay)[, ]+)*(?:refresh|reload)\b", text))


def _navigation_target_tokens(goal: str) -> Tuple[str, ...]:
    """Extract distinctive target entity tokens for a single-destination navigation goal.

    Returns () for compound/multi-step/edit goals or generic targets so we never
    prematurely stop on multi-step workflows.
    """
    text = " ".join((goal or "").strip().casefold().split()).rstrip(".!?,")
    if not text or _COMPOUND_OR_WORKFLOW_RE.search(text):
        return ()
    if not re.search(r"\b(?:open|go to|switch to|navigate to|show|select|view)\b|^to\s+\S", text):
        return ()
    # Strip optional leading scope prefix like "on the twitter page, "
    if "," in text:
        head, tail = text.rsplit(",", 1)
        if re.search(r"\b(?:open|go to|switch to|navigate to|show|select|view)\b", tail):
            text = tail.strip()
    raw_tokens = re.findall(r"[a-z0-9]+", text.replace("'s", "").replace("’s", ""))
    tokens = [t for t in raw_tokens if len(t) >= 3 and t not in _NAV_STOPWORDS and not t.isdigit()]
    # Preserve order, deduplicate.
    return tuple(dict.fromkeys(tokens))


def _title_confirms_navigation_goal(goal: str, before_title: str, after_title: str) -> bool:
    """True when window title changed and newly contains the goal's target entity tokens."""
    b_title = (before_title or "").strip().casefold()
    a_title = (after_title or "").strip().casefold()
    if not a_title or b_title == a_title:
        return False
    tokens = _navigation_target_tokens(goal)
    if not tokens:
        return False
    in_after = all(re.search(rf"\b{re.escape(tok)}", a_title) for tok in tokens)
    already_in_before = all(re.search(rf"\b{re.escape(tok)}", b_title) for tok in tokens)
    return in_after and not already_in_before


_TRAILING_COMPOUND_RE = re.compile(
    r"\b(?:then|and then|afterwards)\b|"
    r"\band\s+(?:click|play|watch|open|select|choose|pick|type|write|press|enter|submit|send|save|close|scroll|delete|add|fill)\b|[;]",
    re.IGNORECASE,
)


def _is_done_gate_simple_goal(
    goal: str,
    step_receipts: Sequence[StepReceipt],
    eval_receipt: StepReceipt,
    delta: Any,
    app_exe: str = "",
) -> Optional[str]:
    """Zero-LLM DoneGate (Benson DoneGate.cs): confirm simple goals without an extra LLM turn."""
    if not step_receipts or eval_receipt.status != "changed":
        return None
    text = " ".join((goal or "").strip().casefold().split()).rstrip(".!?,")
    if not text:
        return None
    if (
        re.match(r"^(?:please[, ]+)?scroll\b", text)
        and not re.search(r"\b(?:and|then|twice|repeatedly|until|times|each|both|afterwards)\b|[;]", text)
        and eval_receipt.action.op in ("scroll", "hscroll")
    ):
        return "Scroll settled."
    if _COMPOUND_OR_WORKFLOW_RE.search(text):
        # Never prematurely terminate multi-step compound goals (e.g. "search ... and play ...", "type ... and click Save").
        if _TRAILING_COMPOUND_RE.search(text):
            return None
        # Allow explicit search-and-submit chains (e.g. type!"q">key!return).
        ops = [r.action.op for r in step_receipts if r.status not in ("blocked", "failed", "stopped")]
        if (
            re.match(r"^(?:please[, ]+)?(?:search|find|look up)\b", text)
            and "type" in ops
            and any(r.action.op == "key" and "return" in (r.action.keys or "").lower() for r in step_receipts)
            and (delta is None or getattr(delta, "title_changed", False) or getattr(delta, "global_delta_pct", 0.0) >= 5.0)
        ):
            return "Search submitted and settled."
        # Allow explicit simple type/write goals when text was typed and changed.
        if (
            re.match(r"^(?:please[, ]+)?(?:type|write)\s+\S", text)
            and not re.search(r"\b(?:submit|send|press enter)\b", text)
            and "type" in ops
            and not re.search(r"\b(?:password|secret|token)\b", text)
        ):
            return "Text typed and settled."
        return None
    if re.match(r"^(?:please[, ]+)?(?:press|hit)\s+\S", text) and eval_receipt.action.op == "key":
        return "Key press settled."
    if re.match(r"^(?:please[, ]+)?(?:open|launch|switch to)\s+\S", text) and eval_receipt.action.op == "open":
        if delta is not None and (getattr(delta, "hwnd_changed", False) or getattr(delta, "title_changed", False)):
            return f"Opened {eval_receipt.action.text or app_exe}."
    return None


def _should_verify_done(
    goal: str,
    action: AgentAction,
    receipt: StepReceipt,
    delta: Any,
    executed_ops: set[str],
    *,
    drag_count: int = 0,
) -> bool:
    """Decide whether a post-action visual completion check is warranted (and won't fire mid-sequence)."""
    if receipt.status != "changed":
        return False
    op = action.op
    if op in ("wait", "move", "done", "ask"):
        return False
    text = (goal or "").strip()
    # Don't waste a verifier call on Step 1 of a search/type/fill/send goal before typing has occurred,
    # or on a draw/paint goal before several drag strokes have occurred (avoids premature YES after 1 line).
    if _TEXT_ENTRY_GOAL_RE.search(text) and "type" not in executed_ops:
        return False
    if _DRAW_GOAL_RE.search(text) and ("drag" not in executed_ops or drag_count < 4):
        return False
    # Bare typing into a search/message field usually needs Enter/Send unless the goal is explicitly just typing/writing/drafting.
    if op == "type" and re.search(r"\b(?:search|find|send|submit)\b", text, re.I):
        return False
    if delta is not None:
        return bool(
            getattr(delta, "title_changed", False)
            or getattr(delta, "hwnd_changed", False)
            or getattr(delta, "phash_hamming", 0) >= 4
            or getattr(delta, "global_delta_pct", 0.0) >= 5.0
            or getattr(delta, "roi_delta_pct", 0.0) >= 18.0
        )
    return bool(receipt.focus_changed or receipt.pixel_delta >= 5.0)


_NAV_KEYS = frozenset({"tab", "left", "right", "up", "down", "pagedown", "pageup", "pgdn", "pgup", "backspace"})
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


def _is_drawing_context(goal: str, app_exe: str = "", window_title: str = "") -> bool:
    if _DRAW_GOAL_RE.search(goal or ""):
        return True
    exe = (app_exe or "").casefold()
    if "mspaint" in exe or "paint3d" in exe:
        return True
    title = (window_title or "").casefold()
    return title.endswith("- paint") or title == "paint"
_APP_EXE_HINTS = {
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


def _normalize_app_token(name: str) -> str:
    cleaned = re.sub(r"^(?:the|my|a)\s+", "", (name or "").strip().casefold()).replace("’", "'")
    cleaned = cleaned.removesuffix(".exe").strip()
    return _APP_ALIASES.get(cleaned, cleaned)


def _normalize_url(url: str) -> str:
    cleaned = (url or "").strip().casefold()
    cleaned = cleaned.replace("://www.", "://")
    return cleaned.rstrip("/")


def _normalize_key_parts(keys: str) -> Tuple[str, ...]:
    aliases = {
        "control": "ctrl",
        "windows": "win",
        "winleft": "win",
        "winright": "rwin",
        "super": "win",
        "meta": "win",
        "command": "win",
        "enter": "return",
        "esc": "escape",
        "del": "delete",
        "pgup": "pageup",
        "pgdn": "pagedown",
        "page_up": "pageup",
        "page_down": "pagedown",
    }
    parts = [aliases.get(p.strip().lower(), p.strip().lower()) for p in (keys or "").split("+") if p.strip()]
    return tuple(sorted(set(parts)))


def _action_norm_xy(action: AgentAction, node: Optional[UiNode] = None) -> Optional[Tuple[int, int]]:
    if node is not None:
        return node.center
    fx = getattr(action, "fx", None)
    fy = getattr(action, "fy", None)
    if fx is not None and fy is not None:
        return (max(0, min(1000, round(float(fx) * 1000))), max(0, min(1000, round(float(fy) * 1000))))
    if action.x is not None and action.y is not None:
        return (int(action.x), int(action.y))
    return None


def _find_target_node(action: AgentAction, obs: AgentObservation) -> Optional[UiNode]:
    if action.target_id is not None:
        return next((n for n in obs.nodes if n.id == action.target_id), None)
    xy = _action_norm_xy(action)
    if xy is None:
        return None
    x, y = xy
    return min(
        (n for n in obs.nodes if n.contains_norm(x, y)),
        key=lambda n: (n.box[2] - n.box[0]) * (n.box[3] - n.box[1]),
        default=None,
    )


def _target_label(action: AgentAction, node: Optional[UiNode]) -> str:
    if node is not None:
        short_name = (node.name or "").strip()[:32]
        return f'{node.role} "{short_name}"' if short_name else node.role
    if action.op in (*_POINTER_OPS, "scroll", "hscroll", "move"):
        xy = _action_norm_xy(action)
        if xy is not None:
            return f"{xy[0]},{xy[1]}"
    if action.op == "open":
        return (action.text or "")[:32]
    if action.op == "url":
        return (action.text or "")[:48]
    if action.op == "key":
        return action.keys or ""
    return ""


def _screen_sig(obs: AgentObservation) -> Tuple[int, str, str, str]:
    phash = obs.frame.phash if obs.frame is not None else ""
    return (int(obs.hwnd or 0), (obs.app_exe or "").casefold(), (obs.window_title or "").casefold(), phash)


def _click_px_for_action(action: AgentAction, obs: AgentObservation) -> Optional[Tuple[int, int]]:
    if obs.frame is None or action.op not in (*_POINTER_OPS, "scroll", "hscroll", "drag"):
        return None
    node = _find_target_node(action, obs)
    if action.op == "drag":
        if action.x2 is not None and action.y2 is not None:
            return norm_to_screen(action.x2, action.y2, obs.frame)
        return None
    xy = _action_norm_xy(action, node)
    if xy is None:
        return None
    return norm_to_screen(xy[0], xy[1], obs.frame)


def _app_already_focused(app_name: str, obs: AgentObservation) -> bool:
    if not app_name or not obs.app_exe:
        return False
    if (obs.window_state or "").casefold() in ("minimized", "desktop"):
        return False
    query = _normalize_app_token(app_name)
    if not query:
        return False
    hint = _APP_EXE_HINTS.get(query, query)
    exe_stem = obs.app_exe.removesuffix(".exe").casefold()
    if exe_stem in (hint, query):
        return True
    if exe_stem == "applicationframehost" and (obs.window_title or "").strip().casefold() == query:
        return True
    return False


@dataclass(frozen=True)
class _LoopEntry:
    fingerprint: Tuple[Any, ...]
    op: str
    xy: Optional[Tuple[int, int]]
    screen_sig: Tuple[int, str, str, str]
    status: str
    label: str


class LoopDetector:
    """Spatial + semantic repeat/cycle detector with two-stage recovery escalation."""

    def __init__(
        self,
        *,
        window_size: int = DEFAULT_LOOP_WINDOW,
        spatial_radius: float = DEFAULT_SPATIAL_MATCH_NORM_PX,
        max_unchanged_repeats: int = DEFAULT_MAX_UNCHANGED_REPEATS,
        max_consecutive_unchanged: int = DEFAULT_MAX_CONSECUTIVE_UNCHANGED,
        drawing_mode: bool = False,
    ) -> None:
        self.window_size = max(4, int(window_size))
        self.spatial_radius = float(spatial_radius)
        self.max_unchanged_repeats = max(1, int(max_unchanged_repeats))
        self.max_consecutive_unchanged = max(1, int(max_consecutive_unchanged))
        self.drawing_mode = bool(drawing_mode)

        self.entries: Deque[_LoopEntry] = deque(maxlen=self.window_size)
        self.once_counts: dict[str, int] = {}
        self.last_click = None
        self.repeat_click = False
        self._episode_spots: List[Tuple[str, Tuple[int, int]]] = []
        self._revisited_spots: List[Tuple[str, Tuple[int, int]]] = []
        self.typed_screens: List[Tuple[str, Tuple[int, str, str, str], str]] = []
        self.consecutive_unchanged = 0
        self.nudged = False
        self.cycle_nudged = False
        self.spot_nudged = False
        self.nudged_fp: Optional[Tuple[Tuple[Any, ...], Optional[Tuple[int, int]]]] = None
        self.recovery_hint = ""

    def fingerprint(
        self,
        action: AgentAction,
        obs: AgentObservation,
        node: Optional[UiNode] = None,
    ) -> Optional[Tuple[Any, ...]]:
        """Compute a canonical semantic + spatial fingerprint for `action`."""
        op = action.op
        if op in ("wait", "move", "ask", "done"):
            return None
        if node is None:
            node = _find_target_node(action, obs)

        if op == "key":
            parts = _normalize_key_parts(action.keys)
            pset = set(parts)
            if pset in ({"ctrl", "r"}, {"f5"}, {"ctrl", "shift", "r"}, {"ctrl", "f5"}, {"shift", "f5"}):
                return ("refresh",)
            if pset in ({"win", "down"},):
                return ("minimize",)
            return ("key", parts)

        if op in _POINTER_OPS:
            if node is not None:
                name_cf = (node.name or "").casefold().strip()
                if name_cf in ("reload", "refresh", "reload this page", "refresh this page"):
                    return ("refresh",)
                if name_cf in ("minimize", "minimise"):
                    return ("minimize",)
                return ("node", op, node.role.lower(), name_cf)
            xy = _action_norm_xy(action)
            if xy is not None:
                return ("xy", op, xy[0], xy[1])
            return ("xy", op, -1, -1)

        if op == "open":
            return ("open", _normalize_app_token(action.text))
        if op == "url":
            return ("url", _normalize_url(action.text))
        if op == "type":
            return ("type", action.text)
        if op in ("scroll", "hscroll"):
            direction = "up" if (action.dy or 0) > 0 else "down"
            return ("scroll", op, direction)
        if op == "drag":
            return ("drag", action.x, action.y, action.x2, action.y2)
        return ("raw", format_ril_subaction(action))

    def _matches(
        self,
        fp_a: Tuple[Any, ...],
        xy_a: Optional[Tuple[int, int]],
        fp_b: Tuple[Any, ...],
        xy_b: Optional[Tuple[int, int]],
    ) -> bool:
        if fp_a == fp_b:
            return True
        if (
            fp_a
            and fp_b
            and fp_a[0] in ("xy", "node")
            and fp_b[0] in ("xy", "node")
            and (fp_a[0] == "xy" or fp_b[0] == "xy")
            and fp_a[1] == fp_b[1]
            and xy_a is not None
            and xy_b is not None
        ):
            return math.dist(xy_a, xy_b) <= self.spatial_radius
        return False

    def _entries_match(self, a: _LoopEntry, b: _LoopEntry) -> bool:
        return self._matches(a.fingerprint, a.xy, b.fingerprint, b.xy)

    def _pointer_near(
        self,
        a: _LoopEntry,
        b: _LoopEntry,
        radius: float = DEFAULT_REPEAT_SPOT_NORM_PX,
    ) -> bool:
        return (
            a.op in _POINTER_OPS
            and b.op in _POINTER_OPS
            and a.op == b.op
            and a.xy is not None
            and b.xy is not None
            and math.dist(a.xy, b.xy) <= radius
        )

    def _detect_ab_cycle(self) -> bool:
        if len(self.entries) < 4:
            return False
        a, b, c, d = self.entries[-4], self.entries[-3], self.entries[-2], self.entries[-1]
        if (
            self._pointer_near(a, c, DEFAULT_REPEAT_SPOT_NORM_PX)
            and self._pointer_near(b, d, DEFAULT_REPEAT_SPOT_NORM_PX)
            and not self._pointer_near(a, b, DEFAULT_REPEAT_SPOT_NORM_PX)
        ):
            return True
        if not (
            self._entries_match(a, c)
            and self._entries_match(b, d)
            and not self._entries_match(a, b)
        ):
            return False
        # Require at least one stagnation signal so genuine multi-page forward
        # progress (e.g. click "Next" -> scroll -> click "Next" -> scroll) is not blocked.
        return (
            c.status in ("unchanged", "ok")
            or d.status in ("unchanged", "ok")
            or a.screen_sig == c.screen_sig
            or b.screen_sig == d.screen_sig
        )

    def check_hard_block(
        self,
        action: AgentAction,
        obs: AgentObservation,
        node: Optional[UiNode] = None,
    ) -> Optional[str]:
        """Immediate hard-once guard for idempotency-unsafe duplicate actions."""
        fp = self.fingerprint(action, obs, node)
        if fp is None:
            return None
        if fp == ("refresh",):
            if self.once_counts.get("refresh", 0) >= 1:
                return "Refresh already sent. Check the page before retrying."
        elif fp == ("minimize",):
            if self.once_counts.get("minimize", 0) >= 1:
                return "Minimize already sent. Check the window before retrying."
        elif fp[0] == "type":
            sig = _screen_sig(obs)
            for prev_text, prev_sig, prev_status in self.typed_screens:
                if prev_text == action.text and (prev_status == "unchanged" or prev_sig == sig):
                    return "Identical text already typed on an unchanged screen. Check the input field."
        if action.op in _POINTER_OPS:
            if self.drawing_mode and action.op == "drag":
                return None
            xy = _action_norm_xy(action) or _action_norm_xy(action, node)
            if self.last_click:
                hwnd, monitor, op, point = self.last_click
                # Animated pixels and renumbered UIA references aren't evidence of progress.
                if (hwnd == obs.hwnd and monitor == getattr(obs.frame, "monitor_rect", None)
                        and op == action.op and xy and math.dist(xy, point) <= CLICK_JITTER_NORM_PX):
                    self.repeat_click = True
                    return "Already clicked here. Stopped before repeating the click."
            if xy is not None:
                prior_hits = sum(
                    1
                    for prev_op, prev_xy in self._episode_spots
                    if prev_op == action.op and math.dist(xy, prev_xy) <= DEFAULT_REPEAT_SPOT_NORM_PX
                )
                if prior_hits >= 2:
                    self.repeat_click = True
                    return f"Already clicked near ({xy[0]},{xy[1]}) twice. Stopped before repeating."
        return None

    def check_idempotent(
        self,
        action: AgentAction,
        obs: AgentObservation,
    ) -> Optional[Tuple[str, str]]:
        """Short-circuit `open!"App"` when that app is already open and focused."""
        if action.op == "open" and _app_already_focused(action.text, obs):
            hint = f"App '{action.text}' is already open and focused; emit «done» if goal is satisfied."
            self.recovery_hint = hint
            return "Already focused", hint
        return None

    def mark_dispatched(
        self,
        action: AgentAction,
        obs: AgentObservation,
        node: Optional[UiNode] = None,
    ) -> None:
        self.last_click = None
        if action.op in _POINTER_OPS:
            if self.drawing_mode and action.op == "drag":
                return None
            xy = _action_norm_xy(action) or _action_norm_xy(action, node)
            if xy:
                self.last_click = (obs.hwnd, getattr(obs.frame, "monitor_rect", None), action.op, xy)
        fp = self.fingerprint(action, obs, node)
        if fp == ("refresh",):
            self.once_counts["refresh"] = self.once_counts.get("refresh", 0) + 1
        elif fp == ("minimize",):
            self.once_counts["minimize"] = self.once_counts.get("minimize", 0) + 1

    def record_typed(self, action: AgentAction, obs: AgentObservation, status: str) -> None:
        """Record an earlier `type` sub-action from a multi-action chain."""
        if action.op == "type":
            self.typed_screens.append((action.text, _screen_sig(obs), status))

    def record(
        self,
        action: AgentAction,
        obs: AgentObservation,
        receipt: StepReceipt,
        node: Optional[UiNode] = None,
    ) -> Optional[str]:
        """Record a post-settle action outcome. Returns a stuck cause only on Stage 2 stop."""
        if action.op in ("wait", "move", "ask", "done"):
            return None
        if node is None:
            node = _find_target_node(action, obs)
        fp = self.fingerprint(action, obs, node)
        if fp is None:
            return None

        xy = _action_norm_xy(action, node)
        sig = _screen_sig(obs)
        label = _target_label(action, node)

        if receipt.detail == "Already focused":
            self.entries.append(_LoopEntry(fp, action.op, xy, sig, receipt.status, label))
            return None

        if fp[0] == "type":
            self.typed_screens.append((action.text, sig, receipt.status))

        entry = _LoopEntry(fp, action.op, xy, sig, receipt.status, label)
        self.entries.append(entry)

        in_cycle = self._detect_ab_cycle()

        if receipt.status == "unchanged":
            self.consecutive_unchanged += 1
            matching_unchanged = sum(
                1 for e in self.entries if e.status == "unchanged" and self._entries_match(e, entry)
            )
            matches_nudged = (
                self.nudged_fp is not None
                and self._matches(fp, xy, self.nudged_fp[0], self.nudged_fp[1])
            )
            already_selected = bool(
                node is not None
                and action.op in _POINTER_OPS
                and "selected" in {s.lower() for s in (node.states or ())}
            )

            # Stage 2: Hard Stop after a recovery nudge or hitting consecutive limit.
            if self.consecutive_unchanged >= self.max_consecutive_unchanged:
                return f"Screen unchanged for {self.consecutive_unchanged} consecutive actions."
            if matches_nudged and matching_unchanged >= self.max_unchanged_repeats:
                return f"Repeated unchanged action ({label or action.op}) after recovery hint."
            if in_cycle and self.cycle_nudged:
                return "Stuck in alternating A-B-A-B action loop after recovery hint."

            # Stage 1: Soft Recovery Nudge injected into the next observation.
            if in_cycle:
                self.cycle_nudged = True
                self.nudged = True
                self.nudged_fp = (fp, xy)
                self.recovery_hint = (
                    "Detected alternating A-B-A-B loop with no progress. "
                    "Do NOT repeat these actions; try a keyboard shortcut, scroll, open, «done», or «ask»."
                )
            elif already_selected:
                self.nudged = True
                self.nudged_fp = (fp, xy)
                target_name = (node.name or node.role) if node is not None else label
                self.recovery_hint = (
                    f"Target '{target_name}' is already selected; emit «done» or choose a different control."
                )
            else:
                self.nudged = True
                self.nudged_fp = (fp, xy)
                self.recovery_hint = (
                    f"Previous action ({label or format_ril_subaction(action)}) produced NO visual or focus change. "
                    "Do NOT repeat the same coordinates/action; try a keyboard shortcut, scroll, open, «done» if satisfied, or «ask»."
                )
            return None

        # Relax canvas drag revisit blocking when drawing in Paint so closing shapes works.
        if self.drawing_mode and action.op == "drag":
            self.consecutive_unchanged = 0
            self.nudged = False
            self.cycle_nudged = False
            self.nudged_fp = None
            self.recovery_hint = ""
            return None

        # Action reported changed/ok.
        if in_cycle:
            if self.cycle_nudged:
                return "Stuck in alternating A-B-A-B action loop after recovery hint."
            self.cycle_nudged = True
            self.nudged = True
            self.nudged_fp = (fp, xy)
            self.recovery_hint = (
                "Detected alternating A-B-A-B action loop. "
                "Stop alternating and try a different strategy (shortcut, scroll, open, «done», or «ask»)."
            )
            return None

        # Cross-hwnd & full-episode repeat-spot detection (catches taskbar toggle,
        # dropdown oscillation, and multi-spot A-B-C-A-D-C navigation wandering).
        # Relaxed for canvas `drag` strokes in Paint/drawing mode so closing shapes works.
        if action.op in _POINTER_OPS and xy is not None and not (self.drawing_mode and action.op == "drag"):
            self._episode_spots.append((action.op, xy))
            spot_hits = sum(
                1
                for prev_op, prev_xy in self._episode_spots
                if prev_op == action.op and math.dist(xy, prev_xy) <= DEFAULT_REPEAT_SPOT_NORM_PX
            )
            if spot_hits >= 2:
                already_tracked = any(
                    r_op == action.op and math.dist(xy, r_xy) <= DEFAULT_REPEAT_SPOT_NORM_PX
                    for r_op, r_xy in self._revisited_spots
                )
                if not already_tracked:
                    self._revisited_spots.append((action.op, xy))
                matches_nudged = (
                    self.nudged_fp is not None
                    and self._matches(fp, xy, self.nudged_fp[0], self.nudged_fp[1])
                )
                if (
                    spot_hits >= 3
                    or (self.spot_nudged and matches_nudged)
                    or (len(self._episode_spots) >= 5 and len(self._revisited_spots) >= 2)
                ):
                    return f"Repeated clicking near ({xy[0]},{xy[1]}) across recent steps."
                self.spot_nudged = True
                self.nudged = True
                self.nudged_fp = (fp, xy)
                self.recovery_hint = (
                    f"Already clicked near ({xy[0]},{xy[1]}) — do NOT click it again; "
                    "finish if done or pick a different control."
                )
                return None

        self.consecutive_unchanged = 0
        self.nudged = False
        self.cycle_nudged = False
        self.nudged_fp = None
        self.recovery_hint = ""
        return None


def _repeat_key(action: AgentAction, obs: AgentObservation):
    """Backward-compatible wrapper exposing canonical fingerprint for callers/tests."""
    return LoopDetector().fingerprint(action, obs)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one closed-loop CUA goal execution."""

    status: str  # "done" | "ask" | "blocked" | "stopped" | "stuck" | "max_steps" | "error"
    goal: str
    steps: int
    receipts: Tuple[StepReceipt, ...]
    message: str = ""
    turn_id: str = ""
    epoch: int = 0
    elapsed_ms: float = 0.0


class CuaRunner:
    """Runs one goal to completion in a closed observe-decide-act-verify loop."""

    def __init__(
        self,
        perception,
        actuator,
        backend: PolicyBackend,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_history: int = DEFAULT_MAX_HISTORY,
        max_unchanged_repeats: int = DEFAULT_MAX_UNCHANGED_REPEATS,
        max_consecutive_unchanged: int = DEFAULT_MAX_CONSECUTIVE_UNCHANGED,
        streaming_dispatch: bool = True,
        clarify_on_stuck: bool = False,
        enable_done_gate: bool = False,
        adaptive_quality: bool = False,
        on_step: Optional[Callable[[int, AgentObservation, StepReceipt], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        memory_retriever=None,
        memory_consolidator=None,
        allow_personal_memory: bool = True,
    ) -> None:
        self.perception = perception
        self.actuator = actuator
        self.backend = backend
        self.max_steps = max(1, int(max_steps))
        self.max_history = max(1, int(max_history))
        self.max_unchanged_repeats = max(1, int(max_unchanged_repeats))
        self.max_consecutive_unchanged = max(1, int(max_consecutive_unchanged))
        self.streaming_dispatch = bool(streaming_dispatch)
        self.clarify_on_stuck = bool(clarify_on_stuck)
        self.enable_done_gate = bool(enable_done_gate)
        self.adaptive_quality = bool(adaptive_quality)
        self.on_step = on_step
        self.on_status = on_status
        self.memory_retriever = memory_retriever
        self.memory_consolidator = memory_consolidator
        self.allow_personal_memory = bool(allow_personal_memory)

        self._lock = threading.Lock()
        self._active_stop: Optional[threading.Event] = None
        self._epoch = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def cancel(self) -> None:
        """Immediately cancel the active CUA turn and abort any in-flight backend call."""
        with self._lock:
            stop = self._active_stop
        if stop is not None:
            stop.set()
        try:
            self.backend.cancel_inflight()
        except Exception:
            pass

    def _refresh_hwnd(self, obs: AgentObservation) -> AgentObservation:
        driver = getattr(self.actuator, "driver", None)
        fg_fn = getattr(driver, "foreground_hwnd", None) if driver is not None else None
        if callable(fg_fn):
            try:
                fg = int(fg_fn() or 0)
                if fg and fg != obs.hwnd:
                    return replace(obs, hwnd=fg)
            except Exception:
                pass
        return obs

    def _run_final_settle(
        self,
        obs: AgentObservation,
        before_hwnd: int,
        last_r: StepReceipt,
        stop_ev: threading.Event,
        *,
        before_state=None,
    ) -> Tuple[StepReceipt, str]:
        """Run multi-signal settle verification (falling back cleanly to `_verify_settle`)."""
        click_px = _click_px_for_action(last_r.action, obs)
        if hasattr(self.actuator, "verify_settle_delta"):
            timeout_s = (
                getattr(self.actuator, "open_settle_timeout_s", None)
                if last_r.action.op in ("open", "url")
                else None
            )
            kwargs: dict[str, Any] = {"click_px": click_px}
            if before_state is not None:
                kwargs["before_state"] = before_state
            if timeout_s is not None:
                kwargs["timeout_s"] = timeout_s
            delta = self.actuator.verify_settle_delta(obs, before_hwnd, stop_ev, **kwargs)
            if stop_ev.is_set():
                return last_r, ""
            has_probe = (
                getattr(self.actuator, "quick_probe_fn", None) is not None
                or getattr(self.actuator, "quick_frame_fn", None) is not None
                or getattr(self.actuator, "light_state_fn", None) is not None
            )
            if delta.changed:
                new_status = "changed"
            elif has_probe:
                new_status = "unchanged"
            else:
                new_status = last_r.status
            detail = f"{last_r.detail} {delta.summary}".strip() if delta.summary else last_r.detail
            updated = StepReceipt(
                action=last_r.action,
                status=new_status,
                pixel_delta=delta.global_delta_pct,
                focus_changed=delta.hwnd_changed,
                detail=detail,
                elapsed_ms=last_r.elapsed_ms,
            )
            return updated, delta.summary

        if hasattr(self.actuator, "_verify_settle"):
            delta_pct, focused = self.actuator._verify_settle(obs, before_hwnd, stop_ev)
            if stop_ev.is_set():
                return last_r, ""
            threshold = getattr(self.actuator, "pixel_change_threshold", 0.35)
            has_probe = (
                getattr(self.actuator, "quick_probe_fn", None) is not None
                or getattr(self.actuator, "quick_frame_fn", None) is not None
            )
            if focused or delta_pct >= threshold:
                new_status = "changed"
            elif has_probe:
                new_status = "unchanged"
            else:
                new_status = last_r.status
            note = (
                f"CHANGED (px={delta_pct:.1f}%)" if new_status == "changed"
                else (f"NO_CHANGE (px={delta_pct:.1f}%)" if new_status == "unchanged" else "")
            )
            updated = StepReceipt(
                action=last_r.action,
                status=new_status,
                pixel_delta=delta_pct,
                focus_changed=focused,
                detail=last_r.detail,
                elapsed_ms=last_r.elapsed_ms,
            )
            return updated, note

        return last_r, ""

    def run(
        self,
        goal: str,
        *,
        stop: Optional[threading.Event] = None,
        trace=None,
        turn=None,
        include_ui: bool = True,
        som: bool = False,
        timeout_s: float = 90.0,
        max_steps: Optional[int] = None,
        turn_id_override: Optional[str] = None,
        resume=None,
        resume_hwnd: int = 0,
    ) -> RunResult:
        """Execute `goal` in a closed loop until done, ask, blocked, stuck, stopped, or max_steps."""
        started = time.monotonic()
        deadline = started + max(1.0, float(timeout_s))
        stop_ev = stop if stop is not None else threading.Event()
        eff_max_steps = max(1, int(max_steps)) if max_steps is not None else self.max_steps

        with self._lock:
            if self._active_stop is not None and self._active_stop is not stop_ev:
                self._active_stop.set()
                try:
                    self.backend.cancel_inflight()
                except Exception:
                    pass
            self._active_stop = stop_ev
            self._epoch += 1
            epoch = self._epoch

        if turn is None and trace is not None:
            turn = trace.begin_turn()
        turn_id = turn_id_override or getattr(turn, "id", f"turn-{epoch}")

        history: Deque[StepSummary] = deque(maxlen=self.max_history)
        all_receipts: List[StepReceipt] = []
        steps_taken = 0
        consecutive_waits = 0
        last_input_at: Optional[float] = None
        resume_target = None
        fill_page = bool(resume and page_request(goal))
        pending_field = None
        single_click = _single_click_request(goal)
        if resume or (single_click and self.adaptive_quality):
            include_ui = True
        refresh_goal = _is_refresh_goal(goal)
        goal_uses_clipboard = bool(_CLIPBOARD_GOAL_RE.search(goal or ""))
        copied_in_turn = False
        executed_ops: set[str] = set()
        drag_count = 0
        had_meaningful_change = False
        prefetched_obs: Optional[AgentObservation] = None
        last_delta_note = ""
        last_app_exe = ""
        last_window_title = ""
        last_missed_xy: Optional[Tuple[int, int]] = None
        prev_ui_nodes: Tuple[UiNode, ...] = ()
        memory_hints: Tuple[str, ...] = ()
        injected_item_ids: List[str] = []
        last_mem_app: Optional[str] = None

        detector = LoopDetector(
            max_unchanged_repeats=self.max_unchanged_repeats,
            max_consecutive_unchanged=self.max_consecutive_unchanged,
            drawing_mode=_is_drawing_context(goal),
        )

        if hasattr(self.perception, "reset"):
            try:
                self.perception.reset()
            except Exception:
                pass

        def _clarify_message() -> str:
            app_label = (last_app_exe or "").removesuffix(".exe").strip() or (last_window_title or "").strip() or "this window"
            return f"I'm unsure which button to click in {app_label} for '{goal}' — could you name the control or app?"

        def finish(status: str, message: str = "") -> RunResult:
            with self._lock:
                if self._active_stop is stop_ev:
                    self._active_stop = None
            if not resume and self.memory_consolidator is not None and status in ("done", "stuck", "blocked"):
                try:
                    self.memory_consolidator.record_cua_outcome(
                        goal=goal,
                        status=status,
                        app_exe=last_app_exe,
                        steps=tuple(history),
                        injected_item_ids=tuple(injected_item_ids),
                        turn_id=turn_id,
                        window_title=last_window_title,
                    )
                except Exception:
                    pass
            if resume and status in ("error", "stuck"):
                message = "Could not verify the next form action. Review the fields before continuing."
            return RunResult(
                status=status,
                goal=goal,
                steps=steps_taken,
                receipts=tuple(all_receipts),
                message=message,
                turn_id=turn_id,
                epoch=epoch,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )

        for step in range(1, eff_max_steps + 1):
            if stop_ev.is_set():
                return finish("stopped", "Cancelled")
            if time.monotonic() >= deadline:
                return finish("error", "Goal timed out")

            steps_taken = step
            if prefetched_obs is not None:
                obs = replace(
                    prefetched_obs,
                    step=step,
                    max_steps=eff_max_steps,
                    history=tuple(history),
                    last_delta="",
                    recovery_hint="",
                    memory_hints=(),
                )
                prefetched_obs = None
            else:
                with (turn.span("perception") if turn is not None else nullcontext()):
                    cap_kwargs: dict[str, Any] = dict(
                        turn_id=turn_id,
                        epoch=epoch,
                        step=step,
                        max_steps=eff_max_steps,
                        history=tuple(history),
                        include_ui=include_ui,
                        som=som,
                    )
                    opt_kwargs: dict[str, Any] = {}
                    try:
                        import inspect as _inspect
                        cap_sig = _inspect.signature(self.perception.capture)
                        has_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in cap_sig.parameters.values())
                        if last_missed_xy is not None and (has_kw or "retry_marker_norm" in cap_sig.parameters):
                            opt_kwargs["retry_marker_norm"] = last_missed_xy
                        if self.adaptive_quality and (has_kw or "adaptive_quality" in cap_sig.parameters):
                            opt_kwargs["adaptive_quality"] = True
                    except (TypeError, ValueError):
                        pass
                    if opt_kwargs:
                        try:
                            obs = self.perception.capture(goal, **cap_kwargs, **opt_kwargs)
                        except TypeError as exc:
                            if "unexpected keyword argument" not in str(exc):
                                raise
                            obs = self.perception.capture(goal, **cap_kwargs)
                    else:
                        obs = self.perception.capture(goal, **cap_kwargs)

            if stop_ev.is_set():
                return finish("stopped", "Cancelled after perception")

            last_app_exe = obs.app_exe or last_app_exe
            last_window_title = obs.window_title or last_window_title
            if _is_drawing_context(goal, last_app_exe, last_window_title):
                detector.drawing_mode = True
            if prev_ui_nodes and obs.nodes:
                try:
                    from app.desktop_perception import diff_ui_nodes
                    ui_diff = diff_ui_nodes(prev_ui_nodes, obs.nodes)
                    if ui_diff and ui_diff not in last_delta_note:
                        last_delta_note = f"{last_delta_note} {ui_diff}".strip()
                except Exception:
                    pass
            prev_ui_nodes = obs.nodes

            if self.on_status is not None:
                try:
                    from app.agent_cursor import _short_app_name, clamp_bubble_text
                    app_short = _short_app_name(obs.app_exe, obs.window_title)
                    self.on_status(clamp_bubble_text(f"Looking at {app_short}" if app_short else "Looking at screen"))
                except Exception:
                    pass

            # Zero-GPU persistent memory retrieval (once per goal + refresh on app change).
            if not resume and self.memory_retriever is not None and (step == 1 or obs.app_exe != last_mem_app):
                try:
                    ui_labels = tuple(n.name for n in obs.nodes if n.name)[:16]
                    mem_res = self.memory_retriever.retrieve(
                        goal,
                        app_exe=obs.app_exe,
                        window_title=obs.window_title,
                        ui_labels=ui_labels,
                        allow_personal=self.allow_personal_memory,
                    )
                    memory_hints = tuple(getattr(mem_res, "lines", ()))
                    new_ids: List[str] = []
                    for iid in getattr(mem_res, "item_ids", ()):
                        if iid not in injected_item_ids:
                            injected_item_ids.append(iid)
                            new_ids.append(iid)
                    if new_ids and self.memory_consolidator is not None and hasattr(self.memory_consolidator, "record_use"):
                        try:
                            self.memory_consolidator.record_use(tuple(new_ids), turn_id=turn_id)
                        except Exception:
                            pass
                    last_mem_app = obs.app_exe
                except Exception:
                    pass

            updates: dict[str, Any] = {}
            if last_input_at is not None:
                captured = obs.frame.ts if obs.frame else time.monotonic()
                updates["since_input_ms"] = max(0, round((captured - last_input_at) * 1000))
            if last_delta_note and not obs.last_delta:
                updates["last_delta"] = last_delta_note
            if detector.recovery_hint and not obs.recovery_hint:
                updates["recovery_hint"] = detector.recovery_hint
            if memory_hints and not obs.memory_hints:
                updates["memory_hints"] = memory_hints
            if resume:
                target = (obs.app_exe, obs.window_title, obs.target_tag)
                if resume_target is None:
                    resume_target = target
                if not resume_hwnd or obs.hwnd != resume_hwnd or target != resume_target:
                    return finish("ask", "Focus the original form window and try again.")
                if fill_page:
                    if pending_field:
                        previous, value = pending_field
                        if not any(n.id == previous.id and n.name == previous.name and n.value in (value, value[:32]) for n in obs.nodes):
                            return finish("ask", "The previous field could not be verified. Please review it.")
                        pending_field = None
                    field = next_field(obs)
                    if field is None:
                        if not any(r.action.op == "type" for r in all_receipts):
                            return finish("ask", "No supported blank fields detected. Check the form.")
                        return finish("done", "Supported fields filled. Review this page before continuing.")
                    if "focused" in field.states:
                        updates["goal"] = f"Type only the {field.name} value from my resume in the already focused field."
                        updates["history"] = ()
                        exact = resume.exact_value(field.name)
                        # Organization boundaries in flattened PDF text can be ambiguous.
                        # Require visual model agreement before entering those names.
                        confirm_name = bool(exact and re.search(r"\b(university|college|employer)\b", field.name, re.I))
                updates["resume_context"] = resume.context(obs)
            if not resume and (goal_uses_clipboard or copied_in_turn) and not obs.clipboard_preview:
                try:
                    is_pwd = "password" in (obs.focused_control or "").lower()
                    clip_prev = sanitize_clipboard_preview(
                        read_clipboard_text(max_chars=400),
                        max_chars=140,
                        redact=is_pwd,
                    )
                    if clip_prev:
                        updates["clipboard_preview"] = clip_prev
                except Exception:
                    pass
            if updates:
                obs = replace(obs, **updates)

            chain_obs = obs
            chain_nodes: List[Optional[UiNode]] = []
            chain_obs_log: List[AgentObservation] = []
            last_chain_op = ""
            last_chain_keys = ""
            step_before_state = None
            if hasattr(self.actuator, "_read_light_state"):
                try:
                    step_before_state = self.actuator._read_light_state(obs.hwnd, obs)
                except Exception:
                    step_before_state = None

            def dispatch(action: AgentAction, settle: bool) -> StepReceipt:
                nonlocal last_input_at, chain_obs, last_chain_op, last_chain_keys, copied_in_turn
                if stop_ev.is_set():
                    return StepReceipt(action, "stopped", detail="Cancelled before actuation")
                if single_click and action.op in ("double", "triple"):
                    return StepReceipt(action, "blocked", detail="Only one click was requested.")
                # Inter-step micro-settle in chains (click/open -> type/key, or ctrl+l/ctrl+a -> ctrl+c/ctrl+v).
                allow_focus_tx = False
                if last_chain_op in ("click", "double", "open", "url") and action.op in ("type", "key"):
                    stop_ev.wait(0.055)
                    if stop_ev.is_set():
                        return StepReceipt(action, "stopped", detail="Cancelled before actuation")
                    chain_obs = self._refresh_hwnd(chain_obs)
                    allow_focus_tx = True
                elif (
                    last_chain_op == "key"
                    and action.op == "key"
                    and _normalize_key_parts(last_chain_keys) in (("ctrl", "l"), ("a", "ctrl"))
                    and _normalize_key_parts(action.keys) in (("c", "ctrl"), ("ctrl", "x"), ("ctrl", "v"))
                ):
                    # Let the browser/editor finish selecting the address bar or text before copying/pasting.
                    stop_ev.wait(0.10)
                    if stop_ev.is_set():
                        return StepReceipt(action, "stopped", detail="Cancelled before actuation")
                    allow_focus_tx = True
                node = _find_target_node(action, chain_obs)

                if resume:
                    reason = resume.block_reason(action, chain_obs, node)
                    if not reason and action.op in ("click", "type"):
                        if not self.perception.form_target_current(chain_obs, node if action.op == "click" else None):
                            reason = "The form or field changed. Focus the intended field and try again."
                    if reason:
                        return StepReceipt(action, "blocked", detail=reason)
                if action.op not in ("wait", "move", "ask", "done"):
                    hard_block = detector.check_hard_block(action, chain_obs, node)
                    if hard_block is not None:
                        return StepReceipt(action, "blocked", detail=hard_block)
                    idem = detector.check_idempotent(action, chain_obs)
                    if idem is not None:
                        detail, _hint = idem
                        return StepReceipt(action, "changed", detail=detail)
                    detector.mark_dispatched(action, chain_obs, node)

                if stop_ev.is_set():
                    return StepReceipt(action, "stopped", detail="Cancelled before actuation")

                with (turn.span("actuation") if turn is not None else nullcontext()):
                    if allow_focus_tx:
                        try:
                            receipt = self.actuator.execute(
                                action, chain_obs, stop_ev, verify_settle=settle,
                                allow_focus_transition=True,
                            )
                        except TypeError:
                            receipt = self.actuator.execute(action, chain_obs, stop_ev, verify_settle=settle)
                    else:
                        receipt = self.actuator.execute(action, chain_obs, stop_ev, verify_settle=settle)
                if action.op not in ("wait", "move", "ask", "done"):
                    last_input_at = time.monotonic()
                    last_chain_op = action.op
                    last_chain_keys = action.keys if action.op == "key" else ""
                    if action.op == "key" and _normalize_key_parts(action.keys) in (("c", "ctrl"), ("ctrl", "x")):
                        copied_in_turn = True
                    chain_obs = self._refresh_hwnd(chain_obs)
                return receipt

            streamed_receipts: List[StepReceipt] = []
            stream_halted = False

            def handle_streamed(action: AgentAction) -> None:
                nonlocal stream_halted
                if single_click and streamed_receipts and streamed_receipts[-1].action.op in _POINTER_OPS:
                    return
                if stream_halted or stop_ev.is_set():
                    stream_halted = True
                    if stop_ev.is_set():
                        try:
                            self.backend.cancel_inflight()
                        except Exception:
                            pass
                    return
                step_obs = chain_obs
                node = _find_target_node(action, step_obs)
                receipt = dispatch(action, False)
                streamed_receipts.append(receipt)
                chain_nodes.append(node)
                chain_obs_log.append(step_obs)
                all_receipts.append(receipt)
                if receipt.status in ("done", "ask", "blocked", "failed", "stopped"):
                    stream_halted = True
                    if receipt.status in ("ask", "blocked", "stopped"):
                        try:
                            self.backend.cancel_inflight()
                        except Exception:
                            pass

            if stop_ev.is_set():
                return finish("stopped", "Cancelled before policy call")

            try:
                with (turn.span("selection") if turn is not None else nullcontext()):
                    direct = _direct_click(obs) if single_click and self.adaptive_quality and not resume else None
                    if fill_page and "focused" not in field.states:
                        actions = [AgentAction("click", target_id=field.id)]
                    elif fill_page and exact and not confirm_name:
                        # Copy unambiguous facts locally, including contact details.
                        actions = [AgentAction("type", text=exact)]
                        pending_field = (field, exact)
                    elif direct:
                        actions = [direct]
                    else:
                        actions = self.backend.decide(
                            obs, stop_ev,
                            on_action=handle_streamed if self.streaming_dispatch and not resume else None,
                        )
                        if resume:
                            # Re-observe focus after every input, even for a model-generated chain.
                            actions = actions[:1]
                            if fill_page:
                                if not actions or actions[0].op != "type":
                                    return finish("ask", f"Please review the blank {field.name} field.")
                                if confirm_name and actions[0].text.strip().casefold() != exact.casefold():
                                    return finish("ask", f"Please confirm the {field.name} value.")
                                if not resume.supports_value(actions[0].text):
                                    return finish("ask", f"Unverified value for {field.name}. Please review.")
                                pending_field = (field, actions[0].text)
            except Exception as exc:
                if stop_ev.is_set():
                    return finish("stopped", "Cancelled during policy call")
                if streamed_receipts and streamed_receipts[-1].status == "ask":
                    if self.on_step is not None:
                        for s_obs, s_rec in zip(chain_obs_log, streamed_receipts):
                            self.on_step(step, s_obs, s_rec)
                    a_rec = streamed_receipts[-1]
                    a_node = chain_nodes[-1] if chain_nodes else None
                    history.append(
                        StepSummary(
                            step=step,
                            ril=format_ril([r.action for r in streamed_receipts]),
                            status="ask",
                            detail=a_rec.detail,
                            target_label=_target_label(a_rec.action, a_node),
                            delta_note=a_rec.detail,
                        )
                    )
                    return finish("ask", a_rec.detail)
                if streamed_receipts and streamed_receipts[-1].status == "blocked":
                    if self.on_step is not None:
                        for s_obs, s_rec in zip(chain_obs_log, streamed_receipts):
                            self.on_step(step, s_obs, s_rec)
                    b_rec = streamed_receipts[-1]
                    b_node = chain_nodes[-1] if chain_nodes else None
                    history.append(
                        StepSummary(
                            step=step,
                            ril=format_ril([r.action for r in streamed_receipts]),
                            status="blocked",
                            detail=b_rec.detail,
                            target_label=_target_label(b_rec.action, b_node),
                            delta_note=b_rec.detail,
                        )
                    )
                    if detector.repeat_click and self.clarify_on_stuck and not (had_meaningful_change and (single_click or refresh_goal)):
                        return finish("ask", _clarify_message())
                    return finish("stuck" if detector.repeat_click else "blocked", b_rec.detail)
                return finish("error", str(exc) or type(exc).__name__)

            if stop_ev.is_set():
                return finish("stopped", "Cancelled")

            if not actions and not streamed_receipts:
                return finish("error", "Backend returned no RIL actions")

            # Execute any actions not already dispatched via streaming callback.
            step_receipts: List[StepReceipt] = list(streamed_receipts)
            remaining = actions[len(streamed_receipts):]
            if single_click and streamed_receipts and streamed_receipts[-1].action.op in _POINTER_OPS:
                remaining = []
            for idx, action in enumerate(remaining):
                if stream_halted or stop_ev.is_set():
                    break
                is_last = idx == len(remaining) - 1 or (single_click and action.op in _POINTER_OPS)
                step_obs = chain_obs
                node = _find_target_node(action, step_obs)
                receipt = dispatch(action, is_last)
                step_receipts.append(receipt)
                chain_nodes.append(node)
                chain_obs_log.append(step_obs)
                all_receipts.append(receipt)
                if is_last or receipt.status in ("done", "ask", "blocked", "failed", "stopped"):
                    break

            if not step_receipts:
                return finish("stopped", "Cancelled")

            # Locate the last meaningful (non-wait/move/done/ask) action in the chain
            # so chains like «click!x,y>wait!500» still run settle verification and loop detection.
            meaningful_idx: Optional[int] = None
            for i in range(len(step_receipts) - 1, -1, -1):
                if step_receipts[i].action.op not in ("done", "ask", "wait", "move"):
                    meaningful_idx = i
                    break

            # Post-settle verification for fully streamed chains (skip idempotent "Already focused").
            delta_note = ""
            if streamed_receipts and not remaining and not stream_halted and meaningful_idx is not None:
                target_r = step_receipts[meaningful_idx]
                already_verified_clip = (
                    target_r.status == "changed"
                    and (target_r.detail or "").startswith(("Copied to clipboard", "Cut to clipboard"))
                )
                if target_r.detail != "Already focused" and not already_verified_clip:
                    target_obs = chain_obs_log[meaningful_idx] if meaningful_idx < len(chain_obs_log) else obs
                    updated, delta_note = self._run_final_settle(
                        target_obs,
                        obs.hwnd,
                        target_r,
                        stop_ev,
                        before_state=step_before_state,
                    )
                    if stop_ev.is_set():
                        return finish("stopped", "Cancelled during verification")
                    step_receipts[meaningful_idx] = updated
                    all_idx = len(all_receipts) - len(step_receipts) + meaningful_idx
                    all_receipts[all_idx] = updated
                else:
                    delta_note = target_r.detail
            else:
                last_delta_obj = getattr(self.actuator, "last_delta", None)
                if last_delta_obj is not None and getattr(last_delta_obj, "summary", ""):
                    delta_note = last_delta_obj.summary
                elif meaningful_idx is not None and step_receipts[meaningful_idx].status in ("changed", "unchanged"):
                    delta_note = step_receipts[meaningful_idx].detail
                elif step_receipts[-1].status in ("changed", "unchanged"):
                    delta_note = step_receipts[-1].detail

            # Emit on_step AFTER post-settle verification so telemetry logs true outcomes.
            if self.on_step is not None:
                for s_obs, s_rec in zip(chain_obs_log, step_receipts):
                    self.on_step(step, s_obs, s_rec)

            executed_actions = [r.action for r in step_receipts]
            step_ril = format_ril(executed_actions)
            final_receipt = step_receipts[-1]
            eval_idx = meaningful_idx if meaningful_idx is not None else len(step_receipts) - 1
            eval_receipt = step_receipts[eval_idx]
            eval_node = chain_nodes[eval_idx] if eval_idx < len(chain_nodes) else None
            eval_obs = chain_obs_log[eval_idx] if eval_idx < len(chain_obs_log) else obs
            label = _target_label(eval_receipt.action, eval_node)

            if not delta_note:
                if eval_receipt.status == "changed":
                    delta_note = f"CHANGED (px={eval_receipt.pixel_delta:.1f}%)"
                elif eval_receipt.status == "unchanged":
                    delta_note = f"NO_CHANGE (px={eval_receipt.pixel_delta:.1f}%)"
                else:
                    delta_note = eval_receipt.detail
            last_delta_note = delta_note

            summary_status = (
                final_receipt.status
                if final_receipt.status in ("done", "ask", "blocked", "failed", "stopped")
                else eval_receipt.status
            )
            history.append(
                StepSummary(
                    step=step,
                    ril=step_ril,
                    status=summary_status,
                    detail=eval_receipt.detail if summary_status == eval_receipt.status else final_receipt.detail,
                    target_label=label,
                    delta_note=delta_note,
                )
            )

            # Track missed-click crosshair marker for next step's vision capture.
            if eval_receipt.status == "unchanged" and eval_receipt.action.op in _POINTER_OPS:
                last_missed_xy = _action_norm_xy(eval_receipt.action, eval_node)
            elif eval_receipt.status == "changed":
                last_missed_xy = None

            # Terminal outcomes.
            if final_receipt.status == "done":
                # Benson DoneGate veto: verify chained meaningful action settled before accepting «done».
                if (
                    self.enable_done_gate
                    and meaningful_idx is not None
                    and step < eff_max_steps
                ):
                    if eval_receipt.status == "ok":
                        target_obs = chain_obs_log[meaningful_idx] if meaningful_idx < len(chain_obs_log) else obs
                        eval_receipt, _ = self._run_final_settle(
                            target_obs,
                            obs.hwnd,
                            eval_receipt,
                            stop_ev,
                            before_state=step_before_state,
                        )
                        step_receipts[meaningful_idx] = eval_receipt
                    if eval_receipt.status == "unchanged":
                        detector.recovery_hint = (
                            "Previous chained action produced NO change before «done»; verify and retry with a different strategy."
                        )
                        last_missed_xy = _action_norm_xy(eval_receipt.action, eval_node) if eval_receipt.action.op in _POINTER_OPS else last_missed_xy
                    else:
                        return finish("done", final_receipt.detail or "Completed")
                else:
                    return finish("done", final_receipt.detail or "Completed")
            if final_receipt.status == "ask":
                return finish("ask", final_receipt.detail)
            if final_receipt.status == "blocked":
                if detector.repeat_click and self.clarify_on_stuck:
                    return finish("ask", _clarify_message())
                return finish("stuck" if detector.repeat_click else "blocked", final_receipt.detail)
            if final_receipt.status == "failed":
                return finish("error", final_receipt.detail)
            if final_receipt.status == "stopped":
                return finish("stopped", final_receipt.detail or "Cancelled")
            if single_click and final_receipt.action.op in _POINTER_OPS:
                if final_receipt.status == "unchanged":
                    return finish("stuck", "Clicked once. No visible change confirmed.")
                return finish("done", "Click sent once.")

            for r in step_receipts:
                if r.status not in ("blocked", "failed", "stopped"):
                    executed_ops.add(r.action.op)
                    if r.action.op == "drag":
                        drag_count += 1
                    if r.status == "changed" and r.action.op not in ("wait", "move"):
                        had_meaningful_change = True

            step_delta_obj = getattr(self.actuator, "last_delta", None)
            # Tier 0B-1: Deterministic window-title arrival for single-destination navigation goals (0 ms).
            if (
                meaningful_idx is not None
                and eval_receipt.status == "changed"
                and eval_receipt.action.op in (*_POINTER_OPS, "key")
                and step_delta_obj is not None
                and getattr(step_delta_obj, "title_changed", False)
                and _title_confirms_navigation_goal(
                    goal,
                    getattr(step_delta_obj, "before_title", "") or eval_obs.window_title,
                    getattr(step_delta_obj, "after_title", ""),
                )
            ):
                return finish("done", f"Opened {getattr(step_delta_obj, 'after_title', '')[:80]}.")

            # Tier 0B-2: Simple refresh/reload goal confirmed after a single reload click or shortcut (0 ms).
            if (
                refresh_goal
                and meaningful_idx is not None
                and eval_receipt.status == "changed"
                and eval_receipt.action.op in (*_POINTER_OPS, "key")
            ):
                return finish("done", "Refresh triggered.")

            # Tier 0B-3: Opt-in zero-LLM DoneGate for settled simple goals (eliminates extra «done» turn).
            if self.enable_done_gate and not resume and meaningful_idx is not None:
                gate_msg = _is_done_gate_simple_goal(goal, step_receipts, eval_receipt, step_delta_obj, last_app_exe)
                if gate_msg:
                    return finish("done", gate_msg)

            # Wait loop guard.
            is_wait_only = all(a.op == "wait" for a in executed_actions)
            consecutive_waits = consecutive_waits + 1 if is_wait_only else 0
            if consecutive_waits >= 3:
                return finish("stuck", "Three waits without a decision. Check the window.")

            # Spatial + semantic loop detector with 2-stage recovery escalation.
            # Record earlier `type` sub-actions (e.g. inside `type!"x">key!return`) too.
            if not is_wait_only and meaningful_idx is not None:
                for i in range(meaningful_idx):
                    if step_receipts[i].action.op == "type":
                        t_obs = chain_obs_log[i] if i < len(chain_obs_log) else obs
                        detector.record_typed(step_receipts[i].action, t_obs, eval_receipt.status)
                stuck_reason = detector.record(eval_receipt.action, eval_obs, eval_receipt, eval_node)
                if stuck_reason is not None:
                    if self.clarify_on_stuck:
                        return finish("ask", _clarify_message())
                    return finish("stuck", f"{stuck_reason} Last action: {step_ril}.")

            # Tier 1: Optional dual-frame post-action completion verifier (used by grounding-biased
            # backends like DeskForgePolicy that opt in via `supports_completion_verifier = True`).
            # Reuses the captured post-action frame as Step N+1's observation if more steps are needed.
            verify_fn = (
                getattr(self.backend, "verify_done", None)
                if getattr(self.backend, "supports_completion_verifier", False) is True
                else None
            )
            if (
                callable(verify_fn)
                and not resume
                and not stop_ev.is_set()
                and meaningful_idx is not None
                and _should_verify_done(goal, eval_receipt.action, eval_receipt, step_delta_obj, executed_ops, drag_count=drag_count)
            ):
                with (turn.span("perception") if turn is not None else nullcontext()):
                    after_obs = self.perception.capture(
                        goal,
                        turn_id=turn_id,
                        epoch=epoch,
                        step=step + 1,
                        max_steps=eff_max_steps,
                        history=tuple(history),
                        include_ui=include_ui,
                        som=som,
                    )
                if stop_ev.is_set():
                    return finish("stopped", "Cancelled during verification")
                with (turn.span("verification") if turn is not None else nullcontext()):
                    verified_done = bool(verify_fn(eval_obs, after_obs, eval_receipt.action, step_delta_obj, stop_ev))
                if stop_ev.is_set():
                    return finish("stopped", "Cancelled during verification")
                if verified_done:
                    return finish("done", "Goal verified complete.")
                if step < eff_max_steps:
                    prefetched_obs = after_obs

        return finish("max_steps", f"Reached max steps ({eff_max_steps}) without completion.")
