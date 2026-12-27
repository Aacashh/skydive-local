"""Shared OS-free Real-Time Interaction Language (RIL v1) protocol for AakashDive CUA.

This module is the single 1:1 wire contract shared across:
  - Mistral Realtime API backend (`backends/mistral_cua.py`)
  - Local Qwen3.5-9B GGUF/LoRA backend (`backends/local_9b_cua.py`)
  - Core closed-loop Windows runtime (`desktop_perception.py`, `desktop_actuator.py`, `cua_loop.py`)
  - Multimodal SFT/GRPO training & environments (`training/cua_data.py`, `training/cua_env.py`, `training/cua_worker.py`)

No OS imports: must stay importable on CPU-only audit hosts, Linux/Colab trainers,
and unit test runners without pulling in uiautomation, ctypes, psutil, PIL, or Tk.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import threading
from typing import Callable, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

PROTOCOL_VERSION = "ril-v1"
MAX_CHAIN_ACTIONS = 3
MIN_WAIT_MS = 50
MAX_WAIT_MS = 2000
COORD_MAX = 1000

ALLOWED_OPS: Tuple[str, ...] = (
    "click",
    "double",
    "right",
    "middle",
    "triple",
    "move",
    "drag",
    "scroll",
    "hscroll",
    "type",
    "key",
    "open",
    "url",
    "wait",
    "ask",
    "done",
)

_POINTER_TARGET_OPS = frozenset({"click", "double", "right", "middle", "triple"})

RISKY_KEYWORDS = re.compile(
    r"\b(?:"
    r"send|submit|post now|publish|pay|pay now|buy|buy now|purchase|checkout|"
    r"place order|confirm order|transfer|wire|delete|remove|erase|format|"
    r"uninstall|sign out|log out|logout|install|download|reset|factory reset|"
    r"run as administrator|shutdown|restart|reboot|empty recycle|permanently"
    r")\b",
    re.IGNORECASE,
)

_RISKY_APPS = re.compile(
    r"\b(?:powershell|pwsh|cmd|command prompt|terminal|wt|regedit|diskpart|"
    r"format|bcdedit|powershell_ise|wsl|bash|sh)\b",
    re.IGNORECASE,
)

_RISKY_CHORDS = frozenset({
    "ctrl+e",
    "control+e",
    "f8",
    "ctrl+alt+f10",
    "ctrl+alt+del",
    "ctrl+alt+delete",
    "alt+f4",
    "win+r",
    "windows+r",
    "shift+delete",
    "shift+del",
})

_VALID_KEY_PART = re.compile(r"^[a-z0-9_]+$")

RIL_SYSTEM_PROMPT = """You are AakashDive, a real-time Windows desktop computer-use agent.
Look at the current screenshot, optional UI anchors, and recent step history, then output ONLY ONE compact RIL v1 command enclosed in «...» with no prose or markdown.

Grammar (chain up to 3 sub-actions with >):
  «click!x,y» or «click!@id»
  «double!x,y» or «double!@id»
  «right!x,y» or «right!@id»
  «middle!x,y» or «middle!@id»
  «triple!x,y» or «triple!@id»
  «move!x,y»
  «drag!x1,y1,x2,y2»
  «scroll!x,y,dy»   (dy negative scrolls down, positive scrolls up, e.g. -3 or 3)
  «hscroll!x,y,dx»  (dx negative scrolls left, positive scrolls right)
  «type!"text"»     (escape quotes as \\" and backslash as \\\\)
  «key!combo»       (e.g. return, tab, escape, backspace, ctrl+l, ctrl+a, ctrl+c, ctrl+v)
  «open!"App Name"» (launch or focus a desktop app fast)
  «url!"https://example.com"»
  «wait!ms»         (50..2000; use when UI is still loading or animating)
  «ask!"short question"» (use for ambiguity, missing targets, risky/irreversible confirmation, or user takeover)
  «done»            (use ONLY when the current screenshot confirms the goal is complete)

Rules:
- Coordinates x,y are integers in 0..1000 relative to the screenshot (0,0 top-left; 1000,1000 bottom-right).
- Check App, Title, State, Focused, Windows, and node states like (selected)/(checked) before acting.
- Prefer @id when an exact unambiguous UI anchor matches; use x,y for icons, canvas, or unlabeled controls.
- Chain short deterministic sequences (e.g. «click!@2>type!"hello">key!return»), max 3 sub-actions.
- If the current screen already satisfies the goal, emit «done» immediately. A changed screen alone does not justify another action.
- If Hist shows UNCHANGED or Recovery warns, NEVER repeat the same click/action — switch strategy (shortcut, scroll, open, done) or emit «ask!"..."».
- A recent input may still be pending. Use «wait!500» before retrying a dropped click. Never replay refresh, minimize or typing to test success. Ask if uncertain.
- Copy/paste: use «key!ctrl+l>key!ctrl+c» to copy the current browser URL, «key!ctrl+a>key!ctrl+c» to copy all text, and click the target box then «key!ctrl+v» to paste. Check Clip for current clipboard text.
- Never click send/submit/pay/delete/sign-out or enter passwords without explicit confirmation — emit «ask!"..."» instead."""

# Standard llama.cpp GBNF grammar enforcing exact RIL v1 syntax (0% syntax errors).
RIL_GBNF = r'''root ::= "«" action (">" action)? (">" action)? "»"
action ::= ptr-op "!" target | "move!" coord | "drag!" coord "," coord | "scroll!" coord "," signed-int | "hscroll!" coord "," signed-int | "type!" qstr | "key!" key-combo | "open!" qstr | "url!" url-str | "wait!" wait-ms | "ask!" qstr | "done"
ptr-op ::= "click" | "double" | "right" | "middle" | "triple"
target ::= "@" pos-int | coord
coord ::= norm-int "," norm-int
norm-int ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]
pos-int ::= [1-9] [0-9]?
signed-int ::= "-1000" | "1000" | "-"? [1-9] [0-9]? [0-9]?
wait-ms ::= "2000" | "1" [0-9] [0-9] [0-9] | [1-9] [0-9] [0-9] | [5-9] [0-9]
key-combo ::= key-part ("+" key-part)*
key-part ::= [a-z0-9_]+
qstr ::= "\"" qchar+ "\""
qchar ::= [^"\\\r\n«»] | "\\" ["\\nt]
url-str ::= "\"https://" url-char url-char url-char+ "\""
url-char ::= [A-Za-z0-9._~:/?#\[\]@!$&()*+,;=%-]
'''


def build_ril_gbnf(node_ids: Sequence[int]) -> str:
    """Build a dynamic RIL v1 GBNF grammar allowing ONLY existing `@id`s in `node_ids`.

    When `node_ids` is empty, `@id` references are disallowed entirely so the sampler
    can only emit normalized coordinates `x,y`.
    """
    valid = sorted({int(n) for n in node_ids if 1 <= int(n) <= 999}, key=lambda v: (-len(str(v)), v))
    if valid:
        id_alts = " | ".join(f'"@{n}"' for n in valid)
        target_rule = f"target ::= node-id | coord\nnode-id ::= {id_alts}"
    else:
        target_rule = "target ::= coord"
    lines: List[str] = []
    for line in RIL_GBNF.splitlines():
        if line.startswith("target ::="):
            lines.append(target_rule)
        elif line.startswith("pos-int ::=") and not valid:
            continue
        elif line.startswith("pos-int ::=") and valid:
            continue
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ScreenFrame:
    """One captured frame and its physical screen mapping."""

    jpeg_b64: str
    width: int
    height: int
    monitor_rect: Tuple[int, int, int, int] = (0, 0, 1920, 1080)
    dpi_scale: float = 1.0
    ts: float = 0.0
    phash: str = ""
    delta_pct: float = 100.0
    mime_type: str = "image/jpeg"
    src_size: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class UiNode:
    """One compact, interactive UI Automation anchor in normalized 0..1000 coordinates."""

    id: int
    role: str
    name: str
    box: Tuple[int, int, int, int]
    states: Tuple[str, ...] = ()
    value: str = ""
    parent: str = ""

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    def contains_norm(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.box
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass(frozen=True)
class StepSummary:
    """One compact historical turn summary kept in the rolling ring buffer."""

    step: int
    ril: str
    status: str
    detail: str = ""
    target_label: str = ""
    delta_note: str = ""


@dataclass(frozen=True)
class AgentAction:
    """One parsed RIL v1 primitive action."""

    op: str
    target_id: Optional[int] = None
    x: Optional[int] = None
    y: Optional[int] = None
    x2: Optional[int] = None
    y2: Optional[int] = None
    dy: Optional[int] = None
    text: str = ""
    keys: str = ""
    ms: Optional[int] = None
    raw: str = ""
    fx: Optional[float] = None
    fy: Optional[float] = None
    fx2: Optional[float] = None
    fy2: Optional[float] = None


@dataclass(frozen=True)
class StepReceipt:
    """Verified outcome of executing one AgentAction (or chain)."""

    action: AgentAction
    status: str  # "ok" | "changed" | "unchanged" | "blocked" | "failed" | "stopped" | "ask" | "done"
    pixel_delta: float = 0.0
    focus_changed: bool = False
    detail: str = ""
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class AgentObservation:
    """Complete O(1) policy input at one step of the closed loop."""

    turn_id: str
    epoch: int
    step: int
    max_steps: int
    goal: str
    app_exe: str
    window_title: str
    cursor_norm: Tuple[int, int]
    frame: Optional[ScreenFrame] = None
    nodes: Tuple[UiNode, ...] = ()
    history: Tuple[StepSummary, ...] = ()
    delta_pct: float = 100.0
    hwnd: int = 0
    target_tag: str = ""
    since_input_ms: Optional[int] = None
    window_state: str = ""
    open_windows: Tuple[str, ...] = ()
    focused_control: str = ""
    last_delta: str = ""
    recovery_hint: str = ""
    memory_hints: Tuple[str, ...] = ()
    clipboard_preview: str = ""
    resume_context: str = ""


@runtime_checkable
class PolicyBackend(Protocol):
    """Unified swappable policy contract for Mistral Realtime API and Local 9B."""

    def warm(self, stop: threading.Event) -> None:
        """Prepare connections/weights before the first turn."""
        ...

    def decide(
        self,
        obs: AgentObservation,
        stop: threading.Event,
        on_action: Optional[Callable[[AgentAction], None]] = None,
    ) -> List[AgentAction]:
        """Decide next RIL v1 actions for `obs`.

        If `on_action` is provided, streaming backends invoke it as soon as each
        chained sub-action completes (on `>` or `»`). Always returns the full
        list of parsed actions for the turn.
        """
        ...

    def cancel_inflight(self) -> None:
        """Abort any active HTTP/socket/model call immediately."""
        ...

    def close(self) -> None:
        """Release all network/GPU resources cleanly."""
        ...


# ---------------------------------------------------------------------------
# Coordinate conversion helpers
# ---------------------------------------------------------------------------

def norm_to_screen(x: int, y: int, frame: ScreenFrame) -> Tuple[int, int]:
    """Map normalized [0..1000] coordinates into physical screen pixels."""
    left, top, right, bottom = frame.monitor_rect
    w = max(1, right - left)
    h = max(1, bottom - top)
    nx = max(0, min(COORD_MAX, int(x)))
    ny = max(0, min(COORD_MAX, int(y)))
    px = left + round(nx * (w - 1) / COORD_MAX)
    py = top + round(ny * (h - 1) / COORD_MAX)
    return int(px), int(py)


def norm_float_to_screen(fx: float, fy: float, frame: ScreenFrame) -> Tuple[int, int]:
    """Map high-precision normalized [0.0..1.0] coordinates into physical screen pixels."""
    left, top, right, bottom = frame.monitor_rect
    w = max(1, right - left)
    h = max(1, bottom - top)
    cx = max(0.0, min(1.0, float(fx)))
    cy = max(0.0, min(1.0, float(fy)))
    px = left + round(cx * (w - 1))
    py = top + round(cy * (h - 1))
    return int(px), int(py)


def screen_to_norm(px: int, py: int, rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """Map physical screen pixels into normalized [0..1000] coordinates."""
    left, top, right, bottom = rect
    w = max(1, right - left)
    h = max(1, bottom - top)
    nx = round((px - left) * COORD_MAX / max(1, w - 1))
    ny = round((py - top) * COORD_MAX / max(1, h - 1))
    return max(0, min(COORD_MAX, int(nx))), max(0, min(COORD_MAX, int(ny)))


# ---------------------------------------------------------------------------
# RIL v1 escaping, formatting, and parsing
# ---------------------------------------------------------------------------

def _escape_ril_str(text: str) -> str:
    out: List[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            continue
        elif ch in ("«", "»"):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _parse_quoted(arg: str) -> str:
    if len(arg) < 2 or arg[0] != '"' or arg[-1] != '"':
        raise ValueError(f"Expected quoted string, got {arg!r}")
    inner = arg[1:-1]
    out: List[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("Dangling escape in RIL string")
            nxt = inner[i + 1]
            if nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            elif nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            else:
                raise ValueError(f"Unsupported escape \\{nxt} in RIL string")
            i += 2
        elif ch == '"':
            raise ValueError("Unescaped quote inside RIL string")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _parse_int(token: str, lo: int, hi: int, label: str) -> int:
    token = token.strip()
    if not re.fullmatch(r"-?[0-9]+", token):
        raise ValueError(f"Invalid {label}: {token!r}")
    val = int(token)
    if not (lo <= val <= hi):
        raise ValueError(f"{label} out of range [{lo}..{hi}]: {val}")
    return val


def _parse_coord_pair(parts: List[str]) -> Tuple[int, int]:
    if len(parts) != 2:
        raise ValueError(f"Expected x,y pair, got {parts!r}")
    return _parse_int(parts[0], 0, COORD_MAX, "x"), _parse_int(parts[1], 0, COORD_MAX, "y")


def parse_ril_subaction(segment: str) -> AgentAction:
    """Parse one sub-action inside «...» (without delimiters or `>`)."""
    seg = segment.strip()
    if not seg:
        raise ValueError("Empty RIL sub-action")
    if seg == "done":
        return AgentAction(op="done", raw="done")
    if "!" not in seg:
        raise ValueError(f"Missing '!' in RIL sub-action: {seg!r}")
    op, arg = seg.split("!", 1)
    op = op.strip().lower()
    arg = arg.strip()
    if op not in ALLOWED_OPS:
        raise ValueError(f"Unknown RIL op: {op!r}")

    if op in _POINTER_TARGET_OPS:
        if arg.startswith("@"):
            tid = _parse_int(arg[1:], 1, 999, "target_id")
            return AgentAction(op=op, target_id=tid, raw=seg)
        x, y = _parse_coord_pair(arg.split(","))
        return AgentAction(op=op, x=x, y=y, raw=seg)

    if op == "move":
        x, y = _parse_coord_pair(arg.split(","))
        return AgentAction(op="move", x=x, y=y, raw=seg)

    if op == "drag":
        parts = arg.split(",")
        if len(parts) != 4:
            raise ValueError(f"drag expects x1,y1,x2,y2, got {arg!r}")
        x1 = _parse_int(parts[0], 0, COORD_MAX, "x1")
        y1 = _parse_int(parts[1], 0, COORD_MAX, "y1")
        x2 = _parse_int(parts[2], 0, COORD_MAX, "x2")
        y2 = _parse_int(parts[3], 0, COORD_MAX, "y2")
        return AgentAction(op="drag", x=x1, y=y1, x2=x2, y2=y2, raw=seg)

    if op == "scroll":
        parts = arg.split(",")
        if len(parts) != 3:
            raise ValueError(f"scroll expects x,y,dy, got {arg!r}")
        x = _parse_int(parts[0], 0, COORD_MAX, "x")
        y = _parse_int(parts[1], 0, COORD_MAX, "y")
        dy = _parse_int(parts[2], -1000, 1000, "dy")
        if dy == 0:
            raise ValueError("scroll dy must be non-zero")
        return AgentAction(op="scroll", x=x, y=y, dy=dy, raw=seg)

    if op == "hscroll":
        parts = arg.split(",")
        if len(parts) != 3:
            raise ValueError(f"hscroll expects x,y,dx, got {arg!r}")
        x = _parse_int(parts[0], 0, COORD_MAX, "x")
        y = _parse_int(parts[1], 0, COORD_MAX, "y")
        dx = _parse_int(parts[2], -1000, 1000, "dx")
        if dx == 0:
            raise ValueError("hscroll dx must be non-zero")
        return AgentAction(op="hscroll", x=x, y=y, dy=dx, raw=seg)

    if op == "type":
        text = _parse_quoted(arg)
        if not text:
            raise ValueError("type text must not be empty")
        return AgentAction(op="type", text=text, raw=seg)

    if op == "key":
        combo = arg.lower().strip()
        parts = [p.strip() for p in combo.split("+")]
        if not parts or any(not _VALID_KEY_PART.fullmatch(p) for p in parts):
            raise ValueError(f"Invalid key combo: {arg!r}")
        if len(set(parts)) != len(parts):
            raise ValueError(f"Duplicate key in combo: {arg!r}")
        return AgentAction(op="key", keys="+".join(parts), raw=seg)

    if op == "open":
        app = _parse_quoted(arg).strip()
        if not app:
            raise ValueError("open app name must not be empty")
        return AgentAction(op="open", text=app, raw=seg)

    if op == "url":
        href = _parse_quoted(arg).strip()
        if not re.fullmatch(r"https?://[^\s\"'<>]{3,2048}", href, re.IGNORECASE):
            raise ValueError(f"Invalid URL in RIL: {href!r}")
        return AgentAction(op="url", text=href, raw=seg)

    if op == "wait":
        ms = _parse_int(arg, MIN_WAIT_MS, MAX_WAIT_MS, "wait ms")
        return AgentAction(op="wait", ms=ms, raw=seg)

    if op == "ask":
        question = _parse_quoted(arg).strip()
        if not question:
            raise ValueError("ask question must not be empty")
        return AgentAction(op="ask", text=question, raw=seg)

    if op == "done":
        # Allow optional summary string done!"..." while preferring bare `done`.
        summary = _parse_quoted(arg).strip() if arg else ""
        return AgentAction(op="done", text=summary, raw=seg)

    raise ValueError(f"Unhandled RIL op: {op!r}")


def format_ril_subaction(action: AgentAction) -> str:
    """Format one AgentAction into its RIL v1 sub-action string."""
    op = action.op
    if op not in ALLOWED_OPS:
        raise ValueError(f"Unknown RIL op: {op!r}")
    if op in _POINTER_TARGET_OPS:
        if action.target_id is not None:
            return f"{op}!@{int(action.target_id)}"
        if action.x is None or action.y is None:
            raise ValueError(f"{op} requires target_id or (x, y)")
        return f"{op}!{int(action.x)},{int(action.y)}"
    if op == "move":
        if action.x is None or action.y is None:
            raise ValueError("move requires (x, y)")
        return f"move!{int(action.x)},{int(action.y)}"
    if op == "drag":
        if None in (action.x, action.y, action.x2, action.y2):
            raise ValueError("drag requires x, y, x2, y2")
        return f"drag!{int(action.x)},{int(action.y)},{int(action.x2)},{int(action.y2)}"
    if op == "scroll":
        if None in (action.x, action.y, action.dy):
            raise ValueError("scroll requires x, y, dy")
        return f"scroll!{int(action.x)},{int(action.y)},{int(action.dy)}"
    if op == "hscroll":
        if None in (action.x, action.y, action.dy):
            raise ValueError("hscroll requires x, y, dx")
        return f"hscroll!{int(action.x)},{int(action.y)},{int(action.dy)}"
    if op == "type":
        return f'type!"{_escape_ril_str(action.text)}"'
    if op == "key":
        return f"key!{action.keys.lower()}"
    if op == "open":
        return f'open!"{_escape_ril_str(action.text)}"'
    if op == "url":
        return f'url!"{_escape_ril_str(action.text)}"'
    if op == "wait":
        if action.ms is None:
            raise ValueError("wait requires ms")
        return f"wait!{int(action.ms)}"
    if op == "ask":
        return f'ask!"{_escape_ril_str(action.text)}"'
    if op == "done":
        return "done"
    raise ValueError(f"Unhandled RIL op: {op!r}")


def format_ril(actions: Sequence[AgentAction]) -> str:
    """Serialize 1..MAX_CHAIN_ACTIONS actions into a canonical «...» RIL v1 string."""
    if not actions:
        raise ValueError("Cannot format empty action list")
    if len(actions) > MAX_CHAIN_ACTIONS:
        raise ValueError(f"RIL chain exceeds max {MAX_CHAIN_ACTIONS} actions")
    return "«" + ">".join(format_ril_subaction(a) for a in actions) + "»"


class StreamingRilParser:
    """Incremental token-by-token parser for FlashCUA RIL v1 («...» or <<...>>).

    Emits each `AgentAction` immediately when its terminating `>` or `»` (or `>>`)
    arrives, while respecting quoted strings and escape sequences so `>`/`»`
    inside `"..."` never split or close an action prematurely.
    """

    def __init__(self, max_actions: int = MAX_CHAIN_ACTIONS) -> None:
        self.max_actions = max_actions
        self._state = "seeking"  # seeking | body | done
        self._ascii_mode = False
        self._pending_lt = False
        self._pending_gt = False
        self._in_quote = False
        self._escape = False
        self._buf: List[str] = []
        self.actions: List[AgentAction] = []

    @property
    def done(self) -> bool:
        return self._state == "done"

    def _emit_segment(self) -> AgentAction:
        if len(self.actions) >= self.max_actions:
            raise ValueError(f"RIL chain exceeds max {self.max_actions} actions")
        seg = "".join(self._buf)
        self._buf.clear()
        action = parse_ril_subaction(seg)
        self.actions.append(action)
        return action

    def feed(self, chunk: str) -> List[AgentAction]:
        """Feed a streamed text delta and return any newly completed actions."""
        emitted: List[AgentAction] = []
        if not chunk or self._state == "done":
            return emitted

        for ch in chunk:
            if self._state == "seeking":
                if ch == "«":
                    self._state = "body"
                    self._ascii_mode = False
                    self._pending_lt = False
                elif ch == "<":
                    if self._pending_lt:
                        self._state = "body"
                        self._ascii_mode = True
                        self._pending_lt = False
                    else:
                        self._pending_lt = True
                else:
                    self._pending_lt = False
                continue

            if self._state == "done":
                break

            # Inside RIL body.
            if self._in_quote:
                self._buf.append(ch)
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_quote = False
                continue

            if self._pending_gt:
                if ch == ">":
                    # `>>` closes an ASCII `<<...>>` RIL block.
                    self._pending_gt = False
                    emitted.append(self._emit_segment())
                    self._state = "done"
                    break
                # Single `>` was a chain separator; emit prior segment and process `ch`.
                self._pending_gt = False
                emitted.append(self._emit_segment())
                # Fall through to handle `ch` as start of next sub-action.

            if ch == '"':
                self._in_quote = True
                self._buf.append(ch)
            elif ch == "»":
                emitted.append(self._emit_segment())
                self._state = "done"
                break
            elif ch == ">":
                if self._ascii_mode:
                    self._pending_gt = True
                else:
                    emitted.append(self._emit_segment())
            else:
                self._buf.append(ch)

        return emitted

    def finish(self) -> List[AgentAction]:
        """Validate completion at end-of-stream and return all parsed actions."""
        if self._state != "done":
            raise ValueError("Incomplete or missing RIL «...» block")
        if not self.actions:
            raise ValueError("Empty RIL block")
        return list(self.actions)


def _unescape_tolerant(raw_text: str) -> str:
    """Decode standard RIL escapes while tolerating unescaped quotes and raw newlines."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    out: List[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        if ch == "\\" and i + 1 < n:
            nxt = normalized[i + 1]
            if nxt == '"':
                out.append('"')
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _recover_type_ril(text: str) -> Optional[List[AgentAction]]:
    """Tolerantly recover `type!"..."` RIL blocks with inner quotes, newlines, or truncated `»`.

    Never weakens parsing for non-`type` operations or empty `type!""` commands.
    """
    m_type = re.search(r'(?:«|<<)\s*(?:(?P<prefix>[^«»">]+?)>\s*)?type!\s*"', text, re.IGNORECASE)
    if m_type is None:
        return None
    is_ascii = text[m_type.start():m_type.start() + 2] == "<<"
    prefix_actions: List[AgentAction] = []
    prefix_raw = (m_type.group("prefix") or "").strip()
    if prefix_raw:
        parts = [p.strip() for p in prefix_raw.split(">") if p.strip()]
        try:
            prefix_actions = [parse_ril_subaction(p) for p in parts]
        except ValueError:
            return None
        if len(prefix_actions) >= MAX_CHAIN_ACTIONS:
            return None

    rest = text[m_type.end():]
    if not rest:
        return None

    # Locate closing delimiter (» or >>) if present; otherwise treat as truncated output.
    close_idx = rest.find(">>") if is_ascii else rest.find("»")
    body = rest[:close_idx] if close_idx != -1 else rest
    body_stripped = body.rstrip()

    # Check whether a valid trailing chain (e.g. `>key!return`) follows a `"` delimiter.
    trailing_actions: List[AgentAction] = []
    type_raw = body_stripped
    if close_idx != -1:
        tail_match = re.search(r'">\s*([a-z]+![^«»]*|done)\s*$', body_stripped, re.IGNORECASE)
        if tail_match is not None:
            candidate_tail = tail_match.group(1).strip()
            parts = [p.strip() for p in candidate_tail.split(">") if p.strip()]
            budget_left = MAX_CHAIN_ACTIONS - len(prefix_actions) - 1
            if 1 <= len(parts) <= budget_left:
                try:
                    parsed_tail = [parse_ril_subaction(p) for p in parts]
                except ValueError:
                    parsed_tail = []
                if parsed_tail:
                    trailing_actions = parsed_tail
                    type_raw = body_stripped[:tail_match.start()]
        if not trailing_actions:
            if type_raw.endswith('"'):
                # Avoid recovering explicitly empty `type!""`.
                if type_raw == '"':
                    return None
                type_raw = type_raw[:-1]
            elif not type_raw:
                return None
    else:
        # Truncated block missing closing `»` / `>>`.
        if type_raw.endswith('"'):
            if type_raw == '"':
                return None
            type_raw = type_raw[:-1]

    recovered_text = _unescape_tolerant(type_raw)
    if not recovered_text or not recovered_text.strip():
        return None
    type_action = AgentAction(op="type", text=recovered_text, raw=f'type!"{type_raw}"')
    actions = [*prefix_actions, type_action, *trailing_actions]
    if len(actions) > MAX_CHAIN_ACTIONS:
        return None
    return actions


def parse_ril(text: str) -> List[AgentAction]:
    """Parse one complete RIL v1 block («...» or <<...>>) from model output."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model output")
    parser = StreamingRilParser()
    try:
        parser.feed(text)
        return parser.finish()
    except ValueError:
        recovered = _recover_type_ril(text)
        if recovered is not None:
            return recovered
        raise


# ---------------------------------------------------------------------------
# Compact Observation Formatting
# ---------------------------------------------------------------------------

def _clean_one_line(text: str, limit: int) -> str:
    cleaned = " ".join(text.replace('"', "'").split())
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned


_DISPLAY_NODE_STATES = frozenset({
    "focused",
    "selected",
    "checked",
    "unchecked",
    "expanded",
    "collapsed",
    "password",
})


def format_observation_text(obs: AgentObservation, include_ui: bool = True) -> str:
    """Format an AgentObservation into the locked compact text prompt block."""
    cx, cy = obs.cursor_norm
    delta_str = f"{round(obs.delta_pct):d}"
    lines = [
        f"Goal: {_clean_one_line(obs.goal, 1600)}",
        (
            f"App: {_clean_one_line(obs.app_exe or 'unknown', 48)} | "
            f"{_clean_one_line(obs.window_title or 'Untitled', 90)} | "
            f"Cursor: {int(cx)},{int(cy)} | Delta: {delta_str}% | "
            f"Step: {int(obs.step)}/{int(obs.max_steps)}"
        ),
    ]
    if obs.window_state:
        lines.append(f"State: {_clean_one_line(obs.window_state, 32)}")
    if obs.focused_control:
        lines.append(f"Focused: {_clean_one_line(obs.focused_control, 96)}")
    if obs.clipboard_preview:
        lines.append(f'Clip: "{_clean_one_line(obs.clipboard_preview, 140)}"')
    if obs.open_windows:
        wins = ", ".join(_clean_one_line(w, 48) for w in obs.open_windows[:6] if w)
        if wins:
            lines.append(f"Windows: {wins}")
    if obs.since_input_ms is not None:
        lines.append(f"Since last input: {obs.since_input_ms} ms")
    if obs.resume_context:
        lines.append(obs.resume_context)
    if obs.memory_hints:
        hints = [_clean_one_line(h, 120) for h in obs.memory_hints if h]
        if hints:
            lines.append("Mem:")
            for h in hints:
                lines.append(f"- {h}")
    if obs.last_delta:
        lines.append(f"Last: {_clean_one_line(obs.last_delta, 140)}")
    if obs.recovery_hint:
        lines.append(f"Recovery: {_clean_one_line(obs.recovery_hint, 180)}")
    if include_ui and obs.nodes:
        lines.append("UI:")
        for node in obs.nodes:
            nx, ny = node.center
            name = _clean_one_line(node.name, 64)
            role = _clean_one_line(node.role, 20)
            tags = [s for s in node.states if s in _DISPLAY_NODE_STATES]
            if node.value and "password" not in node.states:
                val = _clean_one_line(node.value, 32)
                if val:
                    tags.append(f'val="{val}"')
            suffix = f" ({', '.join(tags)})" if tags else ""
            lines.append(f'@{node.id} {role} "{name}" [{nx},{ny}]{suffix}')
    if obs.history:
        lines.append("Hist:")
        for item in obs.history:
            label = f" ({_clean_one_line(item.target_label, 48)})" if item.target_label else ""
            note = f" ({_clean_one_line(item.delta_note, 64)})" if item.delta_note else ""
            lines.append(f"{item.step}: {item.ril}{label} -> {item.status}{note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Safety / Risk Classification
# ---------------------------------------------------------------------------

def is_risky_action(action: AgentAction, obs: Optional[AgentObservation] = None) -> Optional[str]:
    """Return a human-readable block reason if `action` is risky, else None."""
    op = action.op
    if op == "key":
        normalized = "+".join(sorted(action.keys.lower().split("+")))
        # Check exact reserved/dangerous chords both as-is and sorted.
        if action.keys.lower() in _RISKY_CHORDS:
            return f"Blocked reserved or dangerous key chord: {action.keys}"
        if normalized in {"alt+f4", "ctrl+e", "control+e", "alt+ctrl+del", "alt+ctrl+delete", "alt+ctrl+f10", "r+win", "r+windows", "del+shift", "delete+shift"}:
            return f"Blocked reserved or dangerous key chord: {action.keys}"
        # Return/Enter while a risky button or password field is focused.
        if obs is not None and action.keys.lower() in ("return", "enter"):
            for node in obs.nodes:
                if "focused" in node.states:
                    if "password" in node.states:
                        return "Blocked Enter inside a password field"
                    if node.name and RISKY_KEYWORDS.search(node.name):
                        return f"Blocked Enter on risky control: {node.name!r}"
        return None

    if op == "open":
        if _RISKY_APPS.search(action.text):
            return f"Blocked launching shell or system admin app: {action.text!r}"
        return None

    if op == "url":
        if not action.text.lower().startswith("https://"):
            return f"Blocked non-HTTPS URL: {action.text!r}"
        return None

    if op == "type":
        if obs is not None:
            for node in obs.nodes:
                if "focused" in node.states and "password" in node.states:
                    return "Blocked typing into a password field"
        return None

    if op in _POINTER_TARGET_OPS and obs is not None:
        if action.target_id is not None:
            for node in obs.nodes:
                if node.id == action.target_id:
                    if "password" in node.states:
                        return "Blocked interacting with a password field"
                    if node.name and RISKY_KEYWORDS.search(node.name):
                        return f"Blocked risky control @{node.id}: {node.name!r}"
                    break
        elif action.x is not None and action.y is not None:
            # Check smallest enclosing UI node at normalized (x, y).
            hits = [n for n in obs.nodes if n.contains_norm(action.x, action.y)]
            hits.sort(key=lambda n: (n.box[2] - n.box[0]) * (n.box[3] - n.box[1]))
            for node in hits:
                if "password" in node.states:
                    return "Blocked clicking a password field"
                if node.name and RISKY_KEYWORDS.search(node.name):
                    return f"Blocked clicking risky control: {node.name!r}"
                break

    return None
