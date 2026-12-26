"""OS-free higher-model escalation and stuck-fallback router for AakashDive.

Strictly gated by ``cloud_enabled and has_api_key``: when cloud escalation is
disabled or no API key is configured, every function returns a non-escalating
decision so the primary local backend handles the turn unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Optional, Sequence

__all__ = [
    "EscalationDecision",
    "classify_escalation",
    "build_stuck_fallback_decision",
]

DEFAULT_ESCALATION_MODEL = "mistral-5-flash"

_SELF_INTRO_RE = re.compile(
    r"\b(?:"
    r"introduce\s+yourself|"
    r"intro\s+yourself|"
    r"give\s+(?:a\s+)?(?:quick\s+|short\s+|brief\s+)?(?:self[- ]?)?intro(?:duction)?|"
    r"who\s+are\s+you|"
    r"what\s+are\s+you|"
    r"what\s+can\s+you\s+do|"
    r"tell\s+(?:us|me|everyone|the\s+audience)\s+about\s+yourself|"
    r"present\s+yourself|"
    r"say\s+(?:hi|hello)\s+to\s+(?:the\s+(?:demo|audience|room|team|crowd)|everyone|everybody)"
    r")\b",
    re.IGNORECASE,
)

_PAINT_APP_PHRASE_RE = re.compile(
    r"\b(?:(?:in|into|on)\s+)?(?:the\s+)?(?:ms\s+|microsoft\s+|windows\s+)paint(?:\s+(?:app|window|3d|icon|program))?\b|"
    r"\b(?:open|launch|start|switch\s+to|go\s+to|focus|bring\s+up|show|close|quit|exit|kill|"
    r"minimi[sz]e|maximi[sz]e|restore|snap|pin|unpin|click(?:\s+on)?|select|find)\s+"
    r"(?:the\s+)?(?:ms\s+|microsoft\s+|windows\s+)?paint(?:\s+(?:app|window|3d|icon|program))?\b|"
    r"\b(?:in|into|on)\s+(?:the\s+)?paint(?:\s+(?:app|window|3d))?\b|"
    r"\bpaint\s+(?:app|window|3d|icon|program|exe|toolbar|ribbon|tab)\b",
    re.IGNORECASE,
)

_PAINT_ART_RE = re.compile(
    r"\b(?:paint(?:\s+(?:a|an|the|me|us|some|something|my|this|that|[a-z]{3,}))?|"
    r"sketch|illustrate|doodle)\b|"
    r"(?<!with)(?<!un)\bdraw\b(?!\s+(?:attention|back|up\s+a\s+plan|a\s+conclusion|conclusions))|"
    r"\b(?:make|create)\s+(?:a|an|some)\s+(?:[a-z-]+\s+){0,2}(?:drawing|painting|sketch|doodle|illustration|artwork|picture)\b",
    re.IGNORECASE,
)

_COMPLEX_CLAUSE_RE = re.compile(
    r"\b(?:then|and\s+then|after\s+that|afterwards|next)\b|[;]",
    re.IGNORECASE,
)

_OPEN_ENDED_RE = re.compile(
    r"\b(?:"
    r"research|summari[sz]e|compare|analy[sz]e|organize|organise|"
    r"plan\s+(?:a|an|the|my)|"
    r"create\s+(?:a|an|the|my|some)(?:\s+[a-z][a-z-]*){0,3}\s+(?:report|presentation|document|plan|schedule|table|summary|outline|deck|guide)|"
    r"write\s+(?:a|an|the|my|some)(?:\s+[a-z][a-z-]*){0,3}\s+(?:email|essay|story|letter|report|summary|blog|post|message|reply|note|paragraph|poem|article|bio|speech)|"
    r"draft\s+(?:a|an|the|my|some)(?:\s+[a-z][a-z-]*){0,3}\s+(?:email|message|reply|letter|report|note|post|document|summary)|"
    r"compose\s+(?:a|an|the|my|some)(?:\s+[a-z][a-z-]*){0,3}\s+\w+"
    r")\b",
    re.IGNORECASE,
)

_VERB_TOKEN_RE = re.compile(
    r"\b(?:open|launch|go|visit|navigate|click|double|right|type|write|enter|paste|copy|"
    r"search|find|scroll|select|drag|draw|paint|sketch|create|add|edit|rename|delete|"
    r"save|play|pause|close|switch|focus|press|fill|draft|compose|reply|send|summarize|"
    r"compare|organize|read|list|calculate|download|upload|share|print|move|check)\b",
    re.IGNORECASE,
)

_SELF_INTRO_GOAL_TEMPLATE = (
    "User request: {goal}\n"
    "Identity: You are AakashDive, a real-time Windows desktop computer-use agent "
    "that sees the screen, understands voice and text commands, and operates desktop "
    "apps safely using local and cloud vision/language models.\n"
    "Instructions: Act directly inside the desktop loop to introduce yourself clearly "
    "and concisely (2-4 friendly sentences mentioning what you can do: navigating apps, "
    "typing/drafting text, drawing in Paint, and always yielding immediately when the "
    "user takes over or says stop). If Notepad or another text editor is already focused, "
    "type your introduction there; otherwise run «open!\"Notepad\"» and type it there. "
    "Never send messages or submit forms. When the introduction is visible, emit «done»."
)

_PAINT_ART_GOAL_TEMPLATE = (
    "User request: {goal}\n"
    "Instructions for MS Paint: If MS Paint is not currently open and focused, start with "
    "«open!\"Paint\"». Once Paint is focused, select an appropriate brush/shape tool and "
    "color if helpful, then draw a recognizable picture on the white canvas area using "
    "multiple «drag!x1,y1,x2,y2» strokes (avoid toolbars/ribbons and keep strokes inside "
    "the canvas bounds). Build up clean outlines first, then add key details. Emit «done» "
    "only after the drawing is clearly recognizable."
)

_STUCK_FALLBACK_TEMPLATE = (
    "User request: {goal}\n"
    "Previous local model attempts got stuck or failed.\n"
    "Recent attempts:\n"
    "{steps}\n"
    "Instructions: Inspect the current screenshot carefully, avoid repeating the failed "
    "actions above, try a different strategy (keyboard shortcut, direct app open, scrolling, "
    "or a more accurate target), and emit «done» when the goal is visibly satisfied or "
    "«ask!\"...\"» if user input is genuinely required."
)


@dataclass(frozen=True)
class EscalationDecision:
    """Routing decision emitted by the escalation classifier."""

    should_escalate: bool
    category: str = "none"
    strategy: str = "primary"
    reason: str = ""
    target_model: str = ""
    reasoning_effort: str = "low"
    max_steps: int = 15
    goal_prompt_override: Optional[str] = None
    speak_summary: bool = False


def _resolve_model() -> str:
    return (
        os.getenv("MISTRAL_ESCALATE_MODEL", "").strip()
        or os.getenv("MISTRAL_CUA_MODEL", "").strip()
        or DEFAULT_ESCALATION_MODEL
    )


def _is_cloud_mode(mode: str) -> bool:
    low = (mode or "").strip().casefold()
    return "mistral" in low or "cloud" in low


def _is_paint_art(text: str) -> bool:
    stripped = _PAINT_APP_PHRASE_RE.sub(" ", text)
    stripped = " ".join(stripped.split())
    if not stripped:
        return False
    return bool(_PAINT_ART_RE.search(stripped))


def _is_complex_cua(text: str) -> bool:
    if _OPEN_ENDED_RE.search(text):
        return True
    verbs = {m.group(0).casefold() for m in _VERB_TOKEN_RE.finditer(text)}
    if _COMPLEX_CLAUSE_RE.search(text) and len(verbs) >= 2:
        return True
    # Long multi-verb requests (>=3 distinct verbs and >=12 words) benefit from cloud planning.
    if len(verbs) >= 3 and len(text.split()) >= 12:
        return True
    return False


def classify_escalation(
    text: str,
    *,
    mode: str,
    cloud_enabled: bool,
    has_api_key: bool,
    app_exe: str = "",
    window_title: str = "",
) -> EscalationDecision:
    """Classify whether ``text`` should escalate to the higher-capability cloud model.

    Always returns ``should_escalate=False`` when ``cloud_enabled`` or ``has_api_key``
    is false, ensuring zero unexpected cloud calls when disabled or offline.
    """
    clean = " ".join((text or "").strip().split())
    if not clean:
        return EscalationDecision(False, "none", "primary", "Empty command")
    if not (cloud_enabled and has_api_key):
        return EscalationDecision(
            should_escalate=False,
            category="none",
            strategy="primary",
            reason="Cloud escalation disabled or API key missing",
        )

    model = _resolve_model()

    # 1) Self-introduction (always enriches prompt even when already in cloud mode).
    if _SELF_INTRO_RE.search(clean):
        return EscalationDecision(
            should_escalate=True,
            category="self_intro",
            strategy="cloud_cua",
            reason="Self-introduction requires identity-grounded generation",
            target_model=model,
            reasoning_effort="low",
            max_steps=15,
            goal_prompt_override=_SELF_INTRO_GOAL_TEMPLATE.format(goal=clean),
            speak_summary=True,
        )

    # 2) Painting / drawing / sketching (high reasoning + generous step budget).
    if _is_paint_art(clean):
        return EscalationDecision(
            should_escalate=True,
            category="paint_art",
            strategy="cloud_cua",
            reason="Creative canvas drawing benefits from high-reasoning cloud planning",
            target_model=model,
            reasoning_effort="high",
            max_steps=20,
            goal_prompt_override=_PAINT_ART_GOAL_TEMPLATE.format(goal=clean),
            speak_summary=False,
        )

    # 3) Multi-clause or open-ended complex CUA tasks.
    if _is_complex_cua(clean):
        return EscalationDecision(
            should_escalate=True,
            category="complex_cua",
            strategy="cloud_cua",
            reason="Complex multi-step or open-ended request",
            target_model=model,
            reasoning_effort="low",
            max_steps=20,
            goal_prompt_override=None,
            speak_summary=False,
        )

    return EscalationDecision(
        should_escalate=False,
        category="none",
        strategy="primary",
        reason="Simple command stays on primary backend",
    )


def _format_step_summary(item: object) -> str:
    if isinstance(item, str):
        return item.strip()
    step = getattr(item, "step", None)
    ril = getattr(item, "ril", "")
    status = getattr(item, "status", "")
    detail = getattr(item, "detail", "") or getattr(item, "delta_note", "")
    parts = []
    if step is not None:
        parts.append(f"Step {step}:")
    if ril:
        parts.append(str(ril))
    if status:
        parts.append(f"-> {status}")
    if detail:
        parts.append(f"({str(detail)[:120]})")
    return " ".join(parts).strip() or repr(item)


def build_stuck_fallback_decision(
    goal: str,
    *,
    mode: str,
    cloud_enabled: bool,
    has_api_key: bool,
    step_summaries: Sequence[object] = (),
) -> EscalationDecision:
    """Build a one-shot reactive escalation decision after a local run gets stuck or errors.

    Callers must NOT invoke this for user-cancelled (``status == "stopped"``) runs.
    """
    clean = " ".join((goal or "").strip().split())
    if not clean:
        return EscalationDecision(False, "none", "primary", "Empty goal")
    if not (cloud_enabled and has_api_key):
        return EscalationDecision(
            should_escalate=False,
            category="none",
            strategy="primary",
            reason="Cloud escalation disabled or API key missing",
        )
    if _is_cloud_mode(mode):
        return EscalationDecision(
            should_escalate=False,
            category="none",
            strategy="primary",
            reason="Already running on cloud backend",
        )

    model = _resolve_model()
    recent = [_format_step_summary(s) for s in tuple(step_summaries)[-3:] if s]
    steps_block = "\n".join(f"- {line}" for line in recent) if recent else "- (no prior steps recorded)"
    return EscalationDecision(
        should_escalate=True,
        category="stuck_fallback",
        strategy="cloud_cua",
        reason=f"One-shot cloud fallback after local mode ({mode}) got stuck/errored",
        target_model=model,
        reasoning_effort="high",
        max_steps=15,
        goal_prompt_override=_STUCK_FALLBACK_TEMPLATE.format(goal=clean, steps=steps_block),
        speak_summary=False,
    )
