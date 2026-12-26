"""Async background CPU writer & deterministic self-updating consolidator.

Single daemon thread owns SQLite writes so the voice/CUA hot path incurs zero
blocking latency and zero GPU VRAM pressure.

Triggers:
1. Explicit user commands ("Remember ...", "Forget ...") -> explicit_user (4)
2. User corrections & barge-ins ("actually ...", "replace: ...") -> correction (3)
3. Verified form fills (live_forms.apply / session_store) -> verified_form (2) + co_used links
4. Closed-loop CUA outcomes -> AWM workflow_recipe & ICSL app_quirk (verified_cua, 1)
   plus use/success/reject reinforcement.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import queue
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from app import draft, live_forms
from app.memory_store import AUTHORITY, MemoryStore, UpsertResult, _norm_slot

_STOP_SENTINEL = object()
_RECOVERY_WINDOW_S = 120.0

_REMEMBER_RE = re.compile(r"^(?:please[, ]+)?remember(?: that)?[,: ]+(.+?)[.!?]*$", re.I)
_FORGET_ALL_RE = re.compile(r"^(?:please[, ]+)?forget (?:all(?: my)?(?: memory)?|everything)[.!?]*$", re.I)
_FORGET_RE = re.compile(r"^(?:please[, ]+)?forget(?: about)?(?: my| the)?[, ]+(.+?)[.!?]*$", re.I)
_APP_QUIRK_RE = re.compile(r"^(?:for|in|on)\s+([a-z0-9_.-]+\.(?:exe|com|org|net|io|ai))\s*[:,-]\s*(.+)$", re.I)
_KV_RE = re.compile(r"^(?:my |the )?([a-z][a-z0-9 _.-]{1,40}?)\s+(?:is|=|are)\s+(.+)$", re.I)

_PREF_ALIASES: dict[str, tuple[str, str]] = {
    "default browser": ("pref.browser", "browser web default"),
    "browser": ("pref.browser", "browser web default"),
    "favorite browser": ("pref.browser", "browser web default"),
    "preferred browser": ("pref.browser", "browser web default"),
    "editor": ("pref.editor", "editor text notes"),
    "default editor": ("pref.editor", "editor text notes"),
    "theme": ("pref.theme", "theme dark light"),
    "search engine": ("pref.search_engine", "search engine web"),
    "messenger": ("pref.messenger", "chat message app"),
}

_SECTION_WORDS = ("shipping", "billing", "profile", "home", "work", "personal", "contact")

# Parameterize literal values in RIL actions (AWM-style workflow induction).
_RIL_LITERAL_RE = re.compile(
    r'\b(type|open|url)!\s*"((?:[^"\\]|\\.)*)"',
    re.I,
)
_RIL_SINGLE_LITERAL_RE = re.compile(
    r"\b(type|open|url)!\s*'([^']*)'",
    re.I,
)
_RIL_PLACEHOLDER = {
    "type": "{query}",
    "open": "{target}",
    "url": "{url}",
}


@dataclass(frozen=True)
class ExplicitCommand:
    action: str  # 'upsert' | 'forget' | 'forget_all'
    kind: str = ""
    scope: str = "global"
    slot_key: str = ""
    value: str = ""
    summary: str = ""
    tags: str = ""
    sensitivity: str = "public"
    confirm_policy: str = "auto_hint"
    query: str = ""


def _slug(text: str, max_words: int = 5) -> str:
    words = re.findall(r"[a-z0-9]+", (text or "").casefold())
    return "_".join(words[:max_words])[:48]


def _normalize_exe(app_exe: str) -> str:
    exe = (app_exe or "").strip().casefold()
    if "\\" in exe or "/" in exe:
        exe = exe.replace("\\", "/").rsplit("/", 1)[-1]
    return exe


def _split_section_field(raw_key: str) -> tuple[str, str]:
    """Split 'shipping city' -> ('shipping', 'city'), 'email' -> ('profile', 'email')."""
    cleaned = " ".join((raw_key or "").casefold().split())
    for sec in _SECTION_WORDS:
        if cleaned.startswith(sec + " "):
            rest = cleaned[len(sec) + 1 :].strip()
            return sec, live_forms.label(rest)
    return "profile", live_forms.label(cleaned)


def _validate_field_value(section: str, field_key: str, value: str) -> str:
    """Validate city/postal values via app.draft.value_for() when applicable."""
    val = (value or "").strip()
    if field_key == "city" and section in ("shipping", "billing"):
        return draft.value_for(f"{section} city", val)
    if field_key == "postal code" and section in ("shipping", "billing"):
        return draft.value_for(f"{section} postal code", val)
    return val


def parse_explicit_command(text: str) -> ExplicitCommand | None:
    """Deterministically parse 'Remember ...' / 'Forget ...' / 'My <field> is ...' commands."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return None
    if _FORGET_ALL_RE.fullmatch(clean):
        return ExplicitCommand(action="forget_all")
    if m := _FORGET_RE.fullmatch(clean):
        target = m.group(1).strip()
        if not target:
            return None
        return ExplicitCommand(action="forget", query=target)

    body = None
    if m := _REMEMBER_RE.fullmatch(clean):
        body = m.group(1).strip()
    else:
        # Only accept bare "my <section> <field> is <value>" statements without remember.
        if re.fullmatch(r"my (?:shipping|billing|profile) [\w ]+ is .+", clean, re.I):
            body = clean.rstrip(".!?")
    if not body:
        return None

    # App quirk form: "Remember for chrome.exe: focus address bar with ctrl+l"
    if qm := _APP_QUIRK_RE.fullmatch(body):
        host_or_exe = qm.group(1).casefold()
        hint = qm.group(2).strip()
        scope = f"app:{host_or_exe}" if host_or_exe.endswith(".exe") else f"site:{host_or_exe}"
        slot = f"quirk.{host_or_exe.split('.')[0]}.{_slug(hint, 4) or 'hint'}"
        return ExplicitCommand(
            action="upsert",
            kind="app_quirk",
            scope=scope,
            slot_key=slot,
            value=hint[:512],
            summary=hint[:160],
            tags=f"{host_or_exe} quirk {hint.casefold()[:120]}",
            sensitivity="public",
            confirm_policy="auto_hint",
        )

    kv = _KV_RE.fullmatch(body)
    if not kv:
        return None
    raw_key, raw_val = kv.group(1).strip(), kv.group(2).strip()
    low_key = raw_key.casefold()

    # Known preference alias?
    if low_key in _PREF_ALIASES:
        slot_key, tags = _PREF_ALIASES[low_key]
        return ExplicitCommand(
            action="upsert",
            kind="preference",
            scope="global",
            slot_key=slot_key,
            value=raw_val,
            summary=f"{slot_key}={raw_val}"[:160],
            tags=f"{tags} {low_key} {raw_val.casefold()}",
            sensitivity="public",
            confirm_policy="auto_hint",
        )

    # Canonical form/profile field?
    section, canon = _split_section_field(low_key)
    if canon in live_forms.FIELDS:
        try:
            validated = _validate_field_value(section, canon, raw_val)
        except ValueError:
            validated = raw_val
        slot_key = f"{section}.{canon.replace(' ', '_')}"
        return ExplicitCommand(
            action="upsert",
            kind="profile_field",
            scope=f"section:{section}",
            slot_key=slot_key,
            value=validated,
            summary=f"{slot_key} (saved)"[:160],
            tags=f"{section} {canon} {raw_key.casefold()}",
            sensitivity="personal",
            confirm_policy="confirm_before_fill",
        )

    # Generic preference.
    slot_key = f"pref.{_norm_slot(low_key)}"
    return ExplicitCommand(
        action="upsert",
        kind="preference",
        scope="global",
        slot_key=slot_key,
        value=raw_val,
        summary=f"{slot_key}={raw_val}"[:160],
        tags=f"pref {low_key} {raw_val.casefold()}",
        sensitivity="public",
        confirm_policy="auto_hint",
    )


def extract_ril_literals(action: str) -> list[tuple[str, str]]:
    """Return list of (placeholder, literal_text) from type!/open!/url! actions."""
    found: list[tuple[str, str]] = []
    for regex in (_RIL_LITERAL_RE, _RIL_SINGLE_LITERAL_RE):
        for m in regex.finditer(action or ""):
            lit = m.group(2).strip()
            if lit and not (lit.startswith("{") and lit.endswith("}")):
                found.append((_RIL_PLACEHOLDER[m.group(1).lower()], lit))
    return found


def parameterize_ril_action(action: str) -> str:
    """Replace literal arguments in type!/open!/url! with AWM placeholders."""
    text = (action or "").strip()
    if not text:
        return ""
    text = _RIL_LITERAL_RE.sub(lambda m: f'{m.group(1)}!"{_RIL_PLACEHOLDER[m.group(1).lower()]}"', text)
    text = _RIL_SINGLE_LITERAL_RE.sub(lambda m: f"{m.group(1)}!'{_RIL_PLACEHOLDER[m.group(1).lower()]}'", text)
    return text


_VERIFIED_STATUSES = frozenset({"changed", "ok", "done", "verified"})

_NOISY_RECIPE_GOAL_RE = re.compile(
    r"(?:"
    r"\b(?:no[, ]+i meant|nuno[, ]+i meant|i meant|nuno|wait[, ]+no|never ?mind|"
    r"scratch that|undo that|cancel that|wrong one|not that|"
    r"don['’]?t save|do not save|close without saving|under a close)\b"
    r"|^(?:uh+|um+|er+|ah+|nope|sorry|wait|oops|actually|under\s+(?:a|the))\b"
    r"|\b(?:and|or|but)\s+(?:go|do|then|uh+|um+)?\s*$"
    r"|\b(?:and|or|to|the|a|an|with|for|of|in|on)\s*$"
    r")",
    re.I,
)
_STRUCTURED_ACTION_RE = re.compile(
    r'(?:@\d+|^(?:type|key|hotkey|press|open|url)!|(?:click|double|right)!\s*["\'])',
    re.I,
)
_RECIPE_CANDIDATE_CAP = 128


def _is_coherent_recipe_goal(goal: str, goal_slug: str) -> bool:
    clean = " ".join((goal or "").strip().split())
    if not clean or len(clean) < 8 or not goal_slug or goal_slug == "workflow":
        return False
    words = re.findall(r"[a-z0-9']+", clean.casefold())
    if len(words) < 2:
        return False
    alpha_words = [w for w in words if len(re.sub(r"[^a-z]", "", w)) >= 2]
    if len(alpha_words) < 2:
        return False
    if _NOISY_RECIPE_GOAL_RE.search(clean):
        return False
    return True


def _has_structured_action(actions: Sequence[str]) -> bool:
    return any(_STRUCTURED_ACTION_RE.search((act or "").strip()) for act in actions)


def _format_agent_action(action_obj: Any) -> str:
    """Format a cua_protocol.AgentAction cleanly without falling back to dataclass repr."""
    if isinstance(action_obj, str):
        return action_obj.strip()
    if hasattr(action_obj, "op"):
        try:
            from cua_protocol import format_ril_subaction
            return format_ril_subaction(action_obj)
        except Exception:
            raw = str(getattr(action_obj, "raw", "") or "").strip()
            return raw
    return str(action_obj or "").strip()


def _extract_step_info(step: Any) -> tuple[str, bool]:
    """Normalize StepSummary / StepReceipt / dict / str / tuple into (action_text, verified_bool)."""
    if isinstance(step, str):
        return step.strip().strip("«»"), True
    if isinstance(step, dict):
        action = _format_agent_action(step.get("ril") or step.get("action") or step.get("command") or "")
        if "verified" in step:
            verified = bool(step["verified"])
        elif "changed" in step:
            verified = bool(step["changed"])
        else:
            st = step.get("status")
            verified = st is None or str(st).casefold() in _VERIFIED_STATUSES
        return action.strip("«»"), verified
    if isinstance(step, tuple) and len(step) == 2:
        return _format_agent_action(step[0]).strip("«»"), bool(step[1])
    # cua_protocol.StepSummary(.step, .ril, .status, .detail)
    if hasattr(step, "ril"):
        action = str(getattr(step, "ril", "") or "").strip().strip("«»")
        st = str(getattr(step, "status", "") or "").casefold()
        return action, st in _VERIFIED_STATUSES
    # cua_protocol.StepReceipt(.action: AgentAction, .status, ...)
    act_obj = getattr(step, "action", None)
    if act_obj is None:
        act_obj = getattr(step, "command", "")
    action = _format_agent_action(act_obj).strip("«»")
    if hasattr(step, "changed"):
        return action, bool(getattr(step, "changed"))
    if hasattr(step, "verified"):
        return action, bool(getattr(step, "verified"))
    if hasattr(step, "status"):
        st = str(getattr(step, "status", "") or "").casefold()
        return action, st in _VERIFIED_STATUSES
    return action, True


class MemoryConsolidator:
    """Single-writer background CPU queue for self-updating memory consolidation."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        clock=time.time,
        start_worker: bool = True,
    ):
        self.store = store
        self._clock = clock
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=256)
        self._pending_stuck: deque[tuple[float, str, str, str]] = deque(maxlen=16)
        self._recipe_seen_runs: dict[tuple[str, str], set[str]] = {}
        self._results: deque[UpsertResult] = deque(maxlen=64)
        self._closed = False
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(target=self._run, name="memory-consolidator", daemon=True)
            self._worker.start()

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            if task is _STOP_SENTINEL:
                self._queue.task_done()
                return
            try:
                task()
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def _enqueue(self, fn: Callable[[], None]) -> bool:
        if self._closed:
            return False
        if self._worker is None:
            fn()
            return True
        try:
            self._queue.put_nowait(fn)
            return True
        except queue.Full:
            return False

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until all queued writes have finished (useful for tests/shutdown)."""
        if self._closed or self._worker is None or not self._worker.is_alive():
            return True
        done = threading.Event()
        self._queue.put(done.set)
        return done.wait(timeout=timeout)

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._worker is not None and self._worker.is_alive():
            self._queue.put(_STOP_SENTINEL)
            self._worker.join(timeout=timeout)

    def last_results(self) -> list[UpsertResult]:
        return list(self._results)

    # ---- Trigger 1: Explicit user commands ----
    def handle_explicit_command(self, text: str, *, turn_id: str = "") -> ExplicitCommand | None:
        """Parse and enqueue an explicit remember/forget command. Returns parsed command if matched."""
        cmd = parse_explicit_command(text)
        if cmd is None:
            return None

        def work() -> None:
            if cmd.action == "forget_all":
                self._pending_stuck.clear()
                self._recipe_seen_runs.clear()
                self.store.forget_all(hard_delete=True, turn_id=turn_id)
            elif cmd.action == "forget":
                # Forget canonical slot or tag match.
                section, canon = _split_section_field(cmd.query)
                if canon in live_forms.FIELDS:
                    slot = f"{section}.{canon.replace(' ', '_')}"
                    count = self.store.forget(slot, turn_id=turn_id)
                    if count == 0:
                        self.store.forget(canon.replace(" ", "_"), turn_id=turn_id)
                else:
                    pref_entry = _PREF_ALIASES.get(cmd.query.casefold())
                    needle = pref_entry[0] if pref_entry else cmd.query
                    self.store.forget(needle, turn_id=turn_id)
            elif cmd.action == "upsert":
                res = self.store.upsert(
                    kind=cmd.kind,
                    scope=cmd.scope,
                    slot_key=cmd.slot_key,
                    value=cmd.value,
                    summary=cmd.summary,
                    tags=cmd.tags,
                    sensitivity=cmd.sensitivity,
                    confirm_policy=cmd.confirm_policy,
                    source="explicit_user",
                    confidence=0.95,
                    turn_id=turn_id,
                )
                self._results.append(res)

        self._enqueue(work)
        return cmd

    # ---- Trigger 2: User corrections & barge-in ----
    def record_correction(
        self,
        *,
        old_value: str = "",
        new_value: str,
        slot_key: str = "",
        scope: str = "global",
        label: str = "",
        kind: str = "correction",
        rejected_item_ids: Sequence[str] = (),
        turn_id: str = "",
    ) -> bool:
        """Record a user correction / barge-in overwrite with source='correction' (auth=3)."""
        clean_new = (new_value or "").strip()
        if not clean_new:
            return False

        def work() -> None:
            if rejected_item_ids:
                self.store.record_feedback(rejected_item_ids, outcome="reject", turn_id=turn_id)

            eff_slot = _norm_slot(slot_key)
            eff_scope = scope
            eff_kind = kind

            # If no slot_key supplied, try finding an active item whose value matches old_value.
            if not eff_slot and old_value:
                old_norm = " ".join(old_value.casefold().split())
                for it in self.store.list_active(limit=200):
                    if " ".join(it.value.casefold().split()) == old_norm:
                        eff_slot = it.slot_key
                        eff_scope = it.scope
                        eff_kind = it.kind
                        break

            if not eff_slot:
                section, canon = _split_section_field(label)
                if canon in live_forms.FIELDS:
                    eff_slot = f"{section}.{canon.replace(' ', '_')}"
                    eff_scope = f"section:{section}"
                    eff_kind = "profile_field"
                else:
                    eff_slot = f"correction.{_slug(label or old_value or clean_new, 4)}"

            summary = f"{eff_slot} (saved)"[:160] if eff_kind == "profile_field" else f"{eff_slot}={clean_new}"[:160]
            if eff_kind == "profile_field":
                tags = f"{eff_slot.replace('.', ' ').replace('_', ' ')} {label.casefold()} correction".strip()
            else:
                tags = f"{eff_slot.replace('.', ' ').replace('_', ' ')} {label.casefold()} {old_value.casefold()} correction".strip()
            res = self.store.upsert(
                kind=eff_kind,
                scope=eff_scope,
                slot_key=eff_slot,
                value=clean_new,
                summary=summary,
                tags=tags,
                sensitivity="personal" if eff_kind == "profile_field" else "public",
                confirm_policy="confirm_before_fill" if eff_kind == "profile_field" else "auto_hint",
                source="correction",
                confidence=0.85,
                turn_id=turn_id,
            )
            self._results.append(res)

        return self._enqueue(work)

    # ---- Trigger 3: Verified form fills + co_used links ----
    def record_form_fill(
        self,
        section: str,
        fields: Mapping[str, str],
        *,
        app_exe: str = "",
        turn_id: str = "",
    ) -> bool:
        """Persist verified form field writes and link co-used fields in the same form."""
        clean_fields = {
            live_forms.label(k): str(v).strip()
            for k, v in fields.items()
            if str(v).strip()
        }
        if not clean_fields:
            return False
        norm_section = _slug(section, 3) or "profile"
        norm_exe = _normalize_exe(app_exe)

        def work() -> None:
            saved_ids: list[str] = []
            for field_key, raw_val in clean_fields.items():
                try:
                    val = _validate_field_value(norm_section, field_key, raw_val)
                except ValueError:
                    val = raw_val
                slot_key = f"{norm_section}.{field_key.replace(' ', '_')}"
                tags = f"{norm_section} {field_key} {norm_exe}".strip()
                res = self.store.upsert(
                    kind="profile_field",
                    scope=f"section:{norm_section}",
                    slot_key=slot_key,
                    value=val,
                    summary=f"{slot_key} (saved)"[:160],
                    tags=tags,
                    sensitivity="personal",
                    confirm_policy="confirm_before_fill",
                    source="verified_form",
                    confidence=0.85,
                    turn_id=turn_id,
                )
                self._results.append(res)
                if res.item is not None and res.action in ("inserted", "reinforced", "superseded"):
                    saved_ids.append(res.item.id)
            # Bidirectional co_used links across fields filled in the same form.
            for i in range(len(saved_ids)):
                for j in range(i + 1, len(saved_ids)):
                    self.store.add_link(saved_ids[i], saved_ids[j], "co_used", 1.0)
                    self.store.add_link(saved_ids[j], saved_ids[i], "co_used", 1.0)

        return self._enqueue(work)

    # ---- Trigger 4: Closed-loop CUA outcomes & feedback ----
    def record_use(self, item_ids: Sequence[str], *, turn_id: str = "") -> bool:
        ids = [i for i in item_ids if i]
        if not ids:
            return False
        return self._enqueue(lambda: self.store.record_use(ids, turn_id=turn_id))

    def record_feedback(self, item_ids: Sequence[str], *, outcome: str, turn_id: str = "") -> bool:
        ids = [i for i in item_ids if i]
        if not ids:
            return False
        return self._enqueue(lambda: self.store.record_feedback(ids, outcome=outcome, turn_id=turn_id))

    def record_cua_outcome(
        self,
        *,
        goal: str,
        status: str,
        app_exe: str = "",
        steps: Sequence[Any] = (),
        injected_item_ids: Sequence[str] = (),
        turn_id: str = "",
        window_title: str = "",
    ) -> bool:
        """Process a finished CUA run: reinforce hits, induce recipes, and learn recovery quirks."""
        norm_exe = _normalize_exe(app_exe)
        norm_status = (status or "").casefold()
        parsed_steps = [_extract_step_info(s) for s in steps]
        now = float(self._clock())

        def work() -> None:
            if norm_status in ("stuck", "blocked"):
                last_failed = ""
                for act, _ok in reversed(parsed_steps):
                    if act:
                        last_failed = parameterize_ril_action(act)
                        break
                self._pending_stuck.append((now, norm_exe, goal.strip(), last_failed))
                return

            if norm_status != "done":
                return

            # 1) Reinforce any injected memories that helped produce verified done.
            if injected_item_ids:
                self.store.record_feedback(injected_item_ids, outcome="success", turn_id=turn_id)

            raw_actions = [act for act, ok in parsed_steps if ok and act]
            extracted_literals: list[tuple[str, str]] = []
            for raw_act in raw_actions:
                extracted_literals.extend(extract_ril_literals(raw_act))
            verified_actions = [parameterize_ril_action(act) for act in raw_actions]

            # 2) Induce AWM-style parameterized workflow_recipe on >= 2 verified steps,
            #    gated against garbled ASR/corrections and single-run coordinate-only wandering.
            if len(verified_actions) >= 2:
                app_stem = norm_exe.removesuffix(".exe") if norm_exe else "app"
                abstract_goal = " ".join(goal.casefold().split())[:120]
                for placeholder, lit in extracted_literals:
                    low_lit = lit.casefold()
                    if len(low_lit) >= 2 and low_lit in abstract_goal:
                        abstract_goal = abstract_goal.replace(low_lit, placeholder)
                goal_slug = _slug(re.sub(r"\{[a-z]+\}", "", abstract_goal), 5) or "workflow"
                scope = f"app:{norm_exe}" if norm_exe else "global"
                slot_key = f"recipe.{app_stem}.{goal_slug}"
                allow_recipe = _is_coherent_recipe_goal(goal, goal_slug)
                if allow_recipe and not _has_structured_action(verified_actions):
                    cand_key = (scope, slot_key)
                    run_token = f"{turn_id}:{int(now * 1000)}" if turn_id else f"ts:{now:.6f}"
                    seen = self._recipe_seen_runs.get(cand_key)
                    if seen is None:
                        if len(self._recipe_seen_runs) >= _RECIPE_CANDIDATE_CAP:
                            self._recipe_seen_runs.clear()
                        seen = set()
                        self._recipe_seen_runs[cand_key] = seen
                    seen.add(run_token)
                    allow_recipe = len(seen) >= 2
                if allow_recipe:
                    skeleton = " > ".join(verified_actions[:8])
                    payload = json.dumps(
                        {
                            "goal": abstract_goal,
                            "app": norm_exe,
                            "steps": verified_actions[:8],
                        },
                        separators=(",", ":"),
                    )
                    if len(payload) > 512:
                        payload = json.dumps(
                            {"goal": goal_slug, "app": norm_exe, "steps": verified_actions[:4]},
                            separators=(",", ":"),
                        )[:512]
                    summary = f"{norm_exe or app_stem} {goal_slug.replace('_', ' ')} -> {skeleton}"[:160]
                    tags = f"{norm_exe} {app_stem} {goal_slug.replace('_', ' ')} {window_title.casefold()} recipe"
                    res = self.store.upsert(
                        kind="workflow_recipe",
                        scope=scope,
                        slot_key=slot_key,
                        value=payload,
                        summary=summary,
                        tags=tags,
                        sensitivity="public",
                        confirm_policy="auto_hint",
                        source="verified_cua",
                        confidence=0.70,
                        turn_id=turn_id,
                    )
                    self._results.append(res)

            # 3) Induce ICSL-style app_quirk if recovering from a stuck/blocked run within 120 s.
            if norm_exe and verified_actions:
                matched_idx = None
                for idx in range(len(self._pending_stuck) - 1, -1, -1):
                    stuck_ts, stuck_exe, _stuck_goal, failed_action = self._pending_stuck[idx]
                    if stuck_exe == norm_exe and 0.0 <= (now - stuck_ts) <= _RECOVERY_WINDOW_S:
                        matched_idx = (idx, failed_action)
                        break
                if matched_idx is not None:
                    idx, failed_action = matched_idx
                    del self._pending_stuck[idx]
                    recovery = verified_actions[0]
                    if failed_action and recovery and failed_action != recovery:
                        hint = f"after '{failed_action}' failed, use {recovery}"
                    else:
                        hint = f"recover with {recovery}"
                    app_stem = norm_exe.removesuffix(".exe")
                    slot_key = f"quirk.{app_stem}.{_slug(failed_action or recovery, 4) or 'recovery'}"
                    res = self.store.upsert(
                        kind="app_quirk",
                        scope=f"app:{norm_exe}",
                        slot_key=slot_key,
                        value=hint[:512],
                        summary=hint[:160],
                        tags=f"{norm_exe} {app_stem} recovery quirk {failed_action} {recovery}",
                        sensitivity="public",
                        confirm_policy="auto_hint",
                        source="verified_cua",
                        confidence=0.70,
                        turn_id=turn_id,
                    )
                    self._results.append(res)

        return self._enqueue(work)

    def __enter__(self) -> MemoryConsolidator:
        return self

    def __exit__(self, *args) -> None:
        self.close()
