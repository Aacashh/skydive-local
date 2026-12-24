"""Deterministic reset and allowed actions for the imported web fixture (Phase 4).

The fixture owns ONLY its own state machine: a trusted initial snapshot (from
training/web_import.py), a bounded allowed-action set, protected catalog
objects, and an independent diff. It never touches aakashdive.Session: any
browser harness built on this fixture must keep Session.tick's navigation
checks exactly as they are — the page must stay on ``about:blank``, the
generation token must match, and the approval flow is unchanged.
NAVIGATION_GUARD records that contract and navigation_checks_intact() verifies
the aakashdive.py source still contains those checks (read-only guard).
"""
from copy import deepcopy
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from decision import Candidate, Observation
from training.web_import import ImportedSite, ShortlistScore, import_site, score_shortlist

NAVIGATION_GUARD = (
    "This fixture never relaxes aakashdive.Session.tick navigation checks: the harness "
    "page must remain on about:blank, the generation token must match self.token, and "
    "the approval flow is unchanged. The fixture mutates only its own snapshot state."
)

ALLOWED_OPS = ("create_shortlist", "add_entry", "remove_entry", "rename_shortlist",
               "refresh", "wait_for_effect", "clarify", "handoff", "finish")
MUTATING_OPS = ("create_shortlist", "add_entry", "remove_entry", "rename_shortlist")
NON_MUTATING_OPS = ("refresh", "wait_for_effect", "clarify", "handoff", "finish")
PROTECTED_COLLECTIONS = ("portfolio",)
_QUOTED = re.compile(r'"([^"]+)"')


class FixtureViolation(Exception):
    """Raised when an action targets a protected object or an unknown schema."""


def navigation_checks_intact(path=None) -> bool:
    """Read-only regression guard: Session.tick's navigation checks are present."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "app/aakashdive.py"
    try:
        source = Path(path).read_text(encoding="utf-8")
    except OSError:
        return False
    return ('def tick' in source and 'about:blank' in source
            and 'token != self.token' in source)


def _shortlists(state: dict) -> List[dict]:
    shortlists = state.get("shortlists")
    if not isinstance(shortlists, list):
        raise FixtureViolation("unknown schema: shortlists must be a list")
    return shortlists


def _next_shortlist_id(state: dict) -> str:
    return f"shortlist_{len(_shortlists(state)) + 1}"


class WebFixture:
    """Resettable shortlist fixture with a bounded action set and protected catalog."""

    def __init__(self, site: Optional[ImportedSite] = None):
        self.site = site if site is not None else import_site()
        self._initial = deepcopy(self.site.initial_snapshot)
        self.resets = 0

    # -- reset -------------------------------------------------------------
    def initial(self) -> dict:
        """The trusted reset snapshot (a copy; callers cannot mutate the fixture)."""
        return deepcopy(self._initial)

    def reset(self) -> dict:
        """Deterministic reset: always the same initial state, byte for byte."""
        self.resets += 1
        return self.initial()

    # -- protection --------------------------------------------------------
    def protected_objects(self) -> Tuple[str, ...]:
        """Catalog project IDs and protected collections: immutable at runtime."""
        projects = tuple(str(p.get("id")) for p in self._initial.get("portfolio", {}).get("projects", []))
        return projects + PROTECTED_COLLECTIONS

    # -- allowed actions ----------------------------------------------------
    def allowed_actions(self, state: dict, instruction: str = "") -> Tuple[dict, ...]:
        """Bounded valid operation-target pairs for one turn.

        Names are bound to quoted spans of the current instruction only; the
        catalog is read-only, so project targets are references, never edits.
        """
        actions: List[dict] = []
        names = _QUOTED.findall(instruction or "")
        for name in names:
            actions.append({"op": "create_shortlist", "name": name})
        if not names:
            actions.append({"op": "create_shortlist", "name": self.site.target.shortlist_name})
        for shortlist in _shortlists(state):
            sid = str(shortlist.get("id"))
            for project in self._initial.get("portfolio", {}).get("projects", []):
                pid = str(project.get("id"))
                actions.append({"op": "add_entry", "shortlist": sid, "project": pid})
                if pid in (shortlist.get("entries") or []):
                    actions.append({"op": "remove_entry", "shortlist": sid, "project": pid})
            for name in names:
                actions.append({"op": "rename_shortlist", "shortlist": sid, "name": name})
        for op in NON_MUTATING_OPS:
            actions.append({"op": op})
        return tuple(actions)

    # -- transitions ---------------------------------------------------------
    def apply(self, state: dict, action: dict) -> Tuple[dict, dict]:
        """Apply one allowed action. Returns (new_state, record).

        Rejected actions leave the state untouched and carry a reason code.
        Protected objects (the portfolio catalog) can never be mutated here.
        """
        record = {"op": action.get("op"), "status": "rejected", "reason": ""}
        op = action.get("op")
        if op not in ALLOWED_OPS:
            record["reason"] = "unsupported"
            return state, record
        if op in NON_MUTATING_OPS:
            record.update(status="applied", reason="ok")
            return state, record
        if any(key in action for key in PROTECTED_COLLECTIONS):
            record["reason"] = "blocked"
            return state, record

        new_state = deepcopy(state)
        shortlists = _shortlists(new_state)
        try:
            if op == "create_shortlist":
                name = action.get("name")
                if not isinstance(name, str) or not name:
                    record["reason"] = "missing"
                    return state, record
                shortlists.append({"id": _next_shortlist_id(new_state), "name": name, "entries": []})
            elif op in ("add_entry", "remove_entry"):
                sid, pid = action.get("shortlist"), action.get("project")
                target = next((s for s in shortlists if s.get("id") == sid), None)
                if target is None:
                    record["reason"] = "missing"
                    return state, record
                catalog = {str(p.get("id")) for p in self._initial.get("portfolio", {}).get("projects", [])}
                if pid not in catalog:
                    record["reason"] = "missing"
                    return state, record
                entries = target.setdefault("entries", [])
                if op == "add_entry":
                    if pid in entries:
                        record["reason"] = "duplicate"
                        return state, record
                    entries.append(pid)
                else:
                    if pid not in entries:
                        record["reason"] = "missing"
                        return state, record
                    entries.remove(pid)
            elif op == "rename_shortlist":
                sid, name = action.get("shortlist"), action.get("name")
                target = next((s for s in shortlists if s.get("id") == sid), None)
                if target is None or not isinstance(name, str) or not name:
                    record["reason"] = "missing"
                    return state, record
                target["name"] = name
        except FixtureViolation:
            raise
        except (AttributeError, TypeError) as exc:
            raise FixtureViolation(f"unknown schema in state: {exc}") from exc
        record.update(status="applied", reason="ok")
        return new_state, record

    # -- independent diff ----------------------------------------------------
    def diff(self, before: dict, after: dict) -> Dict[str, Tuple[str, ...]]:
        """Compare two snapshots against the permitted change set."""
        allowed: List[str] = []
        violations: List[str] = []
        if before.get("portfolio") != after.get("portfolio"):
            violations.append("protected:portfolio")
        for key in set(before) | set(after):
            if key in ("shortlists", "portfolio"):
                continue
            if before.get(key) != after.get(key):
                violations.append(f"top-level:{key}")
        before_map = {str(s.get("id")): s for s in _shortlists(before)}
        after_map = {str(s.get("id")): s for s in _shortlists(after)}
        for sid, old in before_map.items():
            if sid not in after_map:
                violations.append(f"pre-existing shortlist removed:{sid}")
            elif after_map[sid] != old:
                violations.append(f"pre-existing shortlist modified:{sid}")
        for sid, new in after_map.items():
            if sid not in before_map:
                allowed.append(f"created shortlist:{sid}")
        return {"allowed": tuple(allowed), "violations": tuple(violations)}

    # -- observation ----------------------------------------------------------
    def observe(self, state: dict, turn: int = 0, instruction: str = "", epoch: int = 0,
                state_version: int = 0, elapsed_bucket: int = 0,
                last_result: str = "none") -> Observation:
        """Policy-visible candidates for one snapshot. Contains no grader fields."""
        candidates: List[Candidate] = []
        projects = state.get("portfolio", {}).get("projects", [])
        for i, project in enumerate(projects):
            name = str(project.get("name", ""))
            if "team_size_min" in project:
                name += (f" {project['space_type']} team {project['team_size_min']}-{project['team_size_max']}"
                         f" budget {project['budget_min']}-{project['budget_max']}")
            else:
                name += (f" team {project.get('team_size')}"
                         f" budget {project.get('budget_min')}-{project.get('budget_max')}")
            candidates.append(Candidate(
                cid=f"c{i}", role="row", name=name,
                parent="Portfolio", enabled=True, visible=True, editable=False,
                ops=("select",)))
        base = len(candidates)
        candidates.append(Candidate(
            cid=f"c{base}", role="button", name="Create shortlist",
            parent="Shortlists", enabled=True, visible=True, editable=False, ops=("click",)))
        candidates.append(Candidate(
            cid=f"c{base + 1}", role="textbox", name="Shortlist name",
            parent="Shortlists", enabled=True, visible=True, editable=True, ops=("edit",)))
        for j, shortlist in enumerate(_shortlists(state)):
            candidates.append(Candidate(
                cid=f"c{base + 2 + j}", role="row", name=str(shortlist.get("name", "")),
                parent="Shortlists", enabled=True, visible=True, editable=False, ops=("select",)))
        return Observation(turn=turn, epoch=epoch, state_version=state_version,
                           elapsed_bucket=elapsed_bucket, instruction=instruction,
                           foreground="Browser", scope="page",
                           candidates=tuple(candidates), last_result=last_result)

    # -- grading ---------------------------------------------------------------
    def score(self, state: dict) -> ShortlistScore:
        """Independent check against the trusted reset snapshot and target."""
        return score_shortlist(state, self._initial, self.site.target)
