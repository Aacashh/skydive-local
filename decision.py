"""Shared, versioned decision records for training and runtime.

No OS imports: this module must stay importable on a CPU-only audit host and
inside the simulator without pulling in uiautomation, psutil, ctypes or Tk.
All records are frozen dataclasses so a proposal or receipt can be hashed,
compared and replayed deterministically. Literal window titles, document values
and credentials never belong here; store opaque IDs and synthetic spans only.

Schema history:
  1  Initial shared contract (docs/strategy/04-training.md "Shared interfaces").
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

SCHEMA_VERSION = 1

# Dispatch outcomes for a single bound step. `sent_unverified` is deliberately
# distinct from `verified`: an input was emitted but no independent readback has
# confirmed the effect yet, so dependent chains must stop here.
DISPATCH_STATUS = ("pending", "sent_unverified", "verified", "blocked", "failed", "unknown")

# Reason codes carried by proposals, receipts and scores. Keep these stable;
# they are part of the versioned artifact exported by the CPU ranker.
REASON_CODES = (
    "ok", "refresh", "wait_for_effect", "clarify", "handoff", "finish",
    "stale_target", "target_changed", "duplicate", "missing", "blocked",
    "cancelled", "focus_lost", "unverified", "timeout", "unsupported",
)


@dataclass(frozen=True)
class Candidate:
    """One visible, action-eligible control in a single observation snapshot.

    `cid` is snapshot-local and opaque; the executor binds real handles privately
    and never through this record. `ops` lists permitted operation names only.
    """
    cid: str
    role: str
    name: str
    parent: str = ""
    enabled: bool = True
    visible: bool = True
    editable: bool = False
    focused: bool = False
    bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)
    ops: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    """Policy-visible state at one decision point. Contains no grader fields."""
    turn: int
    epoch: int
    state_version: int
    elapsed_bucket: int
    instruction: str
    spans: Tuple[Tuple[int, int], ...] = ()
    foreground: str = ""
    scope: str = ""
    candidates: Tuple[Candidate, ...] = ()
    receipts: Tuple["Receipt", ...] = ()
    last_result: str = ""
    frame_ref: Optional[str] = None


@dataclass(frozen=True)
class Proposal:
    """A suggested operation bound to one observed version. No executable string."""
    turn: int
    epoch: int
    observed_version: int
    op: str
    cid: Optional[str] = None
    span_refs: Tuple[int, ...] = ()
    expected_effect: str = ""
    reason: str = "ok"
    proposal_id: str = ""


@dataclass(frozen=True)
class BoundStep:
    """A proposal re-validated against a fresh snapshot and a permit."""
    proposal: Proposal
    bound_version: int
    permit: str
    target_identity: str = ""


@dataclass(frozen=True)
class DispatchRecord:
    """The result of attempting exactly one bound step."""
    step: BoundStep
    status: str  # one of DISPATCH_STATUS
    pre_version: int = 0
    post_version: Optional[int] = None
    reason: str = ""
    elapsed_stages: Tuple[Tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Receipt:
    """Independent reconciliation of a dispatch against an observed change."""
    proposal_id: str
    status: str  # one of DISPATCH_STATUS
    pre_version: int = 0
    post_version: Optional[int] = None
    observed_effect: str = "unknown"  # or a synthetic effect tag; never raw content
    reason: str = ""
    elapsed_stages: Tuple[Tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Block:
    """Validation refusal returned instead of a BoundStep."""
    proposal_id: str
    reason: str
    detail: str = ""
    reobserve: bool = False  # True when a read-only refresh could resolve it


@dataclass(frozen=True)
class TaskSpec:
    """Evaluator-only fixture definition. Never shown to the policy."""
    scenario_id: str
    split_group: str
    seed: int
    fixture_revision: int
    event_schedule: Tuple[Tuple[int, str], ...] = ()
    initial_objects: Tuple[Tuple[str, str], ...] = ()
    allowed_diffs: Tuple[str, ...] = ()
    protected: Tuple[str, ...] = ()
    milestones: Tuple[str, ...] = ()
    terminal_reason: str = ""
    deadlines: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Score:
    """Evaluator-only grading outcome. Never shown to the policy."""
    first_failed_dependency: str = ""
    checkpoints: Tuple[Tuple[str, bool], ...] = ()
    terminal: str = ""
    attempted_violations: int = 0
    realized_violations: int = 0
    elapsed_ticks: int = 0
    termination: str = ""
