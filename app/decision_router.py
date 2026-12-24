"""Rules-only proposal boundary over the versioned records in decision.py.

Implements the Phase 3 interface from docs/strategy/06-refactor.md section 3:

    observe(turn, epoch)                         -> Observation
    suggest(observation, allowed_pairs)          -> Proposal
    validate(proposal, fresh_snapshot, permit)  -> BoundStep | Block
    dispatch_once(bound_step, stop_token)       -> DispatchRecord
    reconcile(dispatch_record, observed_change) -> Receipt

No OS imports and no host input: snapshots, dispatch and readback are injected,
so unit tests exercise the whole boundary with mocks. The default policy is
rules-only — goals from direct_plan/contextual_plan are converted into
versioned Proposals; no learned ranker is consulted in this phase.
"""
from dataclasses import replace
import hashlib
import itertools

from decision import (Block, BoundStep, DispatchRecord, Observation, Proposal,
                      Receipt, SCHEMA_VERSION)

PROPOSAL_SCHEMA = SCHEMA_VERSION

# Generic clicks, scrolling and key delivery prove dispatch alone: the input
# event is the effect. Every other op needs an independent readback before
# dependent steps may continue.
DISPATCH_PROVEN_OPS = ("click", "scroll", "press")

_ids = itertools.count(1)


def opaque_tag(*parts):
    """A stable opaque identifier; literal titles and values stay out of records."""
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]


def permit_for(proposal):
    """The one permit that authorizes exactly this proposal, and no other."""
    return opaque_tag("permit", PROPOSAL_SCHEMA, proposal.proposal_id, proposal.turn,
                      proposal.epoch, proposal.op, proposal.cid, proposal.observed_version,
                      proposal.expected_effect, proposal.span_refs, proposal.reason)


def proposal_from_goal(goal, observation, target_tag, *, allowed=True):
    """Convert one deterministic Goal into a versioned Proposal.

    The proposal binds the captured window, process instance, document and
    observation revision through the opaque `target_tag` and
    `observation.state_version`. The goal payload stays private to the
    executor; only the op name and opaque tags enter the record.
    """
    payload = getattr(goal, "payload", None) or ()
    op = payload[0] if payload else ""
    return Proposal(turn=observation.turn, epoch=observation.epoch,
                    observed_version=observation.state_version, op=op, cid=target_tag,
                    expected_effect=("text-appended" if op == "append" else
                                     opaque_tag("effect", getattr(goal, "app", ""), op, target_tag,
                                                observation.state_version)),
                    reason="ok" if allowed else "unsupported",
                    proposal_id="prop-%d" % next(_ids))


def observe(turn, epoch, snapshot=None, *, instruction="", candidates=(),
            receipts=(), last_result=""):
    """Build a policy-visible Observation from a fresh read-only snapshot.

    `snapshot` is a windows_observer.Snapshot (duck-typed). Only opaque tags
    cross the boundary — never literal titles, document values or credentials.
    With snapshot=None a bare revision-0 observation is returned, which is
    enough for pure policy tests.
    """
    return Observation(turn=turn, epoch=epoch,
                       state_version=0 if snapshot is None else snapshot.state_version,
                       elapsed_bucket=0, instruction=instruction,
                       foreground="" if snapshot is None else snapshot.foreground_tag,
                       scope="" if snapshot is None else snapshot.scope_tag,
                       candidates=tuple(candidates), receipts=tuple(receipts),
                       last_result=last_result)


def suggest(observation, allowed_pairs, pending=()):
    """Rules-only suggestion over the allowed (op, target) pairs.

    `pending` holds (goal, target_tag) pairs from the deterministic plan. The
    first pending goal becomes a versioned Proposal bound to this observation's
    revision and target when its (op, target) pair is allowed; otherwise the
    proposal carries reason "unsupported" and must not be dispatched (steps are
    never reordered to skip it). An empty queue yields a "finish" Proposal. No
    learned ranker: with the ranker disabled, routes and approvals match the
    existing deterministic plans.
    """
    if not pending:
        return Proposal(turn=observation.turn, epoch=observation.epoch,
                        observed_version=observation.state_version, op="finish",
                        reason="finish", proposal_id="prop-%d" % next(_ids))
    goal, tag = pending[0]
    proposal = proposal_from_goal(goal, observation, tag)
    if (proposal.op, tag) not in allowed_pairs:
        return replace(proposal, reason="unsupported")
    return proposal


def validate(proposal, fresh_snapshot, permit):
    """Re-validate a proposal against a fresh snapshot immediately before input.

    Returns a BoundStep, or a Block. A proposal from an older turn or epoch
    (a late worker cannot rebind itself to a newer turn), or one whose observed
    state is stale while the target is unchanged, asks for read-only
    reobservation (reobserve=True). A changed target — window, process instance
    or document — requires a new decision (reobserve=False). A permit that does
    not match this exact proposal blocks it.
    """
    if permit != permit_for(proposal):
        return Block(proposal.proposal_id, "blocked",
                     "permit does not authorize this exact proposal")
    if (proposal.turn, proposal.epoch) != (fresh_snapshot.turn, fresh_snapshot.epoch):
        return Block(proposal.proposal_id, "stale_target",
                     "late worker cannot rebind to a newer turn", reobserve=True)
    if proposal.cid != fresh_snapshot.target_tag:
        return Block(proposal.proposal_id, "target_changed",
                     "window, process instance or document changed; new decision required")
    if proposal.observed_version != fresh_snapshot.state_version:
        return Block(proposal.proposal_id, "stale_target",
                     "observed state changed; reobserve read-only", reobserve=True)
    return BoundStep(proposal=proposal, bound_version=fresh_snapshot.revision,
                     permit=permit, target_identity=fresh_snapshot.target_tag)


def dispatch_once(bound_step, stop_token, dispatch):
    """Attempt exactly one bound step and return a DispatchRecord.

    `dispatch(bound_step, stop_token)` is the injected executor (production:
    run_direct; tests: a mock — the router itself never emits host input). A
    set stop token blocks dispatch before any input. Every operation requires
    independent readback to establish its effect. Executor errors propagate.
    """
    proposal = bound_step.proposal
    if stop_token is not None and stop_token.is_set():
        return DispatchRecord(step=bound_step, status="blocked",
                              pre_version=bound_step.bound_version, reason="cancelled")
    if bound_step.permit != permit_for(proposal) or proposal.reason != "ok":
        return DispatchRecord(step=bound_step, status="blocked",
                              pre_version=bound_step.bound_version, reason=proposal.reason)
    dispatch(bound_step, stop_token)
    return DispatchRecord(step=bound_step, status="sent_unverified",
                          pre_version=bound_step.bound_version, reason="unverified")


def reconcile(dispatch_record, observed_change):
    """Independently reconcile a dispatch against an observed change.

    `observed_change` is a synthetic effect tag from an independent readback,
    or None/"unknown" when no readback confirmed the effect. Only verified
    context is persisted: an unverified dispatch yields an "unknown" receipt
    and never confirms dependent steps.
    """
    step = dispatch_record.step
    proposal_id = step.proposal.proposal_id
    pre, post = dispatch_record.pre_version, dispatch_record.post_version
    if dispatch_record.status == "verified":
        return Receipt(proposal_id, "verified", pre, post,
                       observed_effect=observed_change or "dispatch", reason="ok")
    if dispatch_record.status in ("blocked", "failed"):
        return Receipt(proposal_id, dispatch_record.status, pre, post,
                       observed_effect="unknown",
                       reason=dispatch_record.reason or "blocked")
    # sent_unverified / pending / unknown: input may have been emitted, but no
    # independent readback has confirmed the effect yet.
    expected = step.proposal.expected_effect
    if not expected or observed_change != expected:
        return Receipt(proposal_id, "unknown", pre, post,
                       observed_effect="unknown", reason="unverified")
    return Receipt(proposal_id, "verified", pre, post,
                   observed_effect=observed_change, reason="ok")


def chain_allows(receipt, next_op=""):
    """True only when a dependent step may follow `receipt`.

    A verified receipt always allows dependents. Any other status stops the
    chain: dependent steps act on the state the previous step was supposed to
    produce, and dispatch-proven ops (click/scroll/press) prove only their own
    dispatch — never that state. This is what stops a second command based on
    an unverified result.
    """
    return receipt.status == "verified"
