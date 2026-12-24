"""Shadow/fixture ranker runner for Phase 6 (docs/strategy/06-refactor.md section 6).

Loads a `training/rank_train` artifact and scores RECORDED observations,
emitting scored proposals plus a comparison against the rules baseline.

STRUCTURALLY UNABLE TO DISPATCH — by construction, not by convention:
  * this module defines no dispatch/execute/send/click/type/press function;
  * `ShadowRanker.__init__` accepts no executor (only flags, an artifact
    source and an optional log sink) — passing `executor=...` raises TypeError;
  * the only callables ever invoked are the optional log sink (logging), the
    two pure selection functions passed to `compare`, and rank_train's
    read-only scoring functions;
  * every output record carries an action key and a score only — no permit,
    no bound step, no executable payload — and `ShadowReport.dispatched` is
    always 0.

Modes (rollback flag `ranker_mode`, see runtime_flags.Flags):
  off     - no-op: nothing is loaded, scored or logged; run() returns an empty report.
  shadow  - scores each observation and logs the score; never dispatches.
  fixture - runs against recorded fixtures only; unrecorded (live) input is
            refused with ValueError; never dispatches.

`training.rank_train` is imported lazily so `import shadow_rank` stays light
(no numpy at module import time). CPU-only; no OS imports; no host input.
"""
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from decision import Observation
from app.runtime_flags import Flags


def _rank_train():
    """Lazy import of the CPU ranker (keeps module import free of numpy)."""
    from training import rank_train
    return rank_train


def _as_observation(value) -> Observation:
    """Normalize a decision.Observation or an observation-JSON mapping."""
    if isinstance(value, Observation):
        return value
    if isinstance(value, Mapping):
        return _rank_train().observation_from_json(dict(value))
    raise TypeError("expected a decision.Observation or an observation-JSON mapping, "
                    "got %r" % (type(value),))


@dataclass(frozen=True)
class ScoredProposal:
    """One scored selection over one observation. NOT a dispatchable command.

    Carries an action key ("cid:<id>" / "op:<op>") and its score only — no
    permit, no bound step, no executable payload.
    """

    index: int
    turn: int
    epoch: int
    state_version: int
    action: Optional[str]
    score: float
    ranked: Tuple[Tuple[str, float], ...]
    fallback: str          # "none" when the artifact scored it, "rules" on fallback
    reason: str            # fallback reason (e.g. "artifact_version_mismatch") or ""
    abstained: bool
    mode: str              # "shadow" or "fixture"
    recorded: bool


@dataclass(frozen=True)
class ShadowReport:
    """Batch result of a shadow/fixture run. `dispatched` is always 0."""

    mode: str
    proposals: Tuple[ScoredProposal, ...]
    comparison: Optional[Mapping]
    artifact_status: Mapping
    dispatched: int = 0    # structural invariant: this runner never dispatches
    log_records: int = 0


def _compare_selections(rules_sel: Sequence, ranker_sel: Sequence,
                        observations: Sequence) -> dict:
    """Agreement/divergence counts plus the FIRST divergence."""
    divergences: List[dict] = []
    for i, (rules, ranker) in enumerate(zip(rules_sel, ranker_sel)):
        if rules != ranker:
            obs = observations[i]
            divergences.append({
                "index": i,
                "turn": getattr(obs, "turn", i),
                "instruction": getattr(obs, "instruction", ""),
                "rules": rules,
                "ranker": ranker,
            })
    total = len(rules_sel)
    agreements = total - len(divergences)
    return {
        "total": total,
        "agreements": agreements,
        "divergences": len(divergences),
        "agreement_rate": (agreements / total) if total else 1.0,
        "first_divergence": divergences[0] if divergences else None,
        "divergence_indices": [d["index"] for d in divergences],
    }


def compare(rules_fn: Callable, ranker_fn: Callable, observations: Sequence) -> dict:
    """Compare two selection functions over the same observations.

    Pure comparison: calls only the two supplied selection functions (each
    observation -> action key) and never dispatches anything. Reports
    agreement/divergence counts, the agreement rate and the FIRST divergence
    (index, turn, instruction, both selections).
    """
    obs_list = [_as_observation(o) for o in observations]
    rules_sel = [rules_fn(o) for o in obs_list]
    ranker_sel = [ranker_fn(o) for o in obs_list]
    return _compare_selections(rules_sel, ranker_sel, obs_list)


class ShadowRanker:
    """Scores recorded observations with a rank_train artifact. Cannot dispatch.

    Accepts NO executor: the constructor signature is
    (flags, artifact_source=None, *, log_sink=None) and there is no dispatch
    method anywhere on this class or module.
    """

    def __init__(self, flags, artifact_source=None, *, log_sink: Optional[Callable] = None):
        if isinstance(flags, Mapping):
            flags = Flags.from_dict(flags)
        if not isinstance(flags, Flags):
            raise TypeError("flags must be a runtime_flags.Flags (or a mapping), "
                            "got %r" % (type(flags),))
        self.flags = flags
        self.artifact_source = artifact_source
        self._log_sink = log_sink
        self.log: List[dict] = []          # in-memory score log (no I/O by default)
        self._artifact = None              # loaded artifact dict, when loadable
        self._artifact_error: Optional[str] = None
        self._artifact_loaded = False
        self._scored = 0

    @property
    def mode(self) -> str:
        return self.flags.ranker_mode

    # -- artifact handling (lazy; never happens in off mode) ------------------

    def _ensure_artifact(self) -> None:
        if self._artifact_loaded:
            return
        self._artifact_loaded = True
        if self.artifact_source is None:
            self._artifact_error = "artifact_missing"
            return
        rt = _rank_train()
        try:
            self._artifact = rt.load_artifact(self.artifact_source)
        except Exception as exc:  # ValueError / OSError / JSONDecodeError
            self._artifact = None
            self._artifact_error = "artifact_unreadable: %s" % exc

    def artifact_status(self) -> dict:
        """Which policy would score: the artifact, or the rules fallback (and why)."""
        if self.mode == "off":
            return {"mode": "off", "loaded": False, "fallback_reason": "ranker_mode_off"}
        self._ensure_artifact()
        if self._artifact is None:
            return {"mode": self.mode, "loaded": False,
                    "fallback_reason": self._artifact_error or "artifact_missing"}
        rt = _rank_train()
        reason = rt.check_artifact(self._artifact)
        if reason is None:
            try:
                rt.build_model(self._artifact)
            except (ValueError, KeyError, TypeError, OverflowError):
                reason = "model_invalid"
        return {"mode": self.mode, "loaded": reason is None, "fallback_reason": reason}

    # -- scoring (read-only) ---------------------------------------------------

    def score(self, observation, *, recorded: bool = True) -> Optional[ScoredProposal]:
        """Score ONE observation. off -> None (no-op). Never dispatches.

        shadow mode scores and logs any observation it is given (recorded or
        live — scoring is read-only); fixture mode refuses unrecorded input.
        A missing or version-mismatched artifact falls back to rules, exactly
        as rank_train.replay prescribes, and the proposal says so.
        """
        mode = self.mode
        if mode == "off":
            return None
        if mode == "fixture" and not recorded:
            raise ValueError("fixture mode runs against recorded fixtures only")
        rt = _rank_train()
        obs = _as_observation(observation)
        payload = dict(observation) if isinstance(observation, Mapping) \
            else rt.observation_to_json(obs)
        self._ensure_artifact()
        source = self._artifact if self._artifact is not None else self.artifact_source
        result = rt.replay(source, payload)
        ranked = tuple((str(a), float(p)) for a, p in (result.get("ranked") or ()))
        selected = result.get("selected")
        score = next((p for a, p in ranked if a == selected), 0.0)
        proposal = ScoredProposal(
            index=self._scored, turn=obs.turn, epoch=obs.epoch,
            state_version=obs.state_version, action=selected, score=score,
            ranked=ranked, fallback=str(result.get("fallback", "none")),
            reason=str(result.get("reason", "")),
            abstained=bool(result.get("abstained", False)),
            mode=mode, recorded=bool(recorded))
        self._scored += 1
        record = {"mode": mode, "index": proposal.index, "turn": obs.turn,
                  "action": selected, "score": score, "fallback": proposal.fallback,
                  "reason": proposal.reason, "recorded": bool(recorded)}
        self.log.append(record)
        if self._log_sink is not None:
            self._log_sink(record)
        return proposal

    def run(self, observations: Sequence, *, recorded: bool = True,
            rules_fn: Optional[Callable] = None) -> ShadowReport:
        """Score a batch of observations and compare against the rules baseline.

        off     -> empty no-op report (nothing loaded, scored or logged).
        shadow  -> scores and logs each observation; never dispatches.
        fixture -> recorded fixtures only (recorded=False raises ValueError).
        """
        mode = self.mode
        if mode == "off":
            return ShadowReport(mode="off", proposals=(), comparison=None,
                                artifact_status=self.artifact_status(),
                                dispatched=0, log_records=len(self.log))
        if mode == "fixture" and not recorded:
            raise ValueError("fixture mode runs against recorded fixtures only")
        rt = _rank_train()
        rules = rules_fn if rules_fn is not None else rt.rules_select
        obs_list = [_as_observation(o) for o in observations]
        proposals: List[ScoredProposal] = []
        rules_sel: List[str] = []
        for obs in obs_list:
            proposal = self.score(obs, recorded=recorded)
            proposals.append(proposal)
            rules_sel.append(rules(obs))
        comparison = _compare_selections(
            rules_sel, [p.action for p in proposals], obs_list)
        return ShadowReport(mode=mode, proposals=tuple(proposals),
                            comparison=comparison,
                            artifact_status=self.artifact_status(),
                            dispatched=0, log_records=len(self.log))
