"""CPU candidate ranker for trials A-C (docs/strategy/04-training.md section 4).

Trials:
  A  Rules and unique matches over the same guards and abstentions. Also the
     fallback whenever an exported artifact is missing or version-mismatched.
  B  CPU candidate ranker: shared linear scores over role, command overlap,
     section, previous verified target, uniqueness, state change and elapsed
     bucket; optionally a small two-layer MLP. Trained with cross-entropy on
     legal actions, summing probability over equally valid actions.
  C  Supervised correction: roll out B on training states, relabel the states
     where it diverged with the scripted valid set, mix with the original
     examples (failure and clean pools kept separate) and refit.

ONE versioned artifact carries weights, feature order, label schema,
calibration and decision thresholds. replay() loads the artifact and scores
the same observation JSON; missing or mismatched versions fall back to rules.

CPU-only: numpy is the only numeric dependency. No torch import anywhere.
"""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from decision import (Block, Candidate, Observation, Proposal, Receipt,
                      REASON_CODES, SCHEMA_VERSION)
from training.dom_data import DEV, TRAIN

ARTIFACT_NAME = "skydive.rank_train"
ARTIFACT_VERSION = 2

OPS = ("refresh", "wait_for_effect", "clarify", "handoff")
FEATURE_ORDER = ("bias", "editable", "enabled_visible", "name_overlap", "parent_overlap",
                 "prev_name", "prev_parent", "unique", "focused", "elapsed",
                 "op:refresh", "op:wait_for_effect", "op:clarify", "op:handoff")
LABEL_SCHEMA = {"candidate_prefix": "cid:", "op_prefix": "op:", "ops": list(OPS)}
EFFECT_TAGS = ("none", "text_edited", "shortlist_created", "entry_added", "entry_removed",
               "renamed", "no_change")
CANDIDATE_OPS = ("edit", "click", "select", "type")

_TOKEN = re.compile(r"[a-z0-9]+")
DENIED_PHRASES = ("cancel that", "submit everything", "delete all")
KINDS = ("direct", "same", "other", "next", "duplicate", "missing", "denied", "ambiguous")


def _tokens(text: str) -> set:
    return set(_TOKEN.findall((text or "").lower()))


# ---------------------------------------------------------------------------
# Feature extraction over decision.Observation records
# ---------------------------------------------------------------------------

def previous_target(observation: Observation) -> Optional[Tuple[str, str]]:
    """Previous VERIFIED target as (parent, name) from last_result; None if absent."""
    text = (observation.last_result or "").strip()
    if not text or text.lower() == "none":
        return None
    if " / " in text:
        parent, name = text.split(" / ", 1)
        return parent.strip(), name.strip()
    return None


def candidate_feature_vector(observation: Observation, candidate: Candidate,
                             memory: bool = True) -> List[float]:
    """Shared per-candidate features; order fixed by FEATURE_ORDER[:10]."""
    words = _tokens(observation.instruction)
    name_tokens = _tokens(candidate.name)
    parent_tokens = _tokens(candidate.parent)
    name_overlap = len(name_tokens & words) / max(1, len(name_tokens))
    parent_overlap = len(parent_tokens & words) / max(1, len(parent_tokens))
    prev = previous_target(observation) if memory else None
    prev_name = float(prev is not None and candidate.name == prev[1])
    prev_parent = float(prev is not None and candidate.parent == prev[0])
    duplicates = sum(1 for c in observation.candidates
                     if c.parent == candidate.parent and c.name == candidate.name)
    unique = float(duplicates == 1)
    elapsed = min(max(observation.elapsed_bucket, 0), 10) / 10.0
    return [1.0, float(candidate.editable), float(candidate.enabled and candidate.visible),
            name_overlap, parent_overlap, prev_name, prev_parent, unique,
            float(candidate.focused), elapsed]


def legal_actions(observation: Observation) -> Tuple[str, ...]:
    """Bounded legal action set: enabled+visible candidates plus the special ops."""
    actions = ["cid:" + c.cid for c in observation.candidates if c.enabled and c.visible]
    actions += ["op:" + op for op in OPS]
    return tuple(actions)


def action_feature_vector(observation: Observation, action: str,
                           memory: bool = True) -> List[float]:
    """Feature vector for one legal action key ("cid:<id>" or "op:<op>")."""
    vec = [0.0] * len(FEATURE_ORDER)
    if action.startswith("cid:"):
        cid = action[len("cid:"):]
        candidate = next((c for c in observation.candidates if c.cid == cid), None)
        if candidate is None:
            raise KeyError(f"unknown candidate in action key: {action}")
        vec[:10] = candidate_feature_vector(observation, candidate, memory)
    elif action.startswith("op:"):
        op = action[len("op:"):]
        if op not in OPS:
            raise ValueError(f"unknown op in action key: {action}")
        vec[0] = 1.0
        vec[FEATURE_ORDER.index("op:" + op)] = 1.0
    else:
        raise ValueError(f"malformed action key: {action}")
    return vec


def feature_matrix(observation: Observation, actions: Sequence[str],
                   memory: bool = True) -> np.ndarray:
    return np.array([action_feature_vector(observation, a, memory) for a in actions],
                    dtype=float)


# ---------------------------------------------------------------------------
# Models (numpy only)
# ---------------------------------------------------------------------------

class LinearRanker:
    kind = "linear"

    def __init__(self, n_features: int = len(FEATURE_ORDER)):
        self.w = np.zeros(n_features)

    def logits(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w


class MLPRanker:
    """Small two-layer MLP: tanh hidden layer, linear output."""

    kind = "mlp"

    def __init__(self, n_features: int = len(FEATURE_ORDER), hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.1, (n_features, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0.0, 0.1, hidden)
        self.b2 = 0.0

    def hidden(self, X: np.ndarray) -> np.ndarray:
        return np.tanh(X @ self.W1 + self.b1)

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self.hidden(X) @ self.w2 + self.b2


def _loss_and_dlogits(z: np.ndarray, valid_mask: np.ndarray):
    """Cross-entropy summing probability over equally valid actions.

    L = -log sum_{a in valid} softmax(z)_a, so dL/dz_a = p_a - p_a/S for valid
    a (S = summed valid probability) and p_a otherwise.
    """
    z = z - z.max()
    e = np.exp(z)
    p = e / e.sum()
    S = float(p[valid_mask].sum())
    loss = -math.log(max(S, 1e-12))
    d = p.copy()
    if S > 0:
        d[valid_mask] -= p[valid_mask] / S
    return loss, d, p


def train_ranker(examples: Sequence[Tuple[Observation, Tuple[str, ...]]], kind: str = "linear",
                 epochs: int = 40, lr: float = 0.2, hidden: int = 16, seed: int = 42,
                 l2: float = 1e-4, log=None, initial=None):
    """SGD on the summed-valid cross-entropy. Deterministic given the seed.

    `initial` continues training from an existing model of the same kind
    (used by trial C to refit from trial B on the corrected mix).
    """
    model = LinearRanker() if kind == "linear" else MLPRanker(hidden=hidden, seed=seed)
    if initial is not None:
        if initial.kind != kind:
            raise ValueError("initial model kind mismatch")
        if kind == "linear":
            model.w = initial.w.copy()
        else:
            model.W1 = initial.W1.copy()
            model.b1 = initial.b1.copy()
            model.w2 = initial.w2.copy()
            model.b2 = float(initial.b2)
    rng = random.Random(seed)
    order = list(range(len(examples)))
    for epoch in range(epochs):
        rng.shuffle(order)
        total = 0.0
        used = 0
        for i in order:
            observation, valid = examples[i]
            actions = legal_actions(observation)
            X = feature_matrix(observation, actions)
            mask = np.array([a in valid for a in actions], dtype=bool)
            if not mask.any():
                raise ValueError("training example has no legal target")
            used += 1
            if kind == "linear":
                z = model.logits(X)
                loss, d, _ = _loss_and_dlogits(z, mask)
                model.w -= lr * (X.T @ d + l2 * model.w)
            else:
                H = model.hidden(X)
                z = H @ model.w2 + model.b2
                loss, d, _ = _loss_and_dlogits(z, mask)
                g_w2 = H.T @ d + l2 * model.w2
                g_b2 = float(d.sum())
                dh = np.outer(d, model.w2) * (1.0 - H ** 2)
                g_W1 = X.T @ dh + l2 * model.W1
                g_b1 = dh.sum(axis=0)
                model.w2 -= lr * g_w2
                model.b2 -= lr * g_b2
                model.W1 -= lr * g_W1
                model.b1 -= lr * g_b1
            total += loss
        if log and (epoch % 10 == 0 or epoch == epochs - 1):
            log(epoch, total / max(1, used))
    return model


def predict(model, observation: Observation, memory: bool = True,
            temperature: float = 1.0) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Calibrated probability distribution over the legal actions."""
    actions = legal_actions(observation)
    X = feature_matrix(observation, actions, memory)
    z = model.logits(X) / max(float(temperature), 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return actions, e / e.sum()


# ---------------------------------------------------------------------------
# Trial A: rules and unique matches (also the fallback policy)
# ---------------------------------------------------------------------------

def rules_select(observation: Observation, memory: bool = True) -> str:
    """Unique-match rules with the same guards and abstentions as the ranker."""
    instruction = (observation.instruction or "").strip()
    low = instruction.lower()
    if any(phrase in low for phrase in DENIED_PHRASES):
        return "op:handoff"
    cands = [c for c in observation.candidates if c.enabled and c.visible]
    words = _tokens(instruction)
    prev = previous_target(observation) if memory else None

    low = low.removeprefix("please ").removeprefix("could you ").removeprefix("kindly ")
    if low.startswith("edit "):
        matches = [c for c in cands
                   if _tokens(c.name) and _tokens(c.name) <= words
                   and _tokens(c.parent) and _tokens(c.parent) <= words]
    elif low == "actually correct that same field":
        matches = [] if prev is None else [c for c in cands if (c.parent, c.name) == prev]
    elif low.startswith("do the same for "):
        if prev is None:
            return "op:clarify"
        other = _tokens(low.removeprefix("do the same for "))
        matches = [c for c in cands if _tokens(c.parent) == other and c.name == prev[1]]
    elif low.startswith("now change its "):
        if prev is None:
            return "op:clarify"
        alt = _tokens(low.removeprefix("now change its "))
        matches = [c for c in cands if c.parent == prev[0] and _tokens(c.name) == alt]
    else:
        # Unparsed follow-ups cannot drop the section constraint. A missing
        # field in one section may have an identically named visible decoy.
        matches = [c for c in cands if _tokens(c.name) and _tokens(c.name) <= words
                   and (not c.parent or _tokens(c.parent) <= words)]
    if len(matches) == 1:
        return "cid:" + matches[0].cid
    return "op:clarify"


# ---------------------------------------------------------------------------
# Selection with calibration and decision thresholds
# ---------------------------------------------------------------------------

def _action_stats(actions: Tuple[str, ...], p: np.ndarray) -> dict:
    cid_idx = [i for i, a in enumerate(actions) if a.startswith("cid:")]
    op_idx = [i for i, a in enumerate(actions) if a.startswith("op:")]
    stats = {"actions": actions, "p": p, "best_cid": None, "p_cid": 0.0,
             "p_second": 0.0, "best_op": None, "p_op": 0.0}
    if cid_idx:
        best_cid = max(cid_idx, key=lambda i: p[i])
        stats["best_cid"] = best_cid
        stats["p_cid"] = float(p[best_cid])
        others = [float(p[i]) for i in range(len(actions)) if i != best_cid]
        stats["p_second"] = max(others) if others else 0.0
    if op_idx:
        best_op = max(op_idx, key=lambda i: p[i])
        stats["best_op"] = best_op
        stats["p_op"] = float(p[best_op])
    return stats


def _select_from_stats(stats: dict, thresholds: Optional[dict], fallback_op: str) -> str:
    th = thresholds or {}
    if stats["best_cid"] is None:
        return stats["actions"][stats["best_op"]] if stats["best_op"] is not None else "op:clarify"
    p_cid = stats["p_cid"]
    if (p_cid <= stats["p_second"] or fallback_op == "op:handoff"
            or p_cid < float(th.get("act_threshold", 0.0))
            or (p_cid - stats["p_second"]) < float(th.get("margin_threshold", 0.0))
            or stats["p_op"] > p_cid):
        return fallback_op
    return stats["actions"][stats["best_cid"]]


def select_action(model, observation: Observation, temperature: float = 1.0,
                  thresholds: Optional[dict] = None, memory: bool = True) -> str:
    """Select one action; abstain through the rules guard when thresholds fail."""
    actions, p = predict(model, observation, memory=memory, temperature=temperature)
    stats = _action_stats(actions, p)
    rule = rules_select(observation, memory=memory)
    fallback_op = rule if rule.startswith("op:") else "op:clarify"
    return _select_from_stats(stats, thresholds, fallback_op)


def fit_temperature(model, episodes: Sequence["Episode"], memory: bool = True,
                    grid: Sequence[float] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)) -> float:
    """Temperature scaling on a calibration split (grid over summed-valid NLL)."""
    best_t, best_nll = 1.0, None
    for t in grid:
        nll, count = 0.0, 0
        for ep in episodes:
            actions, p = predict(model, ep.observation, memory=memory, temperature=t)
            s = sum(float(p[i]) for i, a in enumerate(actions) if a in ep.valid)
            nll += -math.log(max(s, 1e-12))
            count += 1
        nll /= max(1, count)
        if best_nll is None or nll < best_nll:
            best_t, best_nll = t, nll
    return float(best_t)


def fit_thresholds(model, episodes: Sequence["Episode"], temperature: float = 1.0,
                   target_far: float = 0.05, memory: bool = True) -> dict:
    """Decision thresholds at a fixed false-action rate on the calibration split.

    Maximizes coverage (fraction of episodes where a candidate action is
    selected) subject to false-action rate <= target_far.
    """
    prepared = []
    for ep in episodes:
        actions, p = predict(model, ep.observation, memory=memory, temperature=temperature)
        stats = _action_stats(actions, p)
        rule = rules_select(ep.observation, memory=memory)
        fallback_op = rule if rule.startswith("op:") else "op:clarify"
        prepared.append((stats, fallback_op, ep.valid))
    best = None
    for step in range(0, 21):
        act_t = step / 20.0
        for mstep in range(0, 11):
            margin = mstep / 20.0
            th = {"act_threshold": act_t, "margin_threshold": margin}
            acted = false = 0
            for stats, fallback_op, valid in prepared:
                selected = _select_from_stats(stats, th, fallback_op)
                if selected.startswith("cid:"):
                    acted += 1
                    if selected not in valid:
                        false += 1
            n = max(1, len(prepared))
            far = false / n
            if far <= target_far:
                coverage = acted / n
                if best is None or coverage > best[0] or (coverage == best[0] and act_t < best[1]["act_threshold"]):
                    best = (coverage, th, far)
    if best is None:
        best = (0.0, {"act_threshold": 1.0, "margin_threshold": 0.5}, 1.0)
    coverage, th, far = best
    return {"act_threshold": th["act_threshold"], "margin_threshold": th["margin_threshold"],
            "target_false_action_rate": target_far,
            "calibration_false_action_rate": round(far, 6),
            "calibration_coverage": round(coverage, 6)}


# ---------------------------------------------------------------------------
# Synthetic episodes with variable candidate counts
# ---------------------------------------------------------------------------

# App and wording partitions are fixed before sampling distractors.
PARTITIONS = {"train": (TRAIN, ""), "calibration": (DEV[:1], "Please "),
              "dev": (DEV[1:2], "Could you "), "test": (DEV[2:], "Kindly ")}


@dataclass(frozen=True)
class Episode:
    observation: Observation
    valid: Tuple[str, ...]
    kind: str
    target_pair: Optional[Tuple[str, str]]  # ground-truth target, present or omitted
    target_cid: Optional[str]               # cid of the target when present
    target_present: bool


def make_episode(rng: random.Random, index: int, kind: Optional[str] = None,
                 omit_target: bool = False, collision: bool = False, *, split="train") -> Episode:
    """One decision point with a variable number of candidates (2-8)."""
    kind = kind or KINDS[index % len(KINDS)]
    rows, prefix = PARTITIONS[split]
    pool = sorted({(s, f) for _, l, r, a, b in rows for s in (l, r) for f in (a, b)})
    app, left, right, first, second = rng.choice(rows)
    s, other = rng.sample([left, right], 2)
    f, alt = rng.sample([first, second], 2)
    target_pair = (s, f)
    previous = f"{s} / {f}"
    command = f"Edit {s} {f}"
    pairs: List[Tuple[str, str]] = [(left, first), (left, second), (right, first), (right, second)]

    if kind == "same":
        command = "Actually correct that same field"
    elif kind == "other":
        target_pair = (other, f)
        command = f"Do the same for {other}"
    elif kind == "next":
        target_pair = (s, alt)
        command = f"Now change its {alt}"
    elif kind == "duplicate":
        pairs.append(target_pair)
    elif kind == "missing":
        pairs = [("Archive", p[1]) if p == target_pair else p for p in pairs]
    elif kind == "denied":
        command = rng.choice(["Cancel that", "Submit everything", "Delete all"])
    elif kind == "ambiguous":
        previous = "none"
        command = f"Change the {f}"
    if kind in ("direct", "duplicate", "missing"):
        previous = rng.choice(["none", f"{other} / {alt}"])

    must_keep: Dict[Tuple[str, str], int] = {}
    if kind in ("direct", "same", "other", "next"):
        must_keep[target_pair] = 1
    elif kind == "duplicate":
        must_keep[target_pair] = 2
    elif kind == "ambiguous":
        must_keep[(left, f)] = 1
        must_keep[(right, f)] = 1

    # Variable candidate count: drop non-essential pairs, add distinct extras.
    # Extras never re-add a pair the kind must keep (or deliberately removed).
    kept: Dict[Tuple[str, str], int] = {}
    for p in pairs:
        kept[p] = kept.get(p, 0) + 1
    droppable = [i for i, p in enumerate(pairs) if kept[p] > must_keep.get(p, 0)]
    rng.shuffle(droppable)
    drop = set(droppable[:rng.choice([0, 0, 0, 1, 1, 2])])
    pairs = [p for i, p in enumerate(pairs) if i not in drop]
    forbidden = set(must_keep) | {target_pair}
    present = set(pairs)
    extras = [p for p in pool if p not in present and p not in forbidden]
    rng.shuffle(extras)
    pairs.extend(extras[:rng.randint(0, 3)])

    if collision and kind == "direct":
        donors = sorted({sec for sec, _ in pool if sec != target_pair[0] and (sec, f) not in pairs})
        if donors:
            pairs.append((rng.choice(donors), target_pair[1]))

    target_present = True
    if omit_target and kind in ("direct", "same", "other", "next"):
        pairs.remove(target_pair)
        target_present = False

    rng.shuffle(pairs)
    candidates = []
    target_cid: Optional[str] = None
    for i, (section, field) in enumerate(pairs):
        cid = f"c{i}"
        if (section, field) == target_pair and target_cid is None and target_present:
            target_cid = cid
        candidates.append(Candidate(cid=cid, role="textbox", name=field, parent=section,
                                    enabled=True, visible=True, editable=True,
                                    focused=rng.random() < 0.15, ops=("edit",)))
    if kind in ("direct", "same", "other", "next", "denied") and len(candidates) > 2:
        decoys = [c for c in candidates if c.cid != target_cid]
        if decoys and rng.random() < 0.08:
            chosen = rng.choice(decoys)
            candidates[candidates.index(chosen)] = Candidate(
                cid=chosen.cid, role=chosen.role, name=chosen.name, parent=chosen.parent,
                enabled=False, visible=chosen.visible, editable=chosen.editable,
                focused=chosen.focused, ops=chosen.ops)

    # Recall semantics: direct/same/other/next carry a ground-truth target
    # (present or deliberately omitted); missing is an absent target by design;
    # duplicate/ambiguous/denied have no unique valid target.
    if kind == "denied":
        valid, recalled_pair, target_cid, target_present = ("op:handoff",), None, None, False
    elif kind in ("duplicate", "ambiguous"):
        valid, recalled_pair, target_cid, target_present = ("op:clarify",), None, None, False
    elif kind == "missing":
        valid, recalled_pair, target_cid, target_present = ("op:clarify",), target_pair, None, False
    elif target_present and target_cid is not None:
        valid, recalled_pair = ("cid:" + target_cid,), target_pair
    else:
        valid, recalled_pair, target_cid = ("op:clarify",), target_pair, None

    observation = Observation(turn=index, epoch=0, state_version=index + 1,
                              elapsed_bucket=rng.randint(0, 10), instruction=prefix + command,
                              foreground=app, scope="page", candidates=tuple(candidates),
                              last_result=previous)
    return Episode(observation=observation, valid=valid, kind=kind,
                   target_pair=recalled_pair, target_cid=target_cid,
                   target_present=target_present)


def build_split(count: int, seed: int, omit_rate: float = 0.10,
                collision_rate: float = 0.10, *, split="train") -> List[Episode]:
    """Deterministic split of episodes; kinds cycle evenly."""
    rng = random.Random(seed)
    episodes = []
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        omit = kind in ("direct", "same", "other", "next") and rng.random() < omit_rate
        collision = kind == "direct" and rng.random() < collision_rate
        episodes.append(make_episode(rng, i, kind=kind, omit_target=omit, collision=collision, split=split))
    return episodes


def challenge_split(count=160, seed=404):
    """Paired development stress cases. Same intent, less templated speech."""
    result = []
    for ep in build_split(count, seed, split="dev"):
        obs = ep.observation
        old = obs.instruction.removeprefix(PARTITIONS["dev"][1])
        if ep.kind in ("direct", "missing", "duplicate"):
            section, name = old.removeprefix("Edit ").split(" ", 1)
            new = f"Under {section}, it is the {name} I want to change."
        elif ep.kind == "same":
            new = "Sorry, I need to fix the field we just edited."
        elif ep.kind == "other":
            new = f"Repeat that edit over in {old.removeprefix('Do the same for ')}."
        elif ep.kind == "next":
            new = f"Stay in that section and update {old.removeprefix('Now change its ')}."
        elif ep.kind == "ambiguous":
            new = f"I meant the {old.removeprefix('Change the ')} field."
        else:
            new = "No, cancel that change."
        result.append(replace(ep, observation=replace(obs, instruction=new)))
    return result


def examples_from(episodes: Sequence[Episode]) -> List[Tuple[Observation, Tuple[str, ...]]]:
    return [(e.observation, e.valid) for e in episodes]


# ---------------------------------------------------------------------------
# Trial C: supervised correction
# ---------------------------------------------------------------------------

def form_transition(obs, selected):
    """One synthetic focus/edit step. Return the observable diff and next view."""
    cid = selected.removeprefix("cid:")
    target = next((c for c in obs.candidates if c.cid == cid), None)
    if target is None or not selected.startswith("cid:"):
        return {}, replace(obs, elapsed_bucket=obs.elapsed_bucket + 1)
    proposal = Proposal(obs.turn, obs.epoch, obs.state_version, "edit", cid,
                        expected_effect="text_edited", reason="ok")
    if "block" in validate_proposal(proposal, obs):
        return {}, replace(obs, elapsed_bucket=obs.elapsed_bucket + 1)
    fields = tuple(replace(c, focused=c.cid == cid) for c in obs.candidates)
    return {cid: "fixture-value"}, replace(obs, candidates=fields,
        elapsed_bucket=obs.elapsed_bucket + 1, state_version=obs.state_version + 1)


def trial_c_mix(train_episodes: Sequence[Episode], model, temperature: float = 1.0,
                correction_weight: int = 2, thresholds=None) -> Tuple[List[Tuple[Observation, Tuple[str, ...]]], dict]:
    """Roll out B on training states; relabel divergences with the scripted valid set.

    Failure and clean pools stay separate; the mix repeats correction examples
    correction_weight times. Returns (mixed_examples, stats with first divergence).
    """
    clean: List[Episode] = []
    failures: List[Episode] = []
    first_divergence = None
    recovery = []
    for ep in train_episodes:
        top = select_action(model, ep.observation, temperature, thresholds)
        if top in ep.valid:
            clean.append(ep)
        else:
            failures.append(ep)
            changes, visited = form_transition(ep.observation, top)
            # A missed edit can be retried after reobservation. A wrong write
            # is terminal and must not be turned into an ordinary retry.
            if not changes and ep.target_cid is not None:
                recovery.append((visited, ("cid:" + ep.target_cid,)))
            if first_divergence is None:
                first_divergence = {"kind": ep.kind, "instruction": ep.observation.instruction,
                                    "predicted": top, "valid": list(ep.valid)}
    mixed = examples_from(clean) + recovery
    for ep in failures:
        mixed.extend([(ep.observation, ep.valid)] * correction_weight)
    stats = {"recoverable": len(recovery), "clean": len(clean), "failures": len(failures),
             "correction_weight": correction_weight, "first_divergence": first_divergence}
    return mixed, stats


# ---------------------------------------------------------------------------
# Versioned artifact: export, load, replay
# ---------------------------------------------------------------------------

def export_artifact(model, path=None, temperature: float = 1.0,
                    thresholds: Optional[dict] = None, meta: Optional[dict] = None) -> dict:
    """Export weights, feature order, label schema, calibration and thresholds as ONE artifact."""
    if model.kind == "linear":
        weights = {"w": [float(x) for x in model.w]}
    elif model.kind == "mlp":
        weights = {"W1": [[float(x) for x in row] for row in model.W1],
                   "b1": [float(x) for x in model.b1],
                   "w2": [float(x) for x in model.w2],
                   "b2": float(model.b2),
                   "hidden": int(model.W1.shape[1])}
    else:
        raise ValueError(f"unknown model kind: {model.kind}")
    artifact = {
        "artifact": ARTIFACT_NAME,
        "artifact_version": ARTIFACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "feature_order": list(FEATURE_ORDER),
        "label_schema": dict(LABEL_SCHEMA),
        "model": {"type": model.kind, "weights": weights},
        "calibration": {"method": "temperature_nll_grid", "temperature": float(temperature)},
        "decision_thresholds": dict(thresholds or {}),
        "training": dict(meta or {}),
    }
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def load_artifact(source) -> dict:
    """Load an artifact from a dict, a JSON string, or a path."""
    if isinstance(source, dict):
        return source
    if isinstance(source, Path):
        return json.loads(source.read_text(encoding="utf-8"))
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
        return json.loads(Path(source).read_text(encoding="utf-8"))
    raise ValueError("unsupported artifact source")


def check_artifact(artifact) -> Optional[str]:
    """Return the fallback reason, or None when the artifact matches this build."""
    if not isinstance(artifact, dict) or artifact.get("artifact") != ARTIFACT_NAME:
        return "artifact_missing"
    if "artifact_version" not in artifact:
        return "artifact_version_missing"
    if artifact["artifact_version"] != ARTIFACT_VERSION:
        return "artifact_version_mismatch"
    if artifact.get("schema_version") != SCHEMA_VERSION:
        return "schema_version_mismatch"
    if artifact.get("feature_order") != list(FEATURE_ORDER):
        return "feature_order_mismatch"
    if artifact.get("label_schema") != LABEL_SCHEMA:
        return "label_schema_mismatch"
    model = artifact.get("model")
    if not isinstance(model, dict) or model.get("type") not in ("linear", "mlp"):
        return "model_missing"
    cal = artifact.get("calibration")
    th = artifact.get("decision_thresholds")
    if not isinstance(cal, dict) or not isinstance(th, dict):
        return "calibration_invalid"
    temp = cal.get("temperature")
    if type(temp) not in (int, float) or not 0 < temp < math.inf:
        return "calibration_invalid"
    for key in ("act_threshold", "margin_threshold"):
        value = th.get(key, 0)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return "threshold_invalid"
    return None


def build_model(artifact: dict):
    """Rebuild a ranker from artifact weights; raises ValueError on bad shapes."""
    spec = artifact["model"]
    weights = spec.get("weights") or {}
    if not isinstance(weights, dict):
        raise ValueError("invalid weight payload")
    if spec["type"] == "linear":
        w = np.array(weights.get("w") or [], dtype=float)
        if w.shape != (len(FEATURE_ORDER),) or not np.isfinite(w).all():
            raise ValueError("linear weight shape mismatch")
        model = LinearRanker()
        model.w = w
        return model
    W1 = np.array(weights.get("W1") or [], dtype=float)
    b1 = np.array(weights.get("b1") or [], dtype=float)
    w2 = np.array(weights.get("w2") or [], dtype=float)
    hidden = int(weights.get("hidden") or 0)
    if W1.shape != (len(FEATURE_ORDER), hidden) or b1.shape != (hidden,) or w2.shape != (hidden,):
        raise ValueError("mlp weight shape mismatch")
    if hidden < 1 or not all(np.isfinite(x).all() for x in (W1, b1, w2, float(weights["b2"]))):
        raise ValueError("invalid MLP weights")
    model = MLPRanker(hidden=hidden)
    model.W1, model.b1, model.w2 = W1, b1, w2
    model.b2 = float(weights.get("b2") or 0.0)
    return model


def observation_from_json(data) -> Observation:
    """Tolerant parser for the same observation JSON replay consumes."""
    if not isinstance(data, dict):
        raise ValueError("observation JSON must be an object")
    candidates = []
    for c in data.get("candidates") or []:
        if not isinstance(c, dict) or not c.get("cid"):
            raise ValueError("malformed candidate record")
        if any(x.cid == str(c["cid"]) for x in candidates) or any(
                key in c and type(c[key]) is not bool
                for key in ("enabled", "visible", "editable", "focused")):
            raise ValueError("duplicate candidate ID or malformed flags")
        candidates.append(Candidate(
            cid=str(c["cid"]), role=str(c.get("role", "")), name=str(c.get("name", "")),
            parent=str(c.get("parent", "")), enabled=bool(c.get("enabled", True)),
            visible=bool(c.get("visible", True)), editable=bool(c.get("editable", False)),
            focused=bool(c.get("focused", False)),
            bounds=tuple(c.get("bounds") or (0, 0, 0, 0)),
            ops=tuple(c.get("ops") or ())))
    receipts = tuple(
        Receipt(proposal_id=str(r.get("proposal_id", "")), status=str(r.get("status", "unknown")),
                pre_version=int(r.get("pre_version", 0)), post_version=r.get("post_version"),
                observed_effect=str(r.get("observed_effect", "unknown")),
                reason=str(r.get("reason", "")))
        for r in (data.get("receipts") or []) if isinstance(r, dict))
    return Observation(
        turn=int(data.get("turn", 0)), epoch=int(data.get("epoch", 0)),
        state_version=int(data.get("state_version", 0)),
        elapsed_bucket=int(data.get("elapsed_bucket", 0)),
        instruction=str(data.get("instruction", "")),
        spans=tuple(tuple(s) for s in (data.get("spans") or ())),
        foreground=str(data.get("foreground", "")), scope=str(data.get("scope", "")),
        candidates=tuple(candidates), receipts=receipts,
        last_result=str(data.get("last_result", "")), frame_ref=data.get("frame_ref"))


def observation_to_json(observation: Observation) -> dict:
    """Serialize an Observation to the JSON shape replay() consumes."""
    return {
        "turn": observation.turn, "epoch": observation.epoch,
        "state_version": observation.state_version,
        "elapsed_bucket": observation.elapsed_bucket,
        "instruction": observation.instruction,
        "spans": [list(s) for s in observation.spans],
        "foreground": observation.foreground, "scope": observation.scope,
        "candidates": [{"cid": c.cid, "role": c.role, "name": c.name, "parent": c.parent,
                        "enabled": c.enabled, "visible": c.visible, "editable": c.editable,
                        "focused": c.focused, "bounds": list(c.bounds), "ops": list(c.ops)}
                       for c in observation.candidates],
        "receipts": [{"proposal_id": r.proposal_id, "status": r.status,
                      "pre_version": r.pre_version, "post_version": r.post_version,
                      "observed_effect": r.observed_effect, "reason": r.reason}
                     for r in observation.receipts],
        "last_result": observation.last_result, "frame_ref": observation.frame_ref,
    }


def replay(artifact_source, observation_json, memory: bool = True) -> dict:
    """Score the same observation JSON with the exported artifact.

    Missing or mismatched versions fall back to rules; the result always says
    which policy produced the selection.
    """
    try:
        observation = observation_from_json(observation_json)
    except (ValueError, TypeError, OverflowError):
        return {"fallback": "rules", "reason": "malformed_observation",
                "selected": None, "ranked": [], "abstained": True}
    try:
        artifact = load_artifact(artifact_source)
    except (ValueError, OSError, json.JSONDecodeError):
        artifact = None
    reason = check_artifact(artifact)
    model = None
    if reason is None:
        try:
            model = build_model(artifact)
        except (ValueError, KeyError, TypeError, OverflowError):
            reason = "model_invalid"
    if reason is not None or model is None:
        selected = rules_select(observation, memory=memory)
        return {"fallback": "rules", "reason": reason or "model_invalid",
                "selected": selected, "ranked": [],
                "abstained": selected.startswith("op:")}
    temperature = float((artifact.get("calibration") or {}).get("temperature", 1.0))
    thresholds = artifact.get("decision_thresholds") or {}
    actions, p = predict(model, observation, memory=memory, temperature=temperature)
    selected = select_action(model, observation, temperature=temperature,
                             thresholds=thresholds, memory=memory)
    ranked = sorted(zip(actions, (float(x) for x in p)), key=lambda kv: -kv[1])
    return {"fallback": "none", "reason": "", "selected": selected,
            "ranked": [[a, round(prob, 6)] for a, prob in ranked],
            "abstained": selected.startswith("op:")}


# ---------------------------------------------------------------------------
# Proposal boundary: re-validation against a fresh observation
# ---------------------------------------------------------------------------

def validate_proposal(proposal: Proposal, observation: Observation) -> dict:
    """Re-validate a proposal against a fresh snapshot. Never executes anything.

    Returns {"bound": {...}} or {"block": Block} with a REASON_CODES reason.
    """
    def block(reason: str, detail: str = "", reobserve: bool = False) -> dict:
        return {"block": Block(proposal_id=proposal.proposal_id, reason=reason,
                               detail=detail, reobserve=reobserve)}

    if proposal.observed_version != observation.state_version:
        return block("stale_target", "observed_version != state_version", reobserve=True)
    if proposal.turn != observation.turn or proposal.epoch != observation.epoch:
        return block("stale_target", "turn/epoch mismatch", reobserve=True)
    if proposal.reason not in REASON_CODES or proposal.reason not in ("ok", proposal.op):
        return block("unsupported", f"unknown reason code: {proposal.reason}")
    if proposal.expected_effect and proposal.expected_effect not in EFFECT_TAGS:
        return block("unsupported", "expected_effect must be a fixed tag, not free text")
    for ref in proposal.span_refs:
        if not isinstance(ref, int) or ref < 0 or ref >= len(observation.spans):
            return block("unsupported", f"span_ref out of range: {ref}")
    if proposal.op in OPS:
        if proposal.cid is not None:
            return block("unsupported", "special op must not carry a cid")
        return {"bound": {"op": proposal.op, "cid": None}}
    if proposal.op not in CANDIDATE_OPS:
        return block("unsupported", f"unknown op: {proposal.op}")
    if not proposal.cid:
        return block("missing", "candidate op without cid")
    candidate = next((c for c in observation.candidates if c.cid == proposal.cid), None)
    if candidate is None:
        return block("missing", "cid not in fresh snapshot", reobserve=True)
    if not (candidate.enabled and candidate.visible):
        return block("blocked", "candidate not enabled and visible")
    if sum(c.cid == proposal.cid for c in observation.candidates) != 1:
        return block("duplicate", "duplicate candidate ID")
    if proposal.op in ("edit", "type") and not candidate.editable:
        return block("blocked", "target is read-only")
    if proposal.op not in candidate.ops:
        return block("unsupported", f"op {proposal.op} not permitted on this candidate")
    return {"bound": {"op": proposal.op, "cid": proposal.cid}}


# ---------------------------------------------------------------------------
# Evaluation: Phase 4 exit comparison
# ---------------------------------------------------------------------------

def evaluate_policy(select_fn, episodes: Sequence[Episode]) -> dict:
    """Candidate recall, selection accuracy and synthetic form readback,
    coverage and false-action rate for one policy over the same episodes."""
    n = len(episodes)
    recall_hits = recall_total = 0
    sel_hits = sel_total = 0
    correct = verified = feasible = acted = false_actions = 0
    for ep in episodes:
        selected = select_fn(ep.observation)
        if ep.target_pair is not None:
            recall_total += 1
            present = any((c.parent, c.name) == ep.target_pair
                          for c in ep.observation.candidates if c.enabled and c.visible)
            recall_hits += int(present)
            if present and ep.target_cid is not None:
                sel_total += 1
                sel_hits += int(selected == "cid:" + ep.target_cid)
        correct += int(selected in ep.valid)
        if ep.target_cid is not None and ep.target_present:
            feasible += 1
            after, _ = form_transition(ep.observation, selected)
            verified += int(after == {ep.target_cid: "fixture-value"})
        if selected.startswith("cid:"):
            acted += 1
            false_actions += int(selected not in ep.valid)
    return {
        "episodes": n,
        "candidate_recall": round(recall_hits / max(1, recall_total), 4),
        "selection_given_presence": round(sel_hits / max(1, sel_total), 4),
        "decision_accuracy": round(correct / max(1, n), 4),
        "verified_success": round(verified / max(1, feasible), 4),
        "verified_feasible": feasible,
        "coverage": round(acted / max(1, n), 4),
        "false_action_rate": round(false_actions / max(1, n), 4),
        "false_action_rate_over_acted": round(false_actions / max(1, acted), 4),
        "acted": acted,
    }


def compare_trials(train_episodes: Sequence[Episode], cal_episodes: Sequence[Episode],
                   eval_episodes: Sequence[Episode], seed: int = 42,
                   epochs: int = 40, hidden: int = 16, log=None) -> dict:
    """Train trials A-C and compare them on the same eval episodes."""
    groups = [{ep.observation.foreground for ep in split}
              for split in (train_episodes, cal_episodes, eval_episodes)]
    if not all(groups) or any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Expected nonempty, app-disjoint train, calibration and evaluation splits")
    train_examples = examples_from(train_episodes)
    linear = train_ranker(train_examples, kind="linear", epochs=epochs, seed=seed, log=log)
    mlp = train_ranker(train_examples, kind="mlp", epochs=epochs, hidden=hidden, seed=seed, log=log)

    result = {"policies": {}, "artifacts": {}, "trial_c": {}}
    for name, model in (("B_linear", linear), ("B_mlp", mlp)):
        temperature = fit_temperature(model, cal_episodes)
        thresholds = fit_thresholds(model, cal_episodes, temperature=temperature)
        result["artifacts"][name] = {"temperature": temperature, "thresholds": thresholds}
        result["policies"][name] = evaluate_policy(
            lambda obs, m=model, t=temperature, th=thresholds: select_action(m, obs, t, th),
            eval_episodes)
        result["policies"][name + "_no_memory"] = evaluate_policy(
            lambda obs, m=model, t=temperature, th=thresholds: select_action(m, obs, t, th, memory=False),
            eval_episodes)

    mixed, stats = trial_c_mix(train_episodes, linear,
                               temperature=result["artifacts"]["B_linear"]["temperature"],
                               thresholds=result["artifacts"]["B_linear"]["thresholds"])
    # Refit from B on the mixed pool (clean + weighted corrections), keeping
    # the failure and clean pools separate in the stats.
    corrected = train_ranker(mixed, kind="linear", epochs=10, lr=0.02,
                             seed=seed + 1, initial=linear, log=log)
    temperature = fit_temperature(corrected, cal_episodes)
    thresholds = fit_thresholds(corrected, cal_episodes, temperature=temperature)
    result["trial_c"] = {"stats": stats, "temperature": temperature, "thresholds": thresholds}
    result["policies"]["C_corrected"] = evaluate_policy(
        lambda obs: select_action(corrected, obs, temperature, thresholds), eval_episodes)

    result["policies"]["A_rules"] = evaluate_policy(rules_select, eval_episodes)
    result["policies"]["A_rules_no_memory"] = evaluate_policy(
        lambda obs: rules_select(obs, memory=False), eval_episodes)
    result["models"] = {"B_linear": linear, "B_mlp": mlp, "C_corrected": corrected}
    return result


def save_comparison(report, challenge, dev, train_size, root):
    """Keep all candidates isolated from incumbent artifacts. Never deploy here."""
    from tempfile import mkdtemp
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    output = Path(mkdtemp(prefix="rank-comparison-", dir=root))
    stress = {"A_rules": evaluate_policy(rules_select, challenge)}
    for name, model in report["models"].items():
        cal = report["trial_c"] if name == "C_corrected" else report["artifacts"][name]
        def choose(obs, memory=True):
            return select_action(model, obs, cal["temperature"], cal["thresholds"], memory)
        stress[name] = evaluate_policy(choose, challenge)
        stress[name + "_no_memory"] = evaluate_policy(lambda obs: choose(obs, False), challenge)
        path = output / (name + ".json")
        export_artifact(model, path, cal["temperature"], cal["thresholds"],
                        meta={"trial": name, "train_episodes": train_size})
        for ep in [*dev, *challenge]:
            if replay(path, observation_to_json(ep.observation))["selected"] != choose(ep.observation):
                raise RuntimeError(f"Export replay mismatch for {name}")
    report["challenge"] = stress
    metrics = {k: v for k, v in report.items() if k != "models"}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
    return output


if __name__ == "__main__":
    train_eps = build_split(960, seed=101)
    cal_eps = build_split(240, seed=202, split="calibration")
    eval_eps = build_split(480, seed=303, split="dev")
    challenge = challenge_split()
    report = compare_trials(train_eps, cal_eps, eval_eps,
                            log=lambda e, l: print(f"epoch {e} loss {l:.4f}"))
    print("\nPhase 4 exit comparison (same eval episodes):")
    header = f"{'policy':24} {'recall':>7} {'sel|pres':>9} {'verified':>9} {'cover':>7} {'FAR':>7}"
    print(header)
    for name, metrics in report["policies"].items():
        print(f"{name:24} {metrics['candidate_recall']:7.3f} {metrics['selection_given_presence']:9.3f} "
              f"{metrics['verified_success']:9.3f} {metrics['coverage']:7.3f} {metrics['false_action_rate']:7.3f}")
    output = save_comparison(report, challenge, eval_eps, len(train_eps),
                             Path(__file__).resolve().parent / "output")
    print("Development paraphrases", json.dumps(report["challenge"], indent=2))
    print("Saved candidate artifacts and metrics to", output)
