"""Objective math for desk training: returns, advantage, losses, consistency.

Factored out of desk_train.py (06-refactor.md section 5).  The pure-Python
reference implementations mirror the torch training losses exactly and need no
torch, so the math is testable on a CPU-only audit host; torch is imported
lazily inside the training-loss functions only.

Control constants (docs/strategy/04-training.md "Control details"): discount
gamma 0.96, advantage (G_t - moving_mean)/3, moving-mean decay 0.9, 0.25 expert
cross-entropy and a 0.01 entropy bonus in the reward stage.
"""
import math
from typing import NamedTuple, Optional

GAMMA = 0.96
ADVANTAGE_SCALE = 3.0
ADVANTAGE_SCALE_V1 = 1.5
POTENTIAL_WEIGHT_V1 = 0.5
TIME_PENALTY_V1 = 0.01
EXPERT_CE_WEIGHT = 0.25
ENTROPY_BONUS = 0.01
BASELINE_DECAY = 0.9
# Tolerance for the rollout-versus-update log-prob consistency check inside a
# training step.  Collection and update share one set of weights, so any
# divergence is numerical noise from different micro-batch compositions (bf16);
# the tolerance absorbs that noise while still catching legal-set, schema or
# view mix-ups, which shift log-probs by O(0.1) or more.  The pure-Python
# check_consistency defaults to a tight tolerance for deterministic tests.
CONSISTENCY_TOL = 0.25


class UpdateRow(NamedTuple):
    """One decision consumed by update().

    ``rollout_logp`` is the collection-time log-prob of the sampled action
    (None when the view was never scored, e.g. expert demonstrations), and
    ``behavior`` is the policy revision the row was collected under; rows from
    an older revision are stale and discarded before the update. ``weight``
    scales this row's contribution when per-episode loss averaging is active.
    """
    view: object
    action: int
    teacher: int
    advantage: float
    rollout_logp: Optional[float] = None
    behavior: int = 0
    legal: Optional[tuple] = None
    weight: float = 1.0


def reward_v1_steps(potentials, ticks, terminal_reward, *, gamma=GAMMA,
                    potential_weight=POTENTIAL_WEIGHT_V1,
                    time_weight=TIME_PENALTY_V1):
    """Potential-based Reward v1 per transition (04-training.md section 3).

    ``potentials`` has length T+1: ``[Phi(s_0), Phi(s_1), ..., Phi(terminal)]``
    with ``Phi in [0, 1]`` and ``Phi(terminal) == 0``. ``ticks`` holds the
    simulated elapsed ticks (1..5) for each of the T actions, and
    ``terminal_reward`` in ``{+1, -1, -2, -4}`` lands on the final transition.
    """
    potentials = [float(p) for p in potentials]
    ticks = [int(t) for t in ticks]
    if not ticks:
        return []
    if len(potentials) != len(ticks) + 1:
        raise ValueError("potentials must have length len(ticks) + 1")
    if any(not (0.0 <= p <= 1.0) for p in potentials):
        raise ValueError("Phi potentials must lie in [0, 1]")
    if potentials[-1] != 0.0:
        raise ValueError("Phi(terminal) must equal 0")
    if any(t < 0 for t in ticks):
        raise ValueError("elapsed ticks must be non-negative")
    n = len(ticks)
    rewards = []
    for i in range(n):
        term = float(terminal_reward) if i == n - 1 else 0.0
        shaping = potential_weight * (gamma * potentials[i + 1] - potentials[i])
        rewards.append(term + shaping - time_weight * ticks[i])
    return rewards


def discount_returns(rewards, gamma=GAMMA):
    """Reward-to-go G_t for every step, in path order."""
    totals = [0.0]*len(rewards)
    total = 0.0
    for t in range(len(rewards)-1, -1, -1):
        total = rewards[t] + gamma*total
        totals[t] = total
    return totals


def advantage_rows(path, baseline, behavior=0, gamma=GAMMA, scale=ADVANTAGE_SCALE,
                   *, rewards_override=None, per_episode=False):
    """Update rows for one sampled episode, in the trainer's original order.

    `path` holds (view, action, teacher, reward[, rollout_logp]) tuples (a
    desk_collect.Step works).  Rows are emitted walking the path in REVERSE
    (last decision first), each with advantage (G_t - baseline)/scale, exactly
    as the original trainer did.  When ``rewards_override`` is supplied, those
    per-step rewards replace ``entry[3]`` (e.g. Reward v1 from desk_score).
    When ``per_episode`` is True, each row gets ``weight = 1 / len(path)`` so
    short ambiguity episodes and multi-step drafts contribute equal weight.
    Returns (rows, totals): `totals` are the per-step returns in the same
    reverse order, consumed by the moving-mean baseline update.
    """
    if rewards_override is not None and len(rewards_override) != len(path):
        raise ValueError("rewards_override length must match path length")
    row_weight = (1.0 / len(path)) if (per_episode and len(path) > 0) else 1.0
    rows, totals = [], []
    total = 0.0
    for idx, entry in enumerate(reversed(path)):
        view, action, teacher, reward = entry[:4]
        if rewards_override is not None:
            reward = float(rewards_override[len(path) - 1 - idx])
        rollout_logp = entry[4] if len(entry) > 4 else None
        total = reward + gamma*total
        rows.append(UpdateRow(view, action, teacher,
                              (total-baseline)/scale, rollout_logp, behavior,
                              getattr(entry, "legal", None), row_weight))
        totals.append(total)
    return rows, totals


class MovingMean:
    """0.9-decay moving-mean baseline over collected returns."""

    def __init__(self, decay=BASELINE_DECAY, value=0.0):
        self.decay = decay
        self.value = value

    def update(self, totals):
        """baseline = decay*baseline + (1-decay)*mean(totals); returns the new value."""
        if not totals:
            raise ValueError("cannot update a baseline from zero returns")
        self.value = self.decay*self.value + (1.0-self.decay)*sum(totals)/len(totals)
        return self.value


def partition_fresh(rows, behavior):
    """Split update rows into (fresh, stale) by behavior revision.

    Stale rows were collected under an older policy revision and are discarded
    rather than trained on (04-training.md: "Store the old log probability and
    policy revision. Discard stale samples.").
    """
    fresh = [r for r in rows if r.behavior == behavior]
    stale = [r for r in rows if r.behavior != behavior]
    return fresh, stale


def legal_indices(n, legal=None):
    """Indices of the legal choices; None means all n choices are legal."""
    if legal is None:
        return list(range(n))
    if len(legal) != n:
        raise ValueError("legal mask width does not match the choice count")
    indices = [i for i, ok in enumerate(legal) if ok]
    if not indices:
        raise ValueError("no legal choices")
    return indices


def log_softmax_row(logits, legal=None):
    """Log-probabilities normalized over exactly the legal choices.

    Illegal choices get -inf (zero probability).  Numerically stable for large
    logit magnitudes.
    """
    indices = legal_indices(len(logits), legal)
    top = max(logits[i] for i in indices)
    log_z = top + math.log(sum(math.exp(logits[i]-top) for i in indices))
    legal_set = set(indices)
    return [logits[i]-log_z if i in legal_set else -math.inf
            for i in range(len(logits))]


def normalized_probs(logits, legal=None):
    """Softmax normalized over exactly the legal choices (sums to 1 over them)."""
    return [math.exp(x) for x in log_softmax_row(logits, legal)]


def selected_logp(logits, action, legal=None):
    """Log-probability of `action` under the legal-choice normalization.

    Raises ValueError when the action is not a legal choice.
    """
    indices = legal_indices(len(logits), legal)
    if action not in set(indices):
        raise ValueError(f"action {action} is not a legal choice")
    return log_softmax_row(logits, legal)[action]


def check_consistency(rollout_logp, update_logits, action, *,
                      rollout_legal=None, update_legal=None, tol=1e-6):
    """Assert collection-time and update-time probabilities agree.

    The stored rollout log-prob of the sampled action must match the
    update-time recomputation within `tol`, and both distributions must
    normalize over the SAME legal choices.  Raises ValueError on a legal-set
    mismatch, a non-normalizing update distribution, or a stale sample.
    Returns the update-time selected log-prob.
    """
    rollout_idx = legal_indices(len(update_logits), rollout_legal)
    update_idx = legal_indices(len(update_logits), update_legal)
    if rollout_idx != update_idx:
        raise ValueError("rollout and update normalize over different legal choices")
    probs = normalized_probs(update_logits, update_legal)
    if abs(sum(probs[i] for i in update_idx) - 1.0) > tol:
        raise ValueError("update probabilities do not normalize over the legal choices")
    update_selected = selected_logp(update_logits, action, update_legal)
    if abs(update_selected - rollout_logp) > tol:
        raise ValueError(f"stale sample: rollout logp {rollout_logp} "
                         f"!= update logp {update_selected}")
    return update_selected


def cross_entropy_row(logits, teachers, legal=None):
    """-log of the probability mass summed over the expert set.

    `teachers` is the set of equally valid expert actions; a single teacher
    reduces to standard cross-entropy (04-training.md trial B: "summing
    probability over equally valid actions").
    """
    teachers = tuple(teachers)
    if not teachers:
        raise ValueError("empty expert set")
    indices = set(legal_indices(len(logits), legal))
    for teacher in teachers:
        if teacher not in indices:
            raise ValueError(f"expert action {teacher} is not a legal choice")
    logp = log_softmax_row(logits, legal)
    mass = sum(math.exp(logp[t]) for t in teachers)
    if mass <= 0.0:
        raise ValueError("expert set has zero probability mass")
    return -math.log(mass)


def entropy_row(logits, legal=None):
    """Entropy of the legal-choice distribution."""
    return -sum(math.exp(x)*x for x in log_softmax_row(logits, legal)
                if x > -math.inf)


def reference_row_losses(rows_logits, rows, stage, legal=None):
    """Pure-Python mirror of the torch update loss, one loss per row.

    warm:   cross-entropy toward the expert set.
    reward: -0.01*entropy - selected_logp*advantage + 0.25*cross_entropy.
    """
    if len(rows_logits) != len(rows):
        raise ValueError("one logit row per update row is required")
    losses = []
    for logits, row in zip(rows_logits, rows):
        ce = cross_entropy_row(logits, (row.teacher,), legal)
        if stage == "reward":
            selected = selected_logp(logits, row.action, legal)
            losses.append(-ENTROPY_BONUS*entropy_row(logits, legal)
                          - selected*row.advantage + EXPERT_CE_WEIGHT*ce)
        else:
            losses.append(ce)
    return losses


def torch_row_losses(logits, rows, stage, device, legal=None):
    """Torch mirror of reference_row_losses for the actual optimizer update.

    `logits` is an (n, choices) tensor and `rows` the matching UpdateRow list.
    Returns (losses, info): the per-row loss tensor, and for the reward stage
    an info dict with the log-probabilities and selected log-probs used by the
    consistency check.  With legal=None this reproduces the original trainer's
    computation exactly.  torch is imported lazily.
    """
    import torch
    import torch.nn.functional as F
    teachers = torch.tensor([r.teacher for r in rows], device=device)
    actions = torch.tensor([r.action for r in rows], device=device)
    if legal is None:
        ce = F.cross_entropy(logits, teachers, reduction="none")
        if stage != "reward":
            return ce, {}
        logp = F.log_softmax(logits, dim=-1)
    else:
        mask = torch.tensor(list(legal), dtype=torch.bool, device=logits.device)
        if not bool(mask.any()):
            raise ValueError("no legal choices")
        mask_list = list(legal)
        for row in rows:
            if not mask_list[row.teacher] or not mask_list[row.action]:
                raise ValueError("update row references an illegal choice")
        logp = F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        ce = -logp.gather(1, teachers[:, None]).flatten()
        if stage != "reward":
            return ce, {}
    selected = logp.gather(1, actions[:, None]).flatten()
    advantages = torch.tensor([r.advantage for r in rows], device=device)
    if legal is None:
        entropy = -(logp.exp()*logp).sum(-1)
    else:
        safe = torch.where(mask, logp, torch.zeros_like(logp))
        entropy = -(logp.exp()*safe).sum(-1)
    losses = -ENTROPY_BONUS*entropy - selected*advantages + EXPERT_CE_WEIGHT*ce
    return losses, {"logp": logp, "selected": selected}


def assert_consistency(selected, rows, logp=None, legal=None, tol=CONSISTENCY_TOL):
    """Assert update-time log-probs match the stored rollout values.

    `selected` is the (n,) tensor of update-time selected log-probs and `rows`
    carry the collection-time values; rows without a rollout log-prob (expert
    demonstrations) are skipped.  When `logp` is given, also asserts the
    distribution normalizes to 1 over exactly the legal choices.  Raises
    ValueError on divergence beyond `tol` (a stale or inconsistent sample).
    Returns (checked, max_divergence) for the metrics log.
    """
    import torch
    checked, worst = 0, 0.0
    mask_key = tuple(legal) if legal is not None else None
    for value, row in zip(selected.tolist(), rows, strict=True):
        if row.rollout_logp is None:
            continue
        if row.legal != mask_key:
            raise ValueError("rollout and update legal choices differ")
        if not math.isfinite(value) or not math.isfinite(row.rollout_logp):
            raise ValueError("nonfinite action log probability")
        divergence = abs(value - row.rollout_logp)
        worst = max(worst, divergence)
        if divergence > tol:
            raise ValueError(f"stale sample: rollout logp {row.rollout_logp} "
                             f"!= update logp {value}")
        checked += 1
    if logp is not None:
        probs = logp.exp()
        if legal is not None:
            mask = torch.tensor(list(legal), dtype=torch.bool, device=probs.device)
            probs = probs*mask
        sums = probs.sum(-1)
        if not torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
            raise ValueError("update probabilities do not normalize over the legal choices")
    return checked, worst
