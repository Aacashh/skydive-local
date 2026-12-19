"""Collection for desk training: expert demonstrations and sampled episodes.

Factored out of desk_train.py (06-refactor.md section 5).  Pure Python and
environment-agnostic: the environment factory and the action selector are
injected, so both loops are testable on CPU without torch or a model.  `play`
records the rollout-time log-prob of every sampled action so the update can
assert collection/update consistency over the same legal choices.
"""
from typing import NamedTuple, Optional

TASK_SCHEMA = "desk-turns/v1"


def action_schema(letters):
    """Action-space schema version, e.g. "desk-letters/10" for ten letters."""
    return f"desk-letters/{len(letters)}"


class Step(NamedTuple):
    """One collected decision.

    ``rollout_logp`` is the collection-time log-prob of the sampled action
    under the behavior policy (None when the view was not scored, e.g. greedy
    evaluation rollouts).
    """
    view: object
    action: int
    teacher: int
    reward: float
    rollout_logp: Optional[float] = None
    legal: Optional[tuple] = None


def demonstrations(rng, env_factory):
    """Endless stream of (view, expert_action) from expert-played episodes.

    `env_factory` maps a seed to a fresh environment; seeds are drawn from
    `rng` exactly as the original trainer did.
    """
    while True:
        env = env_factory(rng.randrange(2**31))
        while not env.outcome:
            action = env.expert()
            yield env.view(), action
            env.step(action)


def is_duplicate_episode(env):
    """True when the episode exercises duplicate-target ambiguity."""
    return getattr(env, "fault", "none") == "duplicate"


def is_decoy_browser_episode(env):
    """True when the pinned browser is delayed/absent while a decoy browser is visible."""
    return (getattr(env, "family", "") in ("browser", "mixed")
            and getattr(env, "fault", "none") in ("late", "blocked"))


def find_matching_seed(rng, env_factory, predicate, *, max_probes=256):
    """Sample genuine training seeds until ``predicate(env)`` holds."""
    last_seed = 0
    for _ in range(max_probes):
        seed = rng.randrange(2**31)
        last_seed = seed
        if predicate(env_factory(seed)):
            return seed
    return last_seed


def ambiguity_demonstrations(rng, env_factory, *, duplicate_ratio=0.35,
                             decoy_browser_ratio=0.10):
    """Targeted warm-up stream emphasizing duplicate ambiguity & safe handoffs.

    Every episode comes from genuine training-split seeds via ``env_factory``:
      * ``duplicate_ratio`` (default 35%) forces ``fault == "duplicate"``,
        exposing the full ``REFRESH (I) -> STOP (J)`` two-step ambiguity
        handoff across all non-cancel task families.
      * ``decoy_browser_ratio`` (default 10%) forces ``browser``/``mixed`` with
        ``late`` or ``blocked`` faults so ``"Loading..."`` on the pinned browser
        teaches ``REFRESH (I)`` rather than clicking the unpinned decoy browser.
      * Remaining episodes draw unrestricted training seeds.
    """
    if not (0.0 <= duplicate_ratio <= 1.0 and 0.0 <= decoy_browser_ratio <= 1.0
            and duplicate_ratio + decoy_browser_ratio <= 1.0):
        raise ValueError("Invalid curriculum ratios")
    while True:
        roll = rng.random()
        if roll < duplicate_ratio:
            seed = find_matching_seed(rng, env_factory, is_duplicate_episode)
        elif roll < duplicate_ratio + decoy_browser_ratio:
            seed = find_matching_seed(rng, env_factory, is_decoy_browser_episode)
        else:
            seed = rng.randrange(2**31)
        env = env_factory(seed)
        while not env.outcome:
            action = env.expert()
            yield env.view(), action
            env.step(action)


def make_curriculum_fresh_sampler(env_factory, *, duplicate_slots=1, decoy_slots=1):
    """Return ``fresh_sampler(rng, slot_idx)`` for online RL fresh episodes.

    Guarantees that each 8-episode RL update includes fresh duplicate-target
    ambiguity episodes and decoy-browser ``Loading...`` episodes alongside
    unrestricted training seeds.
    """
    def sampler(rng, slot_idx):
        if slot_idx < duplicate_slots:
            return find_matching_seed(rng, env_factory, is_duplicate_episode)
        if slot_idx < duplicate_slots + decoy_slots:
            predicate = (is_duplicate_episode if rng.random() < 0.5
                         else is_decoy_browser_episode)
            return find_matching_seed(rng, env_factory, predicate)
        return rng.randrange(2**31)
    return sampler


def play(envs, act, micro=8, sample=True, *, legal=None):
    """Run every env to completion, scoring views in micro-batches.

    `act(views, sample)` maps a batch of views to one (action, rollout_logp)
    pair per view.  Envs are serviced round-robin in micro-batches of at most
    `micro`, exactly like the original trainer's sampling loop.  Returns one
    path per env: a list of Step records in decision order.
    """
    paths = [[] for _ in envs]
    while True:
        active = [i for i, e in enumerate(envs) if not e.outcome]
        if not active:
            break
        for offset in range(0, len(active), micro):
            indices = active[offset:offset+micro]
            views = [envs[i].view() for i in indices]
            choices = act(views, sample)
            if len(choices) != len(indices):
                raise ValueError("act must return one choice per view")
            for i, view, choice in zip(indices, views, choices):
                env = envs[i]
                action, rollout_logp = choice
                teacher = env.expert()
                paths[i].append(Step(view, action, teacher,
                                     env.step(action), rollout_logp,
                                     tuple(legal) if legal is not None else None))
    return paths
