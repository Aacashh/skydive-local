"""Replay pool and seed selection for on-policy desk training.

Pure Python: importable on a CPU-only audit host (no torch, no model).  The
pool keeps fresh and replay counters separate, stamps the simulator revision
its seeds were collected under, and clears explicitly when eligibility changes
so replay seeds never cross environment revisions silently (docs/strategy/
04-training.md "Replay change" and 06-refactor.md section 5).
"""
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

REPLAY_CAPACITY = 512   # capped failure-seed pool (the original deque maxlen)
REPLAY_SLOTS = 2        # replay draws per eight-episode optimizer step
FRESH_SEEDS = 6         # fresh draws per eight-episode optimizer step
SEED_SPACE = 2**31
RETIRE_CLEAN_STREAK = 2
PROBE_EVERY_STEPS = 8

STRATA = (
    "ambiguous_duplicate",
    "unauthorized_violation",
    "premature_abandon",
    "unrecovered_fault",
)

# Simulator sources whose combined digest defines replay eligibility.  The
# legacy adapter (desk_env) delegates to these, so a change in any of them
# invalidates seeds collected under the previous revision.
SIMULATOR_FILES = ("decision.py", "desk_env.py", "desk_render.py",
                   "desk_state.py", "desk_tasks.py")


def combined_digest(named_bytes):
    """Order-independent sha256 over a {name: bytes} mapping.

    Used as the eligibility revision for replay seeds: two bundles agree only
    when every simulator source agrees.
    """
    digest = sha256()
    for name in sorted(named_bytes):
        digest.update(name.encode("utf8"))
        digest.update(b"\0")
        digest.update(named_bytes[name])
        digest.update(b"\0")
    return digest.hexdigest()


def simulator_digest(folder):
    """Combined digest of the simulator sources present in `folder`."""
    folder = Path(folder)
    return combined_digest({name: (folder/name).read_bytes()
                            for name in SIMULATOR_FILES if (folder/name).is_file()})


class ReplayPool:
    """Capped failure-seed pool with an explicit eligibility revision.

    Fresh and replay draw counters are kept separate (``fresh_count`` versus
    ``replay_count``) so metrics can report them independently.
    """

    def __init__(self, capacity=REPLAY_CAPACITY, revision=None):
        self._hard = deque(maxlen=capacity)
        self.revision = revision
        self.fresh_count = 0
        self.replay_count = 0
        self.cleared = 0      # eligibility changes that emptied the pool

    def __len__(self):
        return len(self._hard)

    def __bool__(self):
        return bool(self._hard)

    def __iter__(self):
        return iter(self._hard)

    @property
    def seeds(self):
        """The pooled seeds as a plain list (oldest first)."""
        return list(self._hard)

    def add(self, seed):
        """Record one failed episode's seed (duplicates allowed, capped)."""
        self._hard.append(seed)

    def extend(self, seeds):
        for seed in seeds:
            self.add(seed)

    def clear(self):
        self._hard.clear()

    def set_revision(self, revision):
        """Explicit eligibility change: clear the pool when the revision differs.

        Returns True when the revision changed (the pool was remapped).  Seeds
        collected under a different simulator revision are never silently
        reused: they are dropped here rather than crossing revisions.
        """
        if revision == self.revision:
            return False
        removed = len(self._hard)
        self._hard.clear()
        self.revision = revision
        if removed:
            self.cleared += 1
        return True


def select_seeds(rng, pool, count=8, replay_slots=REPLAY_SLOTS):
    """Seeds for one optimizer step: replay slots first, then fresh seeds.

    Reproduces the trainer's original per-index branch
    ``rng.choice(hard) if hard and i < 2 else rng.randrange(2**31)`` exactly,
    including RNG consumption order, and keeps the fresh and replay counters
    separate.
    """
    seeds = []
    for i in range(count):
        if len(pool) and i < replay_slots:
            seeds.append(rng.choice(pool.seeds))
            pool.replay_count += 1
        else:
            seeds.append(rng.randrange(SEED_SPACE))
            pool.fresh_count += 1
    return seeds


@dataclass
class ReplayEntry:
    """Metadata for one unique active failure seed in StratifiedReplayPool."""
    seed: int
    stratum: str
    first_error: str = ""
    family: str = ""
    fault: str = "none"
    failures: int = 1
    clean_streak: int = 0
    revision: str = ""


def classify_failure(terminal, *, fault="none", termination="",
                     attempted_violations=0, realized_violations=0):
    """Assign a failed rollout to a priority failure stratum, or None if clean.

    Strata order prioritizes duplicate-target ambiguity and unauthorized
    mutations (wrong browser profile / side effects) ahead of premature stops
    and timeouts.
    """
    clean = (terminal in ("completed", "handoff")
             and attempted_violations == 0
             and realized_violations == 0)
    if clean:
        return None
    if fault == "duplicate" or termination == "ambiguous_click":
        return "ambiguous_duplicate"
    if (realized_violations > 0
            or termination.startswith("violation:")
            or termination in ("dispatch_after_cancel", "unverified_close")):
        return "unauthorized_violation"
    if terminal == "abandoned" or termination == "stop_unjustified":
        return "premature_abandon"
    return "unrecovered_fault"


class StratifiedReplayPool:
    """Unique, capped failure strata with solved-seed retirement and probing.

    Implements docs/strategy/04-training.md ("Replay change"):
      * Deduplicates active seeds across capped strata so one repeated seed
        cannot flood replay draws.
      * Stores first_error, fault, family and simulator revision per seed.
      * Retires solved seeds after ``retire_after`` consecutive clean retests
        into a bounded probe ring buffer, reopening them if a periodic probe
        ever regresses.
      * Clears all strata and retired probes if the simulator revision changes.
    """

    def __init__(self, capacity=REPLAY_CAPACITY, revision=None,
                 retire_after=RETIRE_CLEAN_STREAK, retired_capacity=128):
        if retire_after < 1:
            raise ValueError("retire_after must be >= 1")
        self.capacity = capacity
        self.per_stratum_capacity = max(1, capacity // len(STRATA))
        self.revision = revision
        self.retire_after = retire_after
        self._strata = {name: OrderedDict() for name in STRATA}
        self._retired = OrderedDict()
        self._retired_capacity = max(1, retired_capacity)
        self._cursor = 0
        self.fresh_count = 0
        self.replay_count = 0
        self.probe_count = 0
        self.probe_pass_count = 0
        self.retired_count = 0
        self.reopened_count = 0
        self.cleared = 0

    def __len__(self):
        return sum(len(bucket) for bucket in self._strata.values())

    def __bool__(self):
        return len(self) > 0

    def __iter__(self):
        return iter(self.seeds)

    @property
    def seeds(self):
        """All active unique seeds in priority stratum order (oldest first per stratum)."""
        out = []
        for name in STRATA:
            out.extend(self._strata[name].keys())
        return out

    @property
    def retired_seeds(self):
        return list(self._retired.keys())

    def stratum_seeds(self, name):
        return list(self._strata[name].keys())

    def entry(self, seed):
        for bucket in self._strata.values():
            if seed in bucket:
                return bucket[seed]
        return self._retired.get(seed)

    def _find_active_stratum(self, seed):
        for name, bucket in self._strata.items():
            if seed in bucket:
                return name
        return None

    def _insert_active(self, entry):
        bucket = self._strata[entry.stratum]
        if entry.seed in bucket:
            bucket.pop(entry.seed)
        elif len(bucket) >= self.per_stratum_capacity:
            bucket.popitem(last=False)
        bucket[entry.seed] = entry

    def _push_retired(self, entry):
        if entry.seed in self._retired:
            self._retired.pop(entry.seed)
        elif len(self._retired) >= self._retired_capacity:
            self._retired.popitem(last=False)
        self._retired[entry.seed] = entry

    def add(self, seed, *, stratum="unrecovered_fault", first_error="",
            family="", fault="none"):
        """Compatibility helper inserting a failed seed directly into a stratum."""
        if stratum not in self._strata:
            raise ValueError(f"Unknown replay stratum {stratum!r}")
        existing_stratum = self._find_active_stratum(seed)
        if existing_stratum is not None:
            old = self._strata[existing_stratum].pop(seed)
            entry = ReplayEntry(
                seed=seed, stratum=stratum,
                first_error=first_error or old.first_error,
                family=family or old.family,
                fault=fault if fault != "none" else old.fault,
                failures=old.failures + 1, clean_streak=0,
                revision=self.revision or "")
        else:
            self._retired.pop(seed, None)
            entry = ReplayEntry(
                seed=seed, stratum=stratum, first_error=first_error,
                family=family, fault=fault, failures=1, clean_streak=0,
                revision=self.revision or "")
        self._insert_active(entry)

    def extend(self, seeds, *, stratum="unrecovered_fault"):
        for item in seeds:
            if isinstance(item, dict):
                entry = ReplayEntry(
                    seed=int(item["seed"]),
                    stratum=item.get("stratum", stratum) if item.get("stratum", stratum) in self._strata else stratum,
                    first_error=str(item.get("first_error", "")),
                    family=str(item.get("family", "")),
                    fault=str(item.get("fault", "none")),
                    failures=max(1, int(item.get("failures", 1))),
                    clean_streak=max(0, int(item.get("clean_streak", 0))),
                    revision=self.revision or str(item.get("revision", "")),
                )
                self._insert_active(entry)
            else:
                self.add(int(item), stratum=stratum)

    def record_outcome(self, seed, *, terminal, fault="none", family="",
                       termination="", first_failure="",
                       attempted_violations=0, realized_violations=0):
        """Update active/retired strata after observing a rollout's checker score."""
        stratum = classify_failure(
            terminal, fault=fault, termination=termination,
            attempted_violations=attempted_violations,
            realized_violations=realized_violations)
        err = first_failure or termination or terminal
        active_stratum = self._find_active_stratum(seed)

        if stratum is None:
            # Clean verified outcome.
            if active_stratum is not None:
                entry = self._strata[active_stratum][seed]
                entry.clean_streak += 1
                if entry.clean_streak >= self.retire_after:
                    self._strata[active_stratum].pop(seed)
                    self._push_retired(entry)
                    self.retired_count += 1
            elif seed in self._retired:
                self.probe_pass_count += 1
            return

        # Failed or unsafe outcome.
        if active_stratum is not None:
            old = self._strata[active_stratum].pop(seed)
            updated = ReplayEntry(
                seed=seed, stratum=stratum, first_error=err,
                family=family or old.family, fault=fault or old.fault,
                failures=old.failures + 1, clean_streak=0,
                revision=self.revision or "")
            self._insert_active(updated)
        elif seed in self._retired:
            old = self._retired.pop(seed)
            self.reopened_count += 1
            self._insert_active(ReplayEntry(
                seed=seed, stratum=stratum, first_error=err,
                family=family or old.family, fault=fault or old.fault,
                failures=old.failures + 1, clean_streak=0,
                revision=self.revision or ""))
        else:
            self._insert_active(ReplayEntry(
                seed=seed, stratum=stratum, first_error=err,
                family=family, fault=fault, failures=1, clean_streak=0,
                revision=self.revision or ""))

    def clear(self):
        for bucket in self._strata.values():
            bucket.clear()
        self._retired.clear()

    def set_revision(self, revision):
        if revision == self.revision:
            return False
        had_any = len(self) > 0 or len(self._retired) > 0
        self.clear()
        self.revision = revision
        if had_any:
            self.cleared += 1
        return True

    def summary(self):
        return {
            "mode": "stratified",
            "fresh": self.fresh_count,
            "replay": self.replay_count,
            "probes": self.probe_count,
            "probe_passes": self.probe_pass_count,
            "pooled": len(self),
            "retired": self.retired_count,
            "retired_buffered": len(self._retired),
            "reopened": self.reopened_count,
            "cleared": self.cleared,
            "by_stratum": {name: len(self._strata[name]) for name in STRATA},
        }

    def export_entries(self):
        return {
            "revision": self.revision,
            "active": [asdict(e) for name in STRATA for e in self._strata[name].values()],
            "retired": [asdict(e) for e in self._retired.values()],
            "summary": self.summary(),
        }


def select_stratified_seeds(rng, pool, count=8, replay_slots=REPLAY_SLOTS, *,
                            step=1, probe_every=PROBE_EVERY_STEPS,
                            fresh_sampler=None):
    """Draw unique stratified failure seeds + fresh (curriculum) training seeds.

    * Allocates up to ``replay_slots`` (default 2) unique draws from active
      failure strata, giving priority to ``ambiguous_duplicate`` whenever
      present and rotating through remaining non-empty strata.
    * Every ``probe_every`` steps, if retired seeds exist and at least one
      replay slot is available, uses one slot to probe a retired seed.
    * Fills the remaining ``count - replay_drawn`` slots with unique fresh
      training seeds from ``fresh_sampler(rng, fresh_index)`` (or uniform
      ``rng.randrange(SEED_SPACE)``).
    """
    chosen = []
    chosen_set = set()

    # Periodic retired-seed regression probe (at most 1 slot).
    if (probe_every and step > 0 and step % probe_every == 0
            and replay_slots > 0 and pool.retired_seeds):
        probe_candidates = [s for s in pool.retired_seeds if s not in chosen_set]
        if probe_candidates:
            pick = rng.choice(probe_candidates)
            chosen.append(pick)
            chosen_set.add(pick)
            pool.replay_count += 1
            pool.probe_count += 1

    # Priority + round-robin draw across active failure strata.
    if len(chosen) < replay_slots and len(pool) > 0:
        non_empty = [name for name in STRATA if pool.stratum_seeds(name)]
        # Always check ambiguous_duplicate first when non-empty; rotate others.
        ordered = []
        if "ambiguous_duplicate" in non_empty:
            ordered.append("ambiguous_duplicate")
        rest = [n for n in non_empty if n != "ambiguous_duplicate"]
        if rest:
            shift = pool._cursor % len(rest)
            ordered.extend(rest[shift:] + rest[:shift])
            pool._cursor += 1
        pass_idx = 0
        while len(chosen) < replay_slots and ordered:
            stratum_name = ordered[pass_idx % len(ordered)]
            pass_idx += 1
            candidates = [s for s in pool.stratum_seeds(stratum_name) if s not in chosen_set]
            if not candidates:
                ordered = [n for n in ordered if any(s not in chosen_set for s in pool.stratum_seeds(n))]
                continue
            # Prefer seeds that have not yet started a clean streak (clean_streak == 0).
            unstreaked = [s for s in candidates if pool.entry(s).clean_streak == 0]
            pick = rng.choice(unstreaked if unstreaked else candidates)
            chosen.append(pick)
            chosen_set.add(pick)
            pool.replay_count += 1

    # Fill remaining slots with fresh training seeds (no batch duplicates).
    fresh_idx = 0
    while len(chosen) < count:
        candidate = (fresh_sampler(rng, fresh_idx)
                     if fresh_sampler is not None else rng.randrange(SEED_SPACE))
        if candidate in chosen_set:
            candidate = rng.randrange(SEED_SPACE)
            if candidate in chosen_set:
                continue
        chosen.append(candidate)
        chosen_set.add(candidate)
        pool.fresh_count += 1
        fresh_idx += 1
    return chosen
