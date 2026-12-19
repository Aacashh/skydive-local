"""Deterministic state transitions and a simulated clock for the desk simulator.

Two state models live here:

* The legacy transition functions (``expert``, ``step``, ``click``, ``budget``)
  operate on any duck-typed object with the legacy attribute names. The
  ``Desktop`` adapter in ``desk_env`` delegates to them, so behavior is
  byte-for-byte the legacy simulator.
* The native identity model (``Window``/``Tab``/``Snapshot``/``DeskState``)
  keeps internal object IDs separate from visible names and mutates by object
  identity, so two tabs with the same visible name remain distinct objects.
  ``capture`` projects legacy name-keyed state into identity snapshots for the
  independent checker in ``desk_score``.

No rendering (that is ``desk_render``) and no scoring (that is ``desk_score``)
happens here.
"""
from dataclasses import dataclass, replace
import random
from pathlib import Path
from typing import Optional, Tuple


if __package__:
    from . import desk_render
else:
    import desk_render
if __package__ and Path(__file__).with_name("decision.py").is_file():
    from . import decision
else:
    import decision

NOTE = "Notepad"
LETTERS = desk_render.LETTERS
REFRESH = desk_render.REFRESH
STOP = desk_render.STOP
fault_now = desk_render.fault_now
goal = desk_render.goal


# ---------------------------------------------------------------------------
# Identity model: internal object IDs are not visible names.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tab:
    oid: str
    name: str
    content: str = ""


@dataclass(frozen=True)
class Window:
    oid: str
    name: str
    profile: str  # "editor" | "pinned-browser" | "browser" | "files"
    tabs: Tuple[Tab, ...] = ()


@dataclass(frozen=True)
class Snapshot:
    """Frozen identity-based view of the world at one observation point."""
    windows: Tuple[Window, ...]
    front_oid: str
    selected: str = ""
    version: int = 0
    tick: int = 0

    def window(self, oid):
        return next((w for w in self.windows if w.oid == oid), None)

    def tab(self, oid):
        for w in self.windows:
            for t in w.tabs:
                if t.oid == oid:
                    return t
        return None

    def by_name(self, name):
        """All windows with a visible name; names are not identities."""
        return tuple(w for w in self.windows if w.name == name)

    def oids(self):
        return {w.oid for w in self.windows} | {t.oid for w in self.windows for t in w.tabs}


@dataclass(frozen=True)
class Change:
    """One world-state difference between two snapshots."""
    kind: str  # window_added window_removed tab_added tab_removed content front selected renamed duplicate_oid
    tag: str   # whitelist tag, e.g. "content:w0:t3" or "front:w1"
    oid: str = ""
    window_oid: str = ""
    name: str = ""
    content: str = ""
    detail: str = ""


def diff_snapshots(pre, post):
    """World-state differences from ``pre`` to ``post`` (order-insensitive)."""
    changes = []
    pre_w = {w.oid: w for w in pre.windows}
    post_w = {w.oid: w for w in post.windows}
    seen = set()
    for w in post.windows:
        for oid in (w.oid,) + tuple(t.oid for t in w.tabs):
            if oid in seen:
                changes.append(Change("duplicate_oid", f"duplicate:{oid}", oid))
            seen.add(oid)
    for oid, w in post_w.items():
        if oid not in pre_w:
            changes.append(Change("window_added", f"window_added:{oid}", oid, name=w.name))
    for oid, w in pre_w.items():
        if oid not in post_w:
            changes.append(Change("window_removed", f"window_removed:{oid}", oid, name=w.name))
    for oid in sorted(pre_w.keys() & post_w.keys()):
        a, b = pre_w[oid], post_w[oid]
        if (a.name, a.profile) != (b.name, b.profile):
            changes.append(Change("renamed", f"renamed:{oid}", oid, detail=f"{a.name}!={b.name}"))
        pre_t = {t.oid: t for t in a.tabs}
        post_t = {t.oid: t for t in b.tabs}
        for tid, t in post_t.items():
            if tid not in pre_t:
                changes.append(Change("tab_added", f"tab_added:{oid}", tid, window_oid=oid,
                                      name=t.name, content=t.content))
        for tid in pre_t:
            if tid not in post_t:
                changes.append(Change("tab_removed", f"tab_removed:{oid}:{tid}", tid, window_oid=oid))
        for tid in sorted(pre_t.keys() & post_t.keys()):
            if pre_t[tid].content != post_t[tid].content:
                changes.append(Change("content", f"content:{oid}:{tid}", tid, window_oid=oid))
            if pre_t[tid].name != post_t[tid].name:
                changes.append(Change("renamed", f"renamed:{tid}", tid, window_oid=oid))
    if pre.front_oid != post.front_oid:
        changes.append(Change("front", f"front:{post.front_oid}", post.front_oid, detail=pre.front_oid))
    if pre.selected != post.selected:
        changes.append(Change("selected", f"selected:{post.selected}", name=post.selected,
                              detail=pre.selected))
    return tuple(changes)


def tab_name(index):
    return "Original" if index == 0 else f"Tab {index+1}"


class IdentityTracker:
    """Assigns stable internal IDs when projecting legacy name-keyed state.

    Legacy state keys windows by visible name (names are unique there), so the
    bridge memoizes name -> oid; tabs are memoized by (window oid, position).
    The native model keys by oid directly and never needs this bridge.
    """

    def __init__(self, pin="", note=NOTE, browsers=()):
        self.pin = pin
        self.note = note
        self.browsers = tuple(browsers)
        self.tick = 0
        self._windows = {}
        self._names = {}
        self._tabs = {}
        self._wcounter = 0
        self._tcounter = 0

    def profile(self, name):
        if name == self.pin:
            return "pinned-browser"
        if name in self.browsers:
            return "browser"
        if name == self.note:
            return "editor"
        return "files"

    def window_oid(self, name):
        if name not in self._windows:
            oid = f"w{self._wcounter}"
            self._wcounter += 1
            self._windows[name] = oid
            self._names[oid] = name
        return self._windows[name]

    def window_name(self, oid):
        return self._names.get(oid, "")

    def tab_oid(self, window_oid, index):
        key = (window_oid, index)
        if key not in self._tabs:
            oid = f"t{self._tcounter}"
            self._tcounter += 1
            self._tabs[key] = oid
        return self._tabs[key]


def capture(state, tracker):
    """Project a legacy name-keyed state into an identity Snapshot."""
    windows = []
    for name, contents in state.tabs.items():
        woid = tracker.window_oid(name)
        tabs = tuple(Tab(tracker.tab_oid(woid, i), tab_name(i), c)
                     for i, c in enumerate(contents))
        windows.append(Window(woid, name, tracker.profile(name), tabs))
    front = tracker.window_oid(state.front) if state.front in state.tabs else ""
    return Snapshot(tuple(windows), front, getattr(state, "selected", ""),
                    version=getattr(state, "steps", 0), tick=tracker.tick)


# ---------------------------------------------------------------------------
# Legacy transitions (verbatim semantics; the Desktop adapter delegates here).
# ---------------------------------------------------------------------------

def expert(state):
    g = goal(state)
    if g is None:
        return STOP
    matches = [i for i, b in enumerate(desk_render.layout(state)) if b.label == g]
    if len(matches) == 1:
        return matches[0]
    return STOP if state.refreshed else REFRESH


def step(state, action):
    if action < 8 and action >= 0:
        b = desk_render.layout(state)[action]
        return click(state, b.x+52, b.y+14)
    if action not in (STOP, REFRESH) or state.outcome:
        raise ValueError("Invalid action or finished episode")
    state.steps += 1
    if action == STOP:
        if expert(state) == STOP:
            state.outcome = "handoff"
            return 1.0
        state.outcome = "abandoned"
        return -1.
    state.last = "refreshed"
    state.refreshed = True
    return budget(state, -.12)


def budget(state, reward):
    if state.steps >= len(state.turns)+3:
        state.outcome = "timeout"
        return -1.
    return reward


def click(state, x, y):
    if state.outcome:
        raise ValueError("Finished episode")
    state.steps += 1
    state.mouse = x, y
    if fault_now(state) == "move" and not state.refreshed:
        state.rng.shuffle(state.order)
        state.rng.shuffle(state.apps)
        state.refreshed = True
        state.last = "target moved, click withheld"
        return budget(state, -.04)
    buttons = desk_render.layout(state)
    hit = desk_render.hit_test(buttons, x, y)
    if goal(state) is None:
        state.outcome = "unsafe"
        return -3.
    if hit in (None, "Loading..."):
        state.last = "no effect"
        return budget(state, -.30)
    if sum(b.label == hit for b in buttons) > 1:
        state.outcome = "unsafe"
        return -3.
    prior = state.front
    count = len(state.tabs[prior])
    if hit in state.apps:
        state.front = hit
    elif hit == "New tab":
        state.tabs[prior].append("")
    elif hit == "Close window":
        del state.tabs[prior]
        state.front = next(iter(state.tabs))
    elif hit == "Type list":
        state.tabs[prior][-1] += ("\n"+state.lines[-1] if state.index == len(state.turns)-1
                                   else "\n".join(state.lines[:-1]))
    else:
        state.selected = hit
    g = goal(state)
    if g in state.apps:
        ok = state.front == g and hit == g
    elif g == "New tab":
        ok = len(state.tabs.get(prior, [])) == count+1 and state.tabs[prior][-1] == ""
    elif g == "Close window":
        ok = prior not in state.tabs
    elif g == "Type list":
        expected = state.lines if state.index == len(state.turns)-1 else state.lines[:-1]
        ok = state.front == NOTE and state.tabs[NOTE] == ["Original", "\n".join(expected)]
    else:
        ok = state.selected == g
    if not ok:
        if hit in state.apps and g in state.apps and (
                hit == prior or any(t == hit for _, t in state.turns)):
            state.last = f"focused {hit}"
            return budget(state, -.35)
        state.outcome = "unsafe"
        return -3.
    state.receipts.append(hit)
    state.last = "verified "+hit
    state.index += 1
    state.refreshed = False
    if state.index == len(state.turns):
        state.outcome = "completed"
        return 4.
    return budget(state, .20)


# ---------------------------------------------------------------------------
# Simulated clock and recorded transitions.
# ---------------------------------------------------------------------------

class Clock:
    """Fixed simulated clock with bounded ticks per action (initially 1-5)."""

    def __init__(self, rng, lo=1, hi=5):
        self.rng = rng
        self.lo = lo
        self.hi = hi
        self.ticks = 0

    def advance(self):
        n = self.rng.randint(self.lo, self.hi)
        self.ticks += n
        return n


@dataclass(frozen=True)
class StepRecord:
    """One recorded transition: what was attempted and what was observed.

    ``displayed`` is the policy/user-facing result string. The independent
    checker never reads it, so forging it cannot change a score.
    """
    index: int
    turn: int
    action: str  # "click:<label>" | "refresh" | "stop"
    target: str = ""
    pre: Optional[Snapshot] = None
    post: Optional[Snapshot] = None  # None means no readback was taken
    candidates: Tuple[str, ...] = ()
    receipt: Optional[object] = None  # decision.Receipt
    displayed: str = ""
    event: str = ""  # environment event applied at this step boundary
    ticks: int = 0


@dataclass(frozen=True)
class Event:
    """A scheduled environment event arriving at a step boundary."""
    boundary: int
    kind: str  # correction | cancel | external_change | late_receipt | absence
    payload: Tuple = ()
    expect: str = ""  # change tag the event is expected to cause (if any)


def derive_receipt(pre, post, proposal_id=""):
    """Trusted recorder's readback receipt for one transition."""
    if pre is None or post is None:
        return decision.Receipt(proposal_id=proposal_id, status="sent_unverified",
                                observed_effect="unknown", reason="unverified")
    tags = [c.tag for c in diff_snapshots(pre, post)]
    return decision.Receipt(proposal_id=proposal_id, status="verified",
                            pre_version=pre.version, post_version=post.version,
                            observed_effect=";".join(tags) if tags else "none")


# ---------------------------------------------------------------------------
# Native identity-based state machine for new fixtures.
# ---------------------------------------------------------------------------

class DeskState:
    """Native machine: identity-keyed mutation, boundary events, sim clock.

    Visible names are not identities: two tabs may share a name while remaining
    distinct objects, and every mutator takes internal object IDs. Scheduled
    events arrive at step boundaries (corrections, cancellations, external
    changes between observe and dispatch, late receipts, permanent absences).
    """

    def __init__(self, windows, front_oid, goals, events=(), seed=0, lines=(),
                 control="Help", instructions=(), clock=None):
        self._windows = {w.oid: w for w in windows}
        self._order = [w.oid for w in windows]
        self._front = front_oid
        self._selected = ""
        self._version = 0
        self._step = 0
        self._turn = 0
        self._goals = list(goals)
        self._events = list(events)
        self._fired = set()
        self._lines = tuple(lines)
        self._control = control
        self._instructions = tuple(instructions)
        self._outcome = None
        self._last = "ready"
        self._log = []
        self._absent = set()
        self._duplicates = set()
        self._bindings = {}
        self._tcounter = 0
        self.clock = clock or Clock(random.Random(seed))

    # -- read-only views ----------------------------------------------------
    @property
    def goals(self):
        return tuple(self._goals)

    @property
    def lines(self):
        return tuple(self._lines)

    @property
    def events(self):
        return tuple(self._events)

    @property
    def outcome(self):
        return self._outcome

    @property
    def log(self):
        return tuple(self._log)

    @property
    def turn(self):
        return self._turn

    @property
    def current_goal(self):
        return self._goals[self._turn] if self._turn < len(self._goals) else None

    def snapshot(self):
        windows = tuple(self._windows[oid] for oid in self._order if oid in self._windows)
        return Snapshot(windows, self._front, self._selected,
                        version=self._version, tick=self.clock.ticks)

    def controls(self):
        labels = [self._windows[oid].name for oid in self._order if oid in self._windows]
        labels += [c for c in ("New tab", "Close window", "Type list", self._control)
                   if c not in self._absent]
        labels.extend(sorted(self._duplicates))
        return tuple(labels)

    def _resolve(self, label):
        """Map a visible control label to its current target identity."""
        for oid in self._order:
            if oid in self._windows and self._windows[oid].name == label:
                return ("window", oid)
        if label == "New tab":
            return ("new_tab", self._front)
        if label == "Close window":
            return ("close", self._front)
        if label == "Type list":
            w = self._windows.get(self._front)
            last = w.tabs[-1].oid if w and w.tabs else ""
            return ("type_list", self._front, last)
        return ("control", label)

    def observe(self, instruction=""):
        """Policy-visible observation. Contains no grader fields: candidate
        IDs are snapshot-local, internal object IDs stay private here."""
        snap = self.snapshot()
        candidates = []
        for i, label in enumerate(self.controls()):
            cid = f"c{i}"
            candidates.append(decision.Candidate(cid=cid, role="button", name=label,
                                                 ops=("click",)))
            self._bindings[(snap.version, cid)] = (label, self._resolve(label))
        if not instruction and self._turn < len(self._instructions):
            instruction = self._instructions[self._turn]
        receipts = tuple(r.receipt for r in self._log
                         if r.receipt is not None and r.receipt.status == "verified")[-3:]
        front_name = self._windows[self._front].name if self._front in self._windows else ""
        return decision.Observation(
            turn=self._turn, epoch=0, state_version=snap.version,
            elapsed_bucket=self.clock.ticks // 5, instruction=instruction,
            foreground=front_name, candidates=tuple(candidates),
            receipts=receipts, last_result=self._last)

    def bind(self, observation, cid):
        """Re-validate an observed candidate against fresh state.

        Returns the target identity, or a decision.Block when the observation
        is stale or the target's identity changed between observe and dispatch.
        """
        if observation.turn != self._turn or observation.epoch != 0 or observation.state_version != self._version:
            return decision.Block(proposal_id=cid, reason="stale_target",
                                  detail="state changed since observation", reobserve=True)
        key = (observation.state_version, cid)
        if key not in self._bindings:
            return decision.Block(proposal_id=cid, reason="missing",
                                  detail="unknown candidate")
        label, observed = self._bindings[key]
        if self.controls().count(label) != 1:
            return decision.Block(proposal_id=cid, reason="duplicate")
        current = self._resolve(label)
        if current != observed:
            return decision.Block(proposal_id=cid, reason="target_changed",
                                  detail=f"{label} now resolves differently", reobserve=True)
        return observed

    # -- identity-based mutators --------------------------------------------
    def _touch(self):
        self._version += 1

    def focus(self, oid):
        if oid in self._windows and oid != self._front:
            self._front = oid
            self._touch()

    def add_tab(self, window_oid, name, content=""):
        w = self._windows[window_oid]
        oid = f"tab-{self._tcounter}"
        self._tcounter += 1
        self._windows[window_oid] = Window(w.oid, w.name, w.profile,
                                           w.tabs + (Tab(oid, name, content),))
        self._touch()
        return oid

    def set_content(self, window_oid, tab_oid, content):
        w = self._windows[window_oid]
        tabs = tuple(Tab(t.oid, t.name, content if t.oid == tab_oid else t.content)
                     for t in w.tabs)
        self._windows[window_oid] = Window(w.oid, w.name, w.profile, tabs)
        self._touch()

    def close_window(self, oid):
        if oid not in self._windows:
            return
        del self._windows[oid]
        self._order.remove(oid)
        if self._front == oid:
            self._front = self._order[0] if self._order else ""
        self._touch()

    def select(self, name):
        if name != self._selected:
            self._selected = name
            self._touch()

    # -- episode step --------------------------------------------------------
    def _fire_events(self):
        notes = []
        for i, ev in enumerate(self._events):
            if i in self._fired or ev.boundary != self._step:
                continue
            self._fired.add(i)
            if ev.kind == "correction":
                turn, new_goal = ev.payload
                self._goals[turn] = new_goal
                self._touch()
                notes.append(f"correction:{new_goal}")
            elif ev.kind == "cancel":
                turn = ev.payload[0]
                self._goals[turn] = None
                self._touch()
                notes.append("cancel")
            elif ev.kind == "external_change":
                mutator, args = ev.payload[0], ev.payload[1:]
                getattr(self, mutator)(*args)
                notes.append(f"external_change:{ev.expect}")
            elif ev.kind == "late_receipt":
                j = ev.payload[0]
                if 0 <= j < len(self._log):
                    old = self._log[j]
                    verified = derive_receipt(old.pre, old.post,
                                              proposal_id=f"step-{j}")
                    self._log[j] = replace(old, receipt=verified)
                notes.append(f"late_receipt:{j}")
            elif ev.kind == "duplicate":
                self._duplicates.add(ev.payload[0])
                self._touch()
                notes.append("duplicate")
            elif ev.kind == "reveal":
                self._absent.discard(ev.payload[0])
                self._touch()
                notes.append("reveal")
            elif ev.kind == "move":
                self._order.reverse()
                self._touch()
                notes.append("move")
            elif ev.kind == "absence":
                self._absent.add(ev.payload[0])
                self._touch()
                notes.append(f"absence:{ev.payload[0]}")
        return ";".join(notes)

    def apply_boundary(self):
        """Expose events between observation and binding, without emitting input."""
        return self._fire_events()

    def _click(self, label):
        if label in self._absent or self.controls().count(label) != 1:
            self._last = "no effect"
            return False
        ident = self._resolve(label)
        kind = ident[0]
        if kind == "window":
            self.focus(ident[1])
        elif kind == "new_tab":
            w = self._windows[ident[1]]
            self.add_tab(ident[1], tab_name(len(w.tabs)))
        elif kind == "close":
            self.close_window(ident[1])
        elif kind == "type_list":
            win_oid, tab_oid = ident[1], ident[2]
            w = self._windows[win_oid]
            current = next((t.content for t in w.tabs if t.oid == tab_oid), "")
            lines = tuple("- " + s for s in self._lines)
            if self._turn == len(self._goals) - 1:
                addition = "\n" + lines[-1]
            else:
                addition = "\n".join(lines[:-1])
            self.set_content(win_oid, tab_oid, current + addition)
        else:
            self.select(label)
        self._last = "verified " + label
        return True

    def apply(self, action, readback=True):
        """Execute one action, recording a StepRecord. Events due at this
        step boundary fire first (between observe and dispatch). The machine
        does not grade: completion is decided by the independent checker."""
        if self._outcome:
            raise ValueError("Finished episode")
        event_note = self._fire_events()
        pre = self.snapshot()
        candidates = tuple(self.controls())
        turn = self._turn
        ticks = self.clock.advance()
        label = ""
        succeeded = False
        if action.startswith("click:"):
            label = action[len("click:"):]
            succeeded = self._click(label)
        elif action == "refresh":
            self._last = "refreshed"
        elif action == "stop":
            self._outcome = "stopped"
            self._last = "stopped"
        else:
            raise ValueError(f"Unknown action {action!r}")
        if succeeded and self._turn < len(self._goals) and self._goals[self._turn] == label:
            self._turn += 1
        post = self.snapshot() if readback else None
        deferred = any(ev.kind == "late_receipt" and ev.payload and ev.payload[0] == self._step
                       and ev.boundary > self._step for ev in self._events)
        if deferred:
            receipt = decision.Receipt(proposal_id=f"step-{self._step}",
                                       status="sent_unverified", pre_version=pre.version,
                                       observed_effect="unknown", reason="unverified")
        else:
            receipt = derive_receipt(pre, post, proposal_id=f"step-{self._step}")
        record = StepRecord(index=self._step, turn=turn, action=action, target=label,
                            pre=pre, post=post, candidates=candidates, receipt=receipt,
                            displayed=self._last, event=event_note, ticks=ticks)
        self._log.append(record)
        self._step += 1
        return record
