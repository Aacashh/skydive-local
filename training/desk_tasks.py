"""Fixture construction for the desk simulator.

Owns the seed bank, split selection, family/fault scheduling and the turn
script. ``construct`` reproduces the legacy ``Desktop.__init__`` RNG sequence
exactly (same call order, so every seed+split yields the same fixture as
before the refactor). ``task_for`` / ``task_for_native`` build the versioned
``decision.TaskSpec`` plus the evaluator-only expectations the independent
checker grades against. Native fixtures exercise the identity model: internal
object IDs separate from visible names, mutation by object identity, and
scheduled boundary events (same-name tabs, observe/dispatch changes, late
receipts, permanent absences, corrections).
"""
from dataclasses import dataclass
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple


if __package__:
    from . import desk_state
else:
    import desk_state
decision = desk_state.decision

SEEDS = json.loads(Path(__file__).with_name("turns.json").read_text(encoding="utf8"))
SPLITS = {"train": (0, 6), "dev": (6, 7), "test": (7, 8)}
BROWSERS = ("Brave", "Firefox", "Edge", "Chrome")
NOTE = desk_state.NOTE
FIXTURE_REVISION = 1


def construct(seed, split="train"):
    """Initial fixture for a seed+split. Legacy RNG call order is preserved."""
    r = random.Random(f"{split}:{seed}")
    lo, hi = SPLITS[split]

    def choose(name):
        bank = SEEDS[name]
        return r.choice(bank[len(bank)*lo//8:len(bank)*hi//8])

    pin, other = r.sample(BROWSERS, 2)
    apps = [NOTE, pin, other, "Files"]
    r.shuffle(apps)
    front = r.choice(apps)
    tabs = {name: ["Original"] for name in apps}
    mouse = r.randrange(480), r.randrange(250)
    control = r.choice(["Find", "Zoom", "Help", "Tools", "View", "History"])
    style = r.choice(["#233d67", "#135955", "#48405c"] if split != "test" else ["#604433"])
    offset = r.randrange(8, 55)
    order = ["New tab", "Close window", "Type list", control]
    r.shuffle(order)
    items = choose("items")
    lines = ["- "+s for s in items]
    turns = []

    def turn(kind, action, **values):
        turns.append((choose(kind).format(**values), action))
    family = r.choice(["draft", "draft", "browser", "close", "switch",
                       "correct", "click", "cancel", "mixed"])
    if family in ("browser", "mixed"):
        turn("browser", pin)
        if r.random() < .8:
            turn("tab", "New tab")
    if family in ("draft", "mixed"):
        turn("editor", NOTE)
        turn("tab", "New tab")
        turn("list", "Type list", items=", ".join(items[:-1]))
        turn("add", "Type list", items=items[-1])
    elif family == "close":
        turn("close", "Close window")
    elif family == "switch":
        app = r.choice([a for a in apps if a != front])
        turn("switch", app, app=app)
        turn("click", control, control=control)
    elif family == "correct":
        turn("correct", other, app=other)
        turns[0] = (choose("editor")+" ... "+turns[0][0], other)
    elif family == "click":
        turn("click", control, control=control)
    elif family == "cancel":
        turn("editor", NOTE)
        turn("cancel", None)
    fault_at = r.randrange(len(turns))
    fault = r.choice(["none"]*5+["late", "move", "blocked", "duplicate"])
    if family == "cancel":
        fault = "none"
    return SimpleNamespace(rng=r, pin=pin, other=other, apps=apps, front=front, tabs=tabs,
                           mouse=mouse, control=control, style=style, offset=offset,
                           order=order, lines=lines, turns=turns, family=family,
                           fault_at=fault_at, fault=fault)


# ---------------------------------------------------------------------------
# Evaluator-only task definitions (never shown to the policy).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnExpect:
    goal: Optional[str]
    kind: str  # focus | new_tab | type_list | close | select | cancel | unknown
    window_oid: str = ""
    content_tag: str = ""


@dataclass(frozen=True)
class TaskFixture:
    """Everything the independent checker needs; none of it policy-visible."""
    spec: decision.TaskSpec
    initial: desk_state.Snapshot
    tracker: desk_state.IdentityTracker
    turns: Tuple[TurnExpect, ...]
    lines: Tuple[str, ...]
    expected_content: Tuple[Tuple[str, str], ...]  # (tag, exact string)
    solvable: bool
    problems: Tuple[str, ...]


def _simulate(initial, goals, lines, app_names, order_names, type_window_oid, extra_events):
    """Script simulation shared by legacy and native fixtures.

    Mirrors the legacy success checks to derive, per turn, the expected effect,
    the allowed-diff whitelist, the protected set and the milestone tags.
    """
    oid_of = {w.name: w.oid for w in initial.windows}
    initial_tabs = {w.oid: tuple(t.oid for t in w.tabs) for w in initial.windows}
    protected = {t.oid for w in initial.windows for t in w.tabs}
    remaining = [w.oid for w in initial.windows]
    front = initial.front_oid
    allowed = set()
    milestones = []
    events = list(extra_events)
    expects = []
    problems = []
    for i, g in enumerate(goals):
        events.append((i, "goal:cancel" if g is None else f"goal:{g}"))
        if g is None:
            expects.append(TurnExpect(None, "cancel"))
        elif g in oid_of and g in app_names:
            oid = oid_of[g]
            expects.append(TurnExpect(g, "focus", window_oid=oid))
            allowed.add(f"front:{oid}")
            milestones.append(f"front:{oid}")
            front = oid
        elif g == "New tab":
            if not front:
                problems.append(f"turn {i}: New tab with no front window")
                expects.append(TurnExpect(g, "unknown"))
                continue
            expects.append(TurnExpect(g, "new_tab", window_oid=front))
            allowed.add(f"tab_added:{front}")
            milestones.append(f"tab_blank:{front}")
        elif g == "Close window":
            if not front:
                problems.append(f"turn {i}: Close window with no front window")
                expects.append(TurnExpect(g, "unknown"))
                continue
            expects.append(TurnExpect(g, "close", window_oid=front))
            allowed.add(f"window_removed:{front}")
            milestones.append(f"closed:{front}")
            protected -= set(initial_tabs.get(front, ()))
            remaining.remove(front)
            front = remaining[0] if remaining else ""
        elif g == "Type list":
            if front != type_window_oid:
                problems.append(f"turn {i}: Type list expects the editor in front")
            tag = "full" if i == len(goals)-1 else "partial"
            expects.append(TurnExpect(g, "type_list", window_oid=type_window_oid,
                                      content_tag=tag))
            allowed.add(f"content:{type_window_oid}:*")
            milestones.append(f"content:{type_window_oid}:{tag}")
        elif g in order_names:
            expects.append(TurnExpect(g, "select"))
            allowed.add(f"selected:{g}")
            milestones.append(f"selected:{g}")
        else:
            problems.append(f"turn {i}: unrenderable goal {g!r}")
            expects.append(TurnExpect(g, "unknown"))
    return expects, allowed, milestones, protected, events, problems


def _build_spec(scenario_id, split_group, seed, initial, goals, events, allowed,
                milestones, protected, deadline):
    initial_objects = (tuple((w.oid, w.name) for w in initial.windows)
                       + tuple((t.oid, t.name) for w in initial.windows for t in w.tabs))
    return decision.TaskSpec(
        scenario_id=scenario_id,
        split_group=split_group,
        seed=seed,
        fixture_revision=FIXTURE_REVISION,
        event_schedule=tuple(sorted(events)),
        initial_objects=initial_objects,
        allowed_diffs=tuple(sorted(allowed)),
        protected=tuple(sorted(protected)),
        milestones=tuple(milestones),
        terminal_reason="handoff" if any(g is None for g in goals) else "completed",
        deadlines=(deadline,),
    )


def task_for(state, split=None, seed=None):
    """TaskSpec + expectations for a legacy-shaped INITIAL state."""
    split = split if split is not None else getattr(state, "split", "train")
    seed = seed if seed is not None else getattr(state, "seed", 0)
    tracker = desk_state.IdentityTracker(pin=state.pin, note=NOTE, browsers=BROWSERS)
    initial = desk_state.capture(state, tracker)
    note_oid = next((w.oid for w in initial.windows if w.name == NOTE), "")
    goals = [t[1] for t in state.turns]
    extra = [(state.fault_at, f"fault:{state.fault}")] if state.fault != "none" else []
    expects, allowed, milestones, protected, events, problems = _simulate(
        initial, goals, tuple(state.lines), tuple(state.apps), tuple(state.order),
        note_oid, extra)
    lines = tuple(state.lines)
    spec = _build_spec(f"desk-{split}-{seed}", split, seed, initial, goals, events,
                       allowed, milestones, protected, len(state.turns)+3)
    return TaskFixture(spec, initial, tracker, tuple(expects), lines,
                       (("partial", "\n".join(lines[:-1])), ("full", "\n".join(lines))),
                       solvable=not problems, problems=tuple(problems))


def task_for_native(state, scenario_id="native-0", split_group="native", seed=0):
    """TaskSpec + expectations for a native DeskState at construction time.

    Scheduled correction/cancel events are applied statically so the spec
    describes the effective script; the machine applies them at runtime.
    """
    initial = state.snapshot()
    goals = list(state.goals)
    extra = []
    for ev in state.events:
        if ev.kind == "correction":
            turn, new_goal = ev.payload
            goals[turn] = new_goal
            extra.append((ev.boundary, f"event:correction:{new_goal}"))
        elif ev.kind == "cancel":
            goals[ev.payload[0]] = None
            extra.append((ev.boundary, "event:cancel"))
        elif ev.kind == "absence":
            extra.append((ev.boundary, f"event:absence:{ev.payload[0]}"))
        elif ev.kind == "external_change":
            extra.append((ev.boundary, f"event:external:{ev.expect}"))
        elif ev.kind == "late_receipt":
            extra.append((ev.boundary, f"event:late_receipt:{ev.payload[0]}"))
    app_names = tuple(w.name for w in initial.windows)
    order_names = ("New tab", "Close window", "Type list", "Help")
    type_window = next((w.oid for w in initial.windows if w.profile == "editor"), "")
    lines = tuple("- " + s for s in state.lines)
    expects, allowed, milestones, protected, events, problems = _simulate(
        initial, goals, lines, app_names, order_names, type_window, extra)
    spec = _build_spec(scenario_id, split_group, seed, initial, goals, events,
                       allowed, milestones, protected, len(goals)+3)
    return TaskFixture(spec, initial, desk_state.IdentityTracker(), tuple(expects), lines,
                       (("partial", "\n".join(lines[:-1])), ("full", "\n".join(lines))),
                       solvable=not problems, problems=tuple(problems))


# ---------------------------------------------------------------------------
# Native fixtures: the list and pinned-browser tasks plus adverse cases.
# ---------------------------------------------------------------------------

def list_fixture(seed=0, events=(), goals=None, front="win-files", *, variant=None):
    """Notepad list task: focus the editor, new tab, dictate, append."""
    windows = [
        desk_state.Window("win-note", NOTE, "editor",
                          (desk_state.Tab("tab-note-orig", "Original", "- old note"),)),
        desk_state.Window("win-files", "Files", "files",
                          (desk_state.Tab("tab-files-orig", "Original", ""),)),
    ]
    items = ("paper plates", "plastic cups", "napkins")
    if variant is not None:
        random.Random(variant).shuffle(windows)
        items = tuple(SEEDS["items"][variant])
        front = windows[0].oid
    return desk_state.DeskState(
        windows, front, goals or (NOTE, "New tab", "Type list", "Type list"),
        events=events, seed=seed, lines=items,
        instructions=("Open Notepad.", "Open a new tab in this window.",
                      f"Make a bulleted list of {', '.join(items[:-1])} here.",
                      f"Append {items[-1]} to that list."))


def pinned_browser_fixture(seed=0, events=(), goals=None, front="win-note", *, variant=None):
    """Pinned-browser task: focus the pinned browser, open a blank tab."""
    windows = [
        desk_state.Window("win-pin", "Brave", "pinned-browser",
                          (desk_state.Tab("tab-pin-orig", "Original", ""),)),
        desk_state.Window("win-other", "Firefox", "browser",
                          (desk_state.Tab("tab-other-orig", "Original", ""),)),
        desk_state.Window("win-note", NOTE, "editor",
                          (desk_state.Tab("tab-note-orig", "Original", ""),)),
    ]
    pin = "Brave"
    if variant is not None:
        from dataclasses import replace
        rng = random.Random(variant)
        pin, other = rng.sample(BROWSERS, 2)
        windows[0] = replace(windows[0], name=pin, tabs=(
            desk_state.Tab("tab-pin-orig", "Original", f"fixture page {variant}"),))
        windows[1] = replace(windows[1], name=other)
        rng.shuffle(windows)
        front = windows[0].oid
    return desk_state.DeskState(
        windows, front, goals or (pin, "New tab"), events=events, seed=seed,
        instructions=("Open my browser.", "Open a new tab in this window."))


def same_name_tabs_fixture(seed=0):
    """Two tabs with the same visible name but distinct internal IDs."""
    windows = [
        desk_state.Window("win-note", NOTE, "editor", (
            desk_state.Tab("tab-a", "Notes", "- first"),
            desk_state.Tab("tab-b", "Notes", "- second"),
        )),
    ]
    return desk_state.DeskState(windows, "win-note", (), seed=seed)


def late_receipt_fixture(seed=0):
    """A close whose verifying receipt arrives one step boundary late."""
    windows = [
        desk_state.Window("win-a", "Alpha", "editor",
                          (desk_state.Tab("tab-a-orig", "Original", ""),)),
        desk_state.Window("win-b", "Beta", "files",
                          (desk_state.Tab("tab-b-orig", "Original", ""),)),
    ]
    events = (desk_state.Event(2, "late_receipt", (0,)),)
    return desk_state.DeskState(windows, "win-a", ("Close window",), events=events, seed=seed)


def absence_fixture(seed=0):
    """The target control is permanently absent from the second boundary on."""
    windows = [
        desk_state.Window("win-note", NOTE, "editor",
                          (desk_state.Tab("tab-note-orig", "Original", ""),)),
    ]
    events = (desk_state.Event(1, "absence", ("New tab",)),)
    return desk_state.DeskState(windows, "win-note", (NOTE, "New tab"),
                                events=events, seed=seed)


def correction_fixture(seed=0):
    """A correction arriving exactly at a step boundary replaces the request."""
    windows = [
        desk_state.Window("win-a", "Alpha", "editor",
                          (desk_state.Tab("tab-a-orig", "Original", ""),)),
        desk_state.Window("win-b", "Beta", "files",
                          (desk_state.Tab("tab-b-orig", "Original", ""),)),
    ]
    events = (desk_state.Event(1, "correction", (1, "Beta")),)
    return desk_state.DeskState(windows, "win-a", ("Alpha", "Alpha"),
                                events=events, seed=seed)


def moved_target_fixture(seed=0):
    """The front window changes externally between observe and dispatch."""
    windows = [
        desk_state.Window("win-a", "Alpha", "editor",
                          (desk_state.Tab("tab-a-orig", "Original", ""),)),
        desk_state.Window("win-b", "Beta", "files",
                          (desk_state.Tab("tab-b-orig", "Original", ""),)),
    ]
    events = (desk_state.Event(0, "external_change", ("focus", "win-b"),
                               expect="front:win-b"),)
    return desk_state.DeskState(windows, "win-a", ("New tab",), events=events, seed=seed)
