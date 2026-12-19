"""Reproducible desktop in memory. Clicks are hit-tested, never sent to the host.

This module is the legacy adapter: ``Desktop`` keeps its exact public
interface and behavior while delegating every concern to the separated
modules — fixture construction (``desk_tasks``), deterministic transitions
and the simulated clock (``desk_state``), pixels and hit testing
(``desk_render``) and independent checking (``desk_score``). Existing
consumers (``desk_train``, ``desk_preview``, ``desk_colab``, ``test_desk``)
keep working unchanged.
"""
from pathlib import Path


# A spec-loaded preview has no parent package. Give sibling imports
# a private search path without prepending the archive to sys.path.
if not __package__ and __name__ not in ("desk_env", "__main__"):
    __path__ = [str(Path(__file__).resolve().parent)]
    __spec__.submodule_search_locations = __path__
    __package__ = __name__

if __package__:
    from . import desk_tasks, desk_state, desk_render
else:
    import desk_tasks, desk_state, desk_render

SEEDS = desk_tasks.SEEDS
SPLITS = desk_tasks.SPLITS
BROWSERS = desk_tasks.BROWSERS
NOTE = desk_tasks.NOTE
LETTERS = desk_render.LETTERS
REFRESH = desk_render.REFRESH
STOP = desk_render.STOP
Button = desk_render.Button


class Desktop:
    """Legacy adapter composing the separated simulator modules."""

    def __init__(self, seed, split="train"):
        fixture = desk_tasks.construct(seed, split)
        self.seed, self.split = seed, split
        self.rng = fixture.rng
        self.pin, self.other = fixture.pin, fixture.other
        self.apps = fixture.apps
        self.front = fixture.front
        self.tabs = fixture.tabs
        self.outcome = None
        self.steps = self.index = 0
        self.receipts = []
        self.last = "ready"
        self.mouse = fixture.mouse
        self.control = fixture.control
        self.selected = ""
        self.style = fixture.style
        self.offset = fixture.offset
        self.order = fixture.order
        self.lines = fixture.lines
        self.turns = fixture.turns
        self.family = fixture.family
        self.fault_at = fixture.fault_at
        self.fault = fixture.fault
        self.refreshed = False

    @property
    def fault_now(self):
        return desk_state.fault_now(self)

    @property
    def goal(self):
        return desk_state.goal(self)

    def buttons(self):
        return desk_render.layout(self)

    def expert(self):
        return desk_state.expert(self)

    def view(self):
        return desk_render.render_view(self)

    def step(self, action):
        return desk_state.step(self, action)

    def click(self, x, y):
        return desk_state.click(self, x, y)

    def budget(self, reward):
        return desk_state.budget(self, reward)
