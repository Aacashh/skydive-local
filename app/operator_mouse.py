"""Mouse trajectories, interception checks and postconditions for one owned page."""
from math import ceil, dist
from pathlib import Path

from app.drawing import COLORS, trace
from app.planner import initial

ROOT = Path(__file__).resolve().parent.parent / "workspace"


def open_workspace(driver, headless=False):
    from playwright.sync_api import Error
    for channel in ("chrome", "msedge"):
        try:
            browser = driver.chromium.launch(channel=channel, headless=headless)
            break
        except Error:
            if channel == "msedge":
                raise
    context = browser.new_context(no_viewport=not headless, offline=True, accept_downloads=False)
    context.route("**/*", lambda route: route.abort())
    page = context.new_page()
    page.set_default_timeout(4000)
    page.set_content((ROOT / "index.html").read_text(encoding="utf-8"))
    page.add_script_tag(content=(ROOT / "operator.js").read_text(encoding="utf-8"))
    page.evaluate("args => setup(args)", [initial(), COLORS])
    return browser, page


class Interrupted(Exception):
    pass


class Mouse:
    def __init__(self, page, stopped):
        self.page = page
        self.stopped = stopped
        self.xy = (40, 55)

    def point(self, token, x, y):
        if self.stopped.is_set() or not self.page.evaluate("args => pointer(args)", [token, x, y]):
            raise Interrupted
        self.page.mouse.move(x, y)
        self.xy = x, y

    def glide(self, token, end):
        start = self.xy
        n = max(6, min(25, ceil(dist(start, end)/24)))
        # A shallow arc on approach only. Pen-down paths stay geometrically exact.
        dx, dy = end[0]-start[0], end[1]-start[1]
        bend = min(.09, 36 / max(1, dist(start,end)))
        for i in range(1, n+1):
            u = i/n
            t = u*u*(3-2*u)
            arc = bend*4*t*(1-t)
            self.point(token, max(1, start[0]+dx*t-dy*arc), max(1, start[1]+dy*t+dx*arc))

    def execute(self, step, token):
        page = self.page
        key = step["key"]
        undo = step.get("undo", False)
        canvas = step["app"] == "Canvas"
        value = step["after"]["canvas"].get(key) if canvas else step["after"][key]
        if page.evaluate("() => snapshot()") != step["before"]:
            raise RuntimeError("Workspace changed. Build a fresh plan.")
        bounds = page.evaluate("args => begin(args)", [token, step["app"], key, value["color"] if canvas and value else None])
        if not bounds:
            raise Interrupted
        x, y, w, h = bounds
        points = []
        if canvas and value:
            points = list(trace(value["points"]))
            route = [(x+a*w/640, y+b*h/400) for a,b in points]
        else:
            route = [(x+w*.48, y+h*.47)]
        self.glide(token, route[0])
        if self.stopped.is_set() or not page.evaluate(
                "([t,k,c,x,y])=>valid(t) && document.elementFromPoint(x,y)===(c?board:controls[k])",
                [token,key,canvas,*route[0]]):
            raise Interrupted
        try:
            page.mouse.down()
            for a,b in route[1:]:
                self.point(token, a, b)
        finally:
            page.mouse.up()
        if self.stopped.is_set() or not page.evaluate("args => commit(args)",
                [token,key,value,points,step["before"],undo]):
            raise Interrupted
        if page.evaluate("() => snapshot()") != step["after"]:
            raise RuntimeError("Readback failed. Session stopped.")
        page.wait_for_timeout(115)
