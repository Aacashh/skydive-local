"""Opt-in real mouse test. Leaves fresh draft documents visible for inspection."""
import sys
from threading import Event
from time import monotonic, sleep
from app.windows_mouse import cursor

from app.native_plan import desktop_plan
from app.windows_apps import execute, HOME
from app.windows_guard import EmergencyKey


def main():
    text = " ".join(sys.argv[1:]) or "calculate 42 * 7 then note AakashDive total = {result} then draw a house and add a tree"
    goals = desktop_plan(text)
    stopped = Event()
    start = monotonic()
    def progress(i,app,value):
        if app=="Paint" and value is not None:
            value.save(HOME/"smoke.png")
        print(round(monotonic()-start,2),i,app,"opening" if value is None else "verified",flush=True)
    with EmergencyKey(lambda _:stopped.set()):
        last, since = cursor(), monotonic()
        while monotonic()-since < 3:
            if stopped.is_set() or monotonic()-start>45:
                raise RuntimeError("No idle window for smoke test.")
            sleep(.03)
            if cursor()!=last:
                last,since = cursor(),monotonic()
        execute(goals,stopped,progress)


if __name__=="__main__":
    main()
