"""Replay a saved synthetic Mistral plan on the actual mouse operator, without API access."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import sync_playwright

from app.aakashdive import open_workspace, Session
from app.operator_mouse import Mouse
from app.session_store import export

OUT = Path("docs/results/operator")


class Capture(Mouse):
    def __init__(self, page, stopped):
        super().__init__(page, stopped)
        self.frames = []
        self.n = 0

    def point(self, *args):
        super().point(*args)
        self.n += 1
        if self.n % 4 == 1:
            self.frames.append(Image.open(io.BytesIO(self.page.screenshot())).convert("P", palette=Image.Palette.ADAPTIVE))


def main():
    fixture = json.loads((OUT/"sailboat.json").read_text())
    with TemporaryDirectory() as temp, sync_playwright() as driver:
        browser, page = open_workspace(driver, headless=True)
        page.set_viewport_size(dict(width=1060,height=660))
        session = Session(page, Event(), Path(temp))
        capture = session.mouse = Capture(page, session.stopped)
        with patch("app.planner.cloud", return_value=fixture["actions"]):
            page.select_option("#route", "cloud")
            page.fill("#request", fixture["request"])
            page.click("#preview")
            for _ in range(50):
                session.tick()
                if page.evaluate("() => mode") == "review":
                    break
                page.wait_for_timeout(25)
            page.click("#run")
            for _ in range(16):
                session.tick()
                if page.evaluate("() => mode") == "idle":
                    break
            assert len(session.state["canvas"]) == len(fixture["actions"])
        page.locator("#board").screenshot(path=str(OUT/"sailboat.png"))
        file = export(session.state["canvas"], Path(temp))
        (OUT/"sailboat.svg").write_bytes(file.read_bytes())
        browser.close()
    frames = capture.frames
    frames[0].save(OUT/"mouse-demo.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=[80]*(len(frames)-1)+[1400], optimize=False)
    print("Captured", len(frames), "frames from", capture.n, "mouse movements")


if __name__ == "__main__":
    main()
