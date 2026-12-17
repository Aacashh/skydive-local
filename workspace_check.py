"""Offline browser regression using a fresh profile, synthetic text and real pointer events."""
from threading import Event
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from aakashdive import Session, open_workspace


def check():
    with TemporaryDirectory() as temp, sync_playwright() as driver:
        browser, page = open_workspace(driver, headless=True)
        page.on("pageerror", lambda err: print("Page error", err, flush=True))
        session = Session(page, Event(), Path(temp))
        page.click("#keep")
        session.tick()
        page.evaluate("""() => {
          window.counts = {down:0,up:0,move:0};
          for(const name in counts) board.addEventListener('pointer'+name,e=>{if(e.isTrusted) counts[name]++});
        }""")

        def wait(mode, timeout=50):
            end = monotonic()+timeout
            while page.evaluate("() => mode") != mode:
                session.tick()
                page.wait_for_timeout(20)
                if monotonic() > end:
                    raise RuntimeError(page.locator("#status").inner_text())

        def request(text):
            page.fill("#request", text)
            page.click("#preview")
            wait("review", 4)
            if text.startswith("Draw"):
                assert page.locator("#forecast polyline").count() > 0
            page.click("#run")

        def run(text):
            request(text)
            wait("idle")
            print("Verified", text, flush=True)

        run("Draw a house then add a tree and draw a sun")
        assert len(session.state["canvas"]) == 8
        before = session.state
        run("Make the roof blue then move the left window right 10 pixels")
        assert session.state["canvas"]["roof"]["color"] == "blue"
        assert session.state["canvas"]["left window"]["points"][0][0] == 228
        for key in before["canvas"].keys()-{"roof","left window"}:
            assert before["canvas"][key] == session.state["canvas"][key]
        assert page.evaluate("() => ctx.getImageData(638,152,1,1).data[2] > 155")
        assert page.evaluate("() => counts.down === 10 && counts.up === 10 && counts.move > 200")
        Path("runs").mkdir(exist_ok=True)
        page.screenshot(path="runs/aakashdive-check.png", full_page=True)
        page.click("#export")
        session.tick()
        assert len(list(Path(temp).glob("*.svg"))) == 1
        page.click("#undo")
        wait("review")
        page.click("#run")
        wait("idle")
        assert session.state["canvas"]["left window"] == before["canvas"]["left window"]
        run("Set shipping city to Pune then set its PIN to 411001")
        session = Session(page, Event(), Path(temp))
        assert session.state["Shipping city"] == "Pune"
        page.click("#keep")
        session.tick()
        assert not (Path(temp)/"memory.json").exists()
        run("Do the same for billing then add task Verify the parcel then note Call tomorrow")
        assert session.state["Billing postal code"] == "411001" and session.state["Tasks"] == "Verify the parcel"
        before = session.state
        request("Draw a star")
        page.evaluate("() => board.addEventListener('pointerdown', () => setTimeout(pause,40), {once:true})")
        session.tick()
        wait("paused")
        assert page.evaluate("() => snapshot()") == before
        assert page.evaluate("() => !dragging && !candidate")
        page.click("#run")
        wait("idle")
        assert "star" in session.state["canvas"]
        before = session.state
        request("Draw a circle")
        page.evaluate("() => board.addEventListener('pointerdown', () => setTimeout(stop,40), {once:true})")
        session.tick()
        assert not session.tick()
        assert page.evaluate("() => snapshot()") == before
        print("Passed pause, resume, stop, memory and undo", page.evaluate("() => counts"))
        browser.close()


if __name__ == "__main__":
    check()
