"""Offline browser regression using a fresh profile, synthetic text and real pointer events."""
from threading import Event
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import sync_playwright

from app.aakashdive import Session, open_workspace
from app.planner import action
from app.operator_mouse import Interrupted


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

        page.fill("#request","Set city to York")
        page.click("#preview")
        wait("idle",4)
        assert page.locator("#bubble").is_visible()
        page.screenshot(path="runs/clarification.png")
        page.get_by_role("button",name="Shipping",exact=True).click()
        wait("review")
        assert "Shipping city" in page.inner_text("#plan")
        page.click("#sheetToggle")
        assert not page.locator("#sheet").is_visible()
        page.click("#sheetToggle")
        page.click("#cancel")

        release = Event()
        def slow_planner(text, key, last, state, history, publish, cancelled):
            first = action("set","Shipping city","London")
            publish([first])
            release.wait(15)
            return [first,action("note",value="One note")]
        with patch("app.planner.cloud",slow_planner):
            page.select_option("#route","cloud")
            page.fill("#request","Plan two edits")
            page.click("#preview")
            for _ in range(10):
                session.tick()
                if page.is_visible("#first"):
                    break
                page.wait_for_timeout(20)
            assert page.is_disabled("#run")
            page.click("#first")
            session.tick()
            assert session.state["Shipping city"] == "London" and session.state["Notes"] == ""
            release.set()
            wait("review")
            assert len(session.steps) == 1 and session.steps[0]["key"] == "Notes"
            page.click("#cancel")
            page.select_option("#route","local")
        print("Passed delayed streaming, scoped approval and clarification",flush=True)

        late, waiting = Event(), Event()
        def stale_planner(text, key, last, state, history, publish, cancelled):
            waiting.set()
            late.wait(5)
            return [action("task",value="Late response")]
        with patch("app.planner.cloud",stale_planner):
            page.select_option("#route","cloud")
            page.fill("#request","Old instruction")
            page.click("#preview")
            session.tick()
            assert waiting.wait(2)
            page.click("#cancel")
            page.select_option("#route","local")
            page.fill("#request","Draw a star")
            page.click("#preview")
            session.tick()
            late.set()
            wait("review")
            assert len(session.steps)==1 and session.steps[0]["key"]=="star"
            page.click("#cancel")

        request("Set billing city to York")
        page.evaluate("() => {controls['Billing city'].style.display='none'}")
        for _ in range(3):
            session.tick()
        assert page.locator("#bubble").is_visible() and session.state["Billing city"] == "Bristol"
        page.evaluate("() => {controls['Billing city'].style.display=''}")
        page.click("#answers button")
        request("Set billing city to York")
        page.evaluate("() => {controls['Billing city'].style.display='none'}")
        session.tick()
        page.evaluate("() => {controls['Billing city'].style.display=''}")
        wait("idle")
        assert session.state["Billing city"] == "York"
        page.evaluate("() => {counts.down=counts.up=counts.move=0}")
        print("Passed retry cap and target recovery",flush=True)
        request("Add task Book tickets")
        execute = session.mouse.execute
        def lost_ack(step, token):
            execute(step, token)
            raise Interrupted
        with patch.object(session.mouse, "execute", lost_ack):
            session.tick()
        assert session.state["Tasks"] == "Book tickets"
        assert session.history[-1]["key"] == "Tasks"
        page.click("#undo")
        wait("review")
        page.click("#run")
        wait("idle")
        assert not session.state["Tasks"]
        page.evaluate("() => {counts.down=counts.up=counts.move=0}")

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
        request("Draw a square")
        page.evaluate("""() => board.addEventListener('pointerdown', () => {
          document.dispatchEvent(new PointerEvent('pointermove',{clientX:2,clientY:1,bubbles:true}));
        },{once:true})""")
        session.tick()
        wait("paused")
        page.click("#cancel")
        assert "square" not in session.state["canvas"]
        before = session.state
        request("Draw a circle")
        page.evaluate("() => board.addEventListener('pointerdown', () => setTimeout(stop,40), {once:true})")
        session.tick()
        assert not session.tick()
        assert page.evaluate("() => snapshot()") == before
        print("Passed pause, resume, stop, memory and undo", page.evaluate("() => counts"))
        assert page.evaluate("() => counts.down === counts.up")
        browser.close()

        browser, page = open_workspace(driver, headless=True)
        session = Session(page, Event(), Path(temp))
        request("Set billing city to York")
        page.evaluate("() => {controls['Shipping city'].value='Unexpected'}")
        assert not session.tick() and session.stopped.is_set()
        assert page.evaluate("() => mode === 'stopped' && controls['Billing city'].value === 'Bristol'")
        browser.close()
        print("Passed stale response rejection and unexpected state Stop",flush=True)


if __name__ == "__main__":
    check()
