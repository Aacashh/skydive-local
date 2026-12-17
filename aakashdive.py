"""AakashDive desktop entry point. One dedicated browser context per session."""
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

from playwright.sync_api import sync_playwright, Error

from mistral_voice import configured_key
from operator_mouse import Mouse, Interrupted, open_workspace
from planner import plan, initial
from skydive import Voice
from windows_guard import EmergencyKey
import session_store as store


class Session:
    def __init__(self, page, stopped, folder=store.HOME):
        self.page = page
        self.stopped = stopped
        self.mouse = Mouse(page, stopped)
        self.state, self.history, self.steps = initial(), [], []
        self.folder, self.previous, self.saving = folder, [], False
        try:
            self.state, self.previous, self.saving = store.load(folder)
            page.evaluate("args => restore(args)", [self.state, self.previous, self.saving])
        except (ValueError, TypeError, OSError, KeyError):
            page.evaluate("() => showStatus('Saved memory could not be loaded. Started a fresh session.')")
        self.token, self.index = 0, 0
        self.cancel, self.finish = Event(), Event()
        self.results = Queue()
        self.voice = Voice()
        self.until = 0

    def abort(self, message):
        self.cancel.set()
        self.page.evaluate("message => cancel(message)", message)

    def start(self, request):
        self.cancel.set()
        self.results, self.cancel, self.finish = Queue(), Event(), Event()
        self.token = request["generation"]
        self.index, self.steps = 0, []
        key = request["key"].strip() or configured_key()
        if request["kind"] == "voice":
            if request["speech"] == "cloud" and not key:
                self.abort("Add a Mistral key in Speech and planning.")
                return
            Thread(target=self.voice.listen, args=(self.cancel, self.results, self.finish,
                   key if request["speech"] == "cloud" else None, self.stopped), daemon=True).start()
            return
        if request["kind"] == "undo":
            if not self.history:
                self.abort("No verified steps to undo.")
                return
            step = self.history[-1]
            reverse = dict(step, before=step["after"], after=step["before"], undo=True,
                           title="Undo · "+step["title"])
            self.results.put(("plan", ("Local", [reverse])))
            return
        records = self.previous + self.history
        previous = records[-1]["key"] if records else None
        recent = [s["title"] for s in records[-6:]]
        state, results, cancelled = self.state, self.results, self.cancel

        def worker():
            try:
                if not cancelled.is_set() and not self.stopped.is_set():
                    results.put(("plan", plan(request["text"], state, previous, recent, request["route"], key)))
            except (ValueError, RuntimeError) as exc:
                results.put(("error", str(exc)))
            except Exception:
                results.put(("error", "Could not prepare a complete plan. Try a shorter command."))
        Thread(target=worker, daemon=True).start()

    def result(self):
        try:
            kind, data = self.results.get_nowait()
        except Empty:
            return
        if self.cancel.is_set() or self.stopped.is_set():
            return
        if kind == "plan":
            provider, self.steps = data
            self.until = monotonic()+90
            forecast = (self.steps[-1]["after"]["canvas"] if any(
                s["app"] == "Canvas" for s in self.steps) else None)
            self.page.evaluate("args => review(args)",
                               [self.token, [s["title"] for s in self.steps], provider, forecast])
        elif kind in ("partial", "loading", "sending"):
            msg = "Listening… "+data if kind == "partial" else data
            self.page.evaluate("([t,m])=>{if(t===generation && mode==='voice') showStatus(m)}", [self.token,msg])
        elif kind == "heard" and data:
            self.page.evaluate("""([t,text])=>{if(t===generation && mode==='voice'){
              cancel('Check the transcript before planning.'); $('request').value=text;
            }}""", [self.token,data])
        else:
            self.page.evaluate("([t,m])=>{if(t===generation) cancel(m)}",
                               [self.token,data or "No speech detected. Try typing."])

    def tick(self):
        page = self.page
        if self.stopped.is_set():
            self.cancel.set()
            page.evaluate("() => stop()")
            return False
        mode, token, event = page.evaluate("() => [mode, generation, events.shift() || null]")
        if mode == "stopped":
            self.stopped.set()
            self.cancel.set()
            return False
        if token != self.token:
            self.cancel.set()
        if event and (event["generation"] == token or event["kind"] == "keep"):
            if event["kind"] in ("keep", "export"):
                try:
                    if event["kind"] == "export":
                        file = store.export(self.state["canvas"], self.folder)
                        message = f"Saved in runs/aakashdive/{file.name}"
                    elif event["enabled"]:
                        store.save(self.state, self.previous+self.history, self.folder)
                        self.saving = True
                        message = "Local memory on. Your verified changes will be saved."
                    else:
                        store.forget(self.folder)
                        self.saving = False
                        message = "Saved memory erased. This session continues in memory."
                except (ValueError, OSError):
                    message = "Could not save or erase. Check your drawing and folder permissions."
                page.evaluate("([m,b])=>{$('keep').checked=b;update();showStatus(m)}", [message,self.saving])
            elif event["kind"] == "finish":
                self.finish.set()
            elif event["kind"] == "run":
                if not self.steps or self.index >= len(self.steps) or monotonic() >= self.until:
                    self.abort("Plan expired. Preview again.")
                    return True
                self.token = token
            else:
                self.start(event)
        if mode in ("planning", "voice"):
            self.result()
        elif mode in ("paused", "review") and monotonic() >= self.until:
            self.abort("Plan expired. Verified steps are kept.")
        elif mode == "running" and self.token == token:
            if self.index >= len(self.steps):
                self.abort("Preview again.")
                return True
            step = self.steps[self.index]
            try:
                self.mouse.execute(step, token)
            except Interrupted:
                page.evaluate("() => pause()")
                return True
            except RuntimeError:
                self.stopped.set()
                raise
            self.state = step["after"]
            if step.get("undo"):
                self.history.pop()
            else:
                self.history.append(step)
            self.index += 1
            if self.saving:
                try:
                    store.save(self.state, self.previous+self.history, self.folder)
                except (ValueError, OSError):
                    self.abort("Edit verified but saving failed. Check your local memory file.")
        return True


def main():
    stopped = Event()
    with EmergencyKey(lambda *args: stopped.set()), sync_playwright() as driver:
        browser, page = open_workspace(driver)
        session = Session(page, stopped)
        try:
            while not page.is_closed() and page.url == "about:blank":
                if session.tick():
                    page.wait_for_timeout(35)
                else:
                    while not page.is_closed():
                        page.wait_for_timeout(150)
                    break
        except Error:
            if browser.is_connected() and not page.is_closed():
                raise
        finally:
            stopped.set()
            session.cancel.set()
            browser.close()


if __name__ == "__main__":
    main()
