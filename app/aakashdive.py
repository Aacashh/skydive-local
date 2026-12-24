"""AakashDive desktop entry point. One dedicated browser context per session."""
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

from playwright.sync_api import sync_playwright, Error

from app.mistral_voice import configured_key
from app.operator_mouse import Mouse, Interrupted, open_workspace
from app.planner import plan, initial, Clarify
from app.skydive import Voice
from app.windows_guard import EmergencyKey
from app import session_store as store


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
        self.prefix = None
        self.inflight = False
        self.retries = 0
        self.trace = None
        self.turn = None

    def abort(self, message):
        self.cancel.set()
        self.page.evaluate("message => cancel(message)", message)

    def start(self, request):
        self.cancel.set()
        self.results, self.cancel, self.finish = Queue(), Event(), Event()
        self.token = request["generation"]
        self.turn = self.trace.begin_turn() if self.trace is not None else None
        self.index, self.steps = 0, []
        self.prefix, self.inflight, self.retries = None, False, 0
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
                    results.put(("plan", plan(request["text"], state, previous, recent, request["route"], key,
                                progress=lambda items: results.put(("prefix", items)),
                                cancelled=lambda: cancelled.is_set() or self.stopped.is_set())))
            except Clarify as exc:
                results.put(("clarify", (str(exc), exc.options)))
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
        if kind == "prefix":
            if not self.inflight:
                if not self.prefix:
                    self.until = monotonic()+90
                    self.prefix = data[0]
                self.page.evaluate("args => streamed(args)",
                                   [self.token,[s["title"] for s in data],data[0]["app"] != "Canvas"])
        elif kind == "plan":
            provider, self.steps = data
            if self.inflight:
                if not self.steps or self.steps[0] != self.prefix or self.state != self.prefix["after"]:
                    self.abort("The plan changed. Check the first edit before continuing.")
                    return
                self.steps = self.steps[1:]
                self.index, self.inflight = 0, False
                if not self.steps:
                    self.abort("First step verified. Nothing else to do.")
                    return
            self.until = monotonic()+90
            forecast = (self.steps[-1]["after"]["canvas"] if any(
                s["app"] == "Canvas" for s in self.steps) else None)
            accepted = self.page.evaluate("args => review(args)",
                               [self.token, [s["title"] for s in self.steps], provider, forecast])
            if not accepted:
                self.results.put((kind,data))
        elif kind in ("partial", "loading", "sending"):
            msg = "Listening… "+data if kind == "partial" else data
            self.page.evaluate("([t,m])=>{if(t===generation && mode==='voice') showStatus(m)}", [self.token,msg])
        elif kind == "heard" and data:
            self.page.evaluate("""([t,text])=>{if(t===generation && mode==='voice'){
              cancel('Check the transcript before planning.'); $('request').value=text;
            }}""", [self.token,data])
        else:
            message, options = data if kind == "clarify" else (data or "No speech detected. Try typing.", {})
            if self.inflight:
                message = "First edit verified. "+message
            self.page.evaluate("args => clarify(args)", [self.token,message,options])

    def tick(self):
        page = self.page
        if page.url != "about:blank":
            self.cancel.set()
            self.stopped.set()
            return False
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
            elif event["kind"] == "first":
                if not self.prefix or self.inflight or monotonic() >= self.until:
                    self.abort("Preview again.")
                    return True
                self.inflight = True
                self.steps = [self.prefix]
            elif event["kind"] == "run":
                if not self.steps or self.index >= len(self.steps) or monotonic() >= self.until:
                    self.abort("Plan expired. Preview again.")
                    return True
                self.token = token
            else:
                self.start(event)
        if mode in ("planning", "voice"):
            self.result()
        elif mode == "paused" and self.inflight:
            self.abort("Stopped early execution. Check your verified steps and preview again.")
        elif mode in ("paused", "review") and monotonic() >= self.until:
            self.abort("Plan expired. Verified steps are kept.")
        elif mode == "running" and self.token == token:
            if self.index >= len(self.steps):
                self.abort("Preview again.")
                return True
            step = self.steps[self.index]
            turn = self.turn
            if turn is not None:
                turn.begin("actuation")
            try:
                self.mouse.execute(step, token)
            except Interrupted:
                if turn is not None:
                    turn.end("actuation",outcome="interrupted")
                if self.stopped.is_set():
                    return True
                actual = page.evaluate("() => snapshot()")
                acknowledged = page.evaluate("() => position") == self.index + 1
                if actual == step["after"] and acknowledged:
                    # The page committed, but the original acknowledgement was lost.
                    self.record(step)
                elif not page.evaluate("t=>valid(t)",token):
                    page.evaluate("() => pause()")
                elif actual != step["before"] or acknowledged:
                    self.stopped.set()
                    page.evaluate("() => stop()")
                elif self.retries < 2:
                    self.retries += 1
                    page.evaluate("() => {discardStroke();showStatus('Target moved. Checking again…')}")
                    page.wait_for_timeout(120*self.retries)
                else:
                    page.evaluate("args=>clarify(args)", [token,"I can’t reach this control. Can you check the window and give me a new instruction?",{}])
                return True
            except RuntimeError:
                if turn is not None:
                    turn.end("actuation",outcome="error")
                self.stopped.set()
                page.evaluate("() => stop()")
                return False
            else:
                if turn is not None:
                    turn.end("actuation",outcome="ok")
            if turn is not None:
                turn.begin("verification")
            try:
                actual = page.evaluate("() => snapshot()")
            except Exception:
                if turn is not None:
                    turn.end("verification", outcome="error")
                raise
            confirmed = actual == step["after"]
            if turn is not None:
                turn.end("verification", outcome="ok" if confirmed else "unknown")
            if not confirmed:
                self.abort("Unexpected workspace change. Check the result.")
                return True
            self.record(step)
        return True

    def record(self, step):
        self.retries = 0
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
