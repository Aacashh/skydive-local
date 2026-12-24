"""Interactive desktop smoke test. Uses fixture audio only."""
import tkinter as tk
import os
from time import perf_counter, sleep
from unittest.mock import patch

import unittest

from app.draft import Draft, START
from form_policy import STEPS
from app.pipeline import ROOT, read_wav, replay
from app.skydive import App, EmergencyKey


class Desktop(unittest.TestCase):
    def wait_for(self, condition, timeout=60):
        end = perf_counter() + timeout
        while not condition():
            self.root.update()
            self.assertLess(perf_counter(), end, self.app.status["text"])
            sleep(.01)

    def test_desktop(self):
        self.root = tk.Tk()
        draft = Draft()
        with EmergencyKey(draft.stop) as key:
            app = self.app = App(self.root, draft)
            self.addCleanup(app.close)
            self.root.update()
            app.entry.focus_force()
            self.root.update()
            self.assertEqual(app.readback(), START)
            self.assertEqual(app.undo["state"], "disabled")
            # Simulate a late transcription after cancel and a replacement recording.
            with patch.object(app.recognizer, "listen"):
                app.voice.invoke()
                abandoned = app.events
                app.cancel.invoke()
                app.voice.invoke()
                abandoned.put(("heard", "Set billing city to Leeds"))
                app.events.put(("partial", "Set shipping city to Boston"))
                self.wait_for(lambda: "Boston" in app.status["text"])
                self.assertIsNone(app.proposal)
                self.assertEqual(app.text.get(), "")
                app.cancel.invoke()
                self.assertEqual(app.readback(), START)
            app.text.set("Set shipping city to New Dully")
            app.review.invoke()
            app.shortcuts[0].invoke()
            self.assertIsNone(app.proposal)
            self.assertEqual(app.entry.selection_get(), "New Dully")
            app.entry.delete("sel.first", "sel.last")
            app.entry.insert("end", "New Delhi")
            app.review.invoke()
            self.assertEqual(app.readback(), START)
            app.apply.invoke()
            self.assertEqual(app.readback()[0][1], "New Delhi")
            app.undo.invoke()
            self.assertTrue(app.proposal.undo)
            self.assertEqual(app.readback()[0][1], "New Delhi")
            app.cancel.invoke()
            self.assertIsNone(app.proposal)
            app.undo.invoke()
            app.apply.invoke()
            self.assertEqual(app.readback(), START)
            self.assertEqual(app.undo["state"], "disabled")
            app.text.set("Set billing postal code to 02139")
            app.review.invoke()
            app.text.set("Submit the form")
            app.apply.invoke()
            self.assertEqual(app.readback(), START)
            app.review.invoke()
            self.assertIsNone(app.proposal)
            app.text.set("Set billing postal code to 02139")
            app.review.invoke()
            app.apply.invoke()
            self.assertEqual(app.readback()[3][1], "02139")
            app.text.set("Set shipping city to York")
            app.review.invoke()
            other = tk.Toplevel(self.root)
            other.update()
            other.focus_force()
            self.root.update()
            app.check_focus()
            self.assertIsNone(app.proposal)
            other.destroy()
            app.entry.focus_force()
            self.root.update()
            self.assertFalse(app.cloud.get())
            if os.getenv("SKYDIVE_TEST_MISTRAL") == "1":
                app.options[1].invoke()
                self.assertTrue(app.cloud.get())
                self.assertTrue(bool(app.key))
            for step in STEPS:
                samples = read_wav(ROOT / "assets" / "fixture-audio" / (step.clip + ".wav"))
                with patch("app.pipeline.microphone", lambda seconds: replay(samples)):
                    before = app.readback()
                    app.voice.invoke()
                    self.wait_for(lambda: app.recording is None)
                    self.assertEqual(before, app.readback())
                    self.assertIsNotNone(app.proposal, app.status["text"])
                    self.assertIn("Check speech", app.status["text"])
                    app.apply.invoke()
                    self.assertEqual(dict(app.readback())[step.field], step.value)
                    self.assertIn("Verified", app.status["text"])
                    print("Verified", step.clip, flush=True)
            self.assertEqual(tuple(v for _, v in app.readback()), ("Paris", "Bristol", "75001", "02139"))
            before = app.readback()
            app.options[0].invoke()
            with patch("app.pipeline.microphone", lambda seconds: replay(samples)):
                app.voice.invoke()
                self.wait_for(lambda: "Listening" in app.status["text"])
                key.test_message()
                self.wait_for(lambda: "Session stopped" in app.status["text"])
                self.assertEqual(app.readback(), before)
                self.assertEqual(app.apply["state"], "disabled")
                self.assertIsNone(app.recording)


if __name__ == "__main__":
    unittest.main()
