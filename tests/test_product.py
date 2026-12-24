import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from threading import Event
from queue import Queue
from unittest.mock import patch

import numpy as np

from app.draft import Draft, START
from app.skydive import Voice


class CommandTests(unittest.TestCase):
    def test_undo_is_a_single_confirmed_edit(self):
        d = Draft()
        self.assertRaises(ValueError, d.preview_undo)
        d.confirm(d.preview("Set billing city to Paris"))
        before = d.rows
        d.confirm(d.preview("Set shipping ZIP to 00123"))
        change = d.rows
        undo = d.preview_undo()
        self.assertEqual(d.rows, change)
        d.cancel()
        self.assertRaises(PermissionError, d.confirm, undo)
        undo = d.preview_undo()
        d.confirm(undo)
        self.assertEqual(d.rows, before)
        self.assertRaises(PermissionError, d.confirm, undo)
        self.assertRaises(ValueError, d.preview_undo)
        d.confirm(d.preview("Set shipping ZIP to 02139"))
        d.stop()
        self.assertRaises(PermissionError, d.preview_undo)

    def test_cancelled_cloud_does_not_block_local(self):
        voice = Voice()
        cancel, waiting, release = Event(), Event(), Event()
        local, remote = Queue(), Queue()

        def delayed(*args):
            waiting.set()
            release.wait(5)
            return "Set billing city to Rome"

        def decode(blocks, on_partial=None):
            list(blocks)
            on_partial("Set billing")
            return "Set billing city to York", {}

        with patch("app.pipeline.microphone", lambda seconds: iter([np.ones(320)])), \
                patch("app.skydive.transcribe", delayed), patch.object(voice, "speech") as speech, \
                ThreadPoolExecutor(max_workers=2) as pool:
            speech.decode.side_effect = decode
            cloud = pool.submit(voice.listen, cancel, remote, Event(), "test", Event())
            try:
                self.assertTrue(waiting.wait(3))
                cancel.set()
                task = pool.submit(voice.listen, Event(), local, Event(), None, Event())
                task.result(timeout=2)
                self.assertIn(("partial", "Set billing"), list(local.queue))
                self.assertEqual(list(local.queue)[-1], ("heard", "Set billing city to York"))
            finally:
                release.set()
                cloud.result(timeout=3)
            self.assertNotIn("heard", [kind for kind, _ in remote.queue])

    def test_refuse_trailing_actions(self):
        for suffix in ("undo", "save it", "go back", "confirm", "click", "proceed", "never mind",
                       "don't", "scratch that", "but wait", "fill", "replace", "double one", "or Leeds"):
            with self.subTest(suffix=suffix):
                d = Draft()
                earlier = d.preview("set shipping city to Leeds")
                with self.assertRaises(ValueError):
                    d.preview("set shipping city to York " + suffix)
                self.assertRaises(PermissionError, d.confirm, earlier)
                self.assertEqual(d.rows, START)

    def test_city_and_number_forms(self):
        for cmd, value in (
            ("change shipping city from Glasgow to Pune", "Pune"),
            ("set shipping city to St. Louis.", "St. Louis"),
            ("set billing city to Montre\u0301al", "Montréal"),
            ("Set billing PIN to double one triple zero one", "110001"),
            ("Set shipping postcode to oh two one three nine", "02139"),
            ("Set billing postal code to double 0 121", "00121"),
        ):
            with self.subTest(cmd=cmd):
                self.assertEqual(Draft().preview(cmd).value, value)
        for cmd in ("change shipping city from Bristol to Pune", "set shipping pin to double 12 345",
                    "set billing zip to 12345 double", "set shipping city to St. York. Go",
                    "set billing pin to triple triple zero", "set billing zip to 12345 or 54321"):
            self.assertRaises(ValueError, Draft().preview, cmd)

    def test_concurrent_authorization(self):
        def attempt(draft, proposal, start):
            start.wait(timeout=5)
            try:
                draft.confirm(proposal)
                return True
            except PermissionError:
                return False

        with ThreadPoolExecutor(max_workers=2) as workers:
            for n in range(1000):
                d = Draft()
                p = d.preview("set shipping city to York")
                start = Barrier(2)
                pending = workers.submit(attempt, d, p, start)
                if n % 2:
                    won = attempt(d, p, start)
                    self.assertNotEqual(won, pending.result(timeout=5))
                else:
                    start.wait(timeout=5)
                    d.stop()
                    at_stop = d.rows
                    won = pending.result(timeout=5)
                    self.assertEqual(d.rows, at_stop)
                    self.assertRaises(PermissionError, d.preview, "set shipping city to Hull")
                self.assertEqual(d.rows, (("Shipping city", "York"),) + START[1:] if won or n % 2 else START)
                self.assertIsNone(d.pending)
                self.assertRaises(PermissionError, d.confirm, p)
