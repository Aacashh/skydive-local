"""Exercise the real hand-offs with mocked Windows I/O and no microphone."""
from collections import deque
import queue
import threading
import time
import unittest
from unittest.mock import Mock, patch

from app import desktop_operator as panel
from app.native_plan import Goal
from promotion_gates import evaluate, one_sided_upper_bound
from app.runtime_flags import Flags
from tests.test_contextual import FakeObserver
from tests.test_promotion_gates import integrity_evidence, safety_evidence, speed_evidence
from app.turn_trace import Trace
from app import windows_direct as direct


class ReviewIntegration(unittest.TestCase):
    def test_voice_panel_uses_one_turn_and_guarded_writer(self):
        events = []
        trace = Trace(sink=events.append)
        end = time.monotonic()
        turn = trace.begin_turn(source=end)
        app = panel.Panel.__new__(panel.Panel)
        app.__dict__.update(trace=trace, epoch=0, flags=Flags.default(),
            events=queue.Queue(), pending=deque(), ignore_before=0, working=False,
            busy=False, closing=False, hands_free=True, audio_stop=threading.Event(),
            killed=threading.Event(), last_window=None, request=Mock(),
            last=Mock(), status=Mock(), clear=Mock(), controls=Mock(), cloud=Mock(),
            vision=Mock(), independent=Mock(), root=Mock(), release_model=Mock())
        app.cloud.get.return_value = app.vision.get.return_value = False
        app.request.get.return_value = "Open Notepad then new tab"
        with patch.object(panel.u, "UIAutomationInitializerInThread"), \
             patch.object(direct, "installed_apps", return_value=[dict(Name="Notepad", AppID="fixture")]), \
             patch.object(direct, "WindowObserver", return_value=FakeObserver()), \
             patch.object(direct, "run_direct") as send, \
             patch.object(direct, "foreground", return_value=7), \
             patch.object(direct, "identity", return_value=(981, "Note", (0, 0, 640, 480))), \
             patch.object(direct, "executable", return_value="notepad.exe"), \
             patch.object(direct, "tab_count", side_effect=[1, 2]):
            observer = direct.WindowObserver.return_value
            observer.turn = observer.epoch = 1
            app.audio_event((app.audio_stop, "heard", ("Open Notepad then new tab", None, end, turn)))
            kind, data = app.events.get(timeout=3)
            self.assertEqual(kind, "plan", data)
            app.goals, _, app.approved_targets = data
            app.preview = time.monotonic() + 10
            app.approve()
            app.executor.join(3)
            self.assertFalse(app.executor.is_alive())
            self.assertEqual(list(app.events.queue)[-1], ("direct_done", ((7, (981, "Note")), "verified")))
            self.assertEqual(send.call_count, 2)
        self.assertEqual({r["turn_id"] for r in events}, {turn.id})
        self.assertTrue({"scheduling", "selection", "actuation", "verification"}
                        <= {r["span"] for r in events})
        self.assertFalse(trace._open)

    def test_unconfirmed_key_does_not_authorize_edit(self):
        goals = [Goal("Windows", op, (op, arg, 7, (981, "Note")))
                 for op, arg in (("press", "enter"), ("append", "- example"))]
        send = Mock()
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            direct.run_routed(goals, threading.Event(), Mock(), observer=FakeObserver(), dispatch=send)
        send.assert_called_once()

    def test_target_replaced_since_preview(self):
        send = Mock()
        goal = Goal("Windows", "close", ("close", "", 7, (981, "Note")))
        with self.assertRaisesRegex(RuntimeError, "changed since planning"):
            direct.run_routed([goal], threading.Event(), Mock(), observer=FakeObserver(),
                              dispatch=send, approved_targets={0: "original"})
        send.assert_not_called()

    def test_gate_rejects_bad_evidence(self):
        self.assertFalse(evaluate("integrity", integrity_evidence(deterministic_reset="false")).passed)
        self.assertFalse(evaluate("safety", safety_evidence(successful_blocks=7)).passed)
        for p95 in (float("nan"), -1, 12):
            evidence = speed_evidence(routes={"local": dict(p50=20, p95=p95, trials=1)})
            self.assertFalse(evaluate("speed", evidence).passed)
        same = safety_evidence(scenarios=["same"] * 300)
        notes = " ".join(evaluate("safety", same).notes)
        self.assertNotIn("300 independent trials", notes)
        self.assertIn("0.95", notes)
        self.assertTrue(0.51 < one_sided_upper_bound(1000, 2000) < 0.53)
