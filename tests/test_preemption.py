"""Unit tests for app/preemption.py and mid-step preemption gates in CuaRunner/DesktopActuator."""
from __future__ import annotations

import threading
import unittest
from unittest.mock import Mock

import cua_protocol as P
from app.cua_loop import CuaRunner
from app.desktop_actuator import DesktopActuator
from app.preemption import (
    CancellationToken,
    PreemptionController,
    PriorityCommand,
    is_stop_only_command,
)


def _sample_obs(goal: str = "Test") -> P.AgentObservation:
    frame = P.ScreenFrame("", 640, 360, (0, 0, 1000, 1000), dpi_scale=1.0, phash="0000000000000000")
    return P.AgentObservation(
        turn_id="t1",
        epoch=1,
        step=1,
        max_steps=10,
        goal=goal,
        app_exe="notepad.exe",
        window_title="Notepad",
        cursor_norm=(500, 500),
        frame=frame,
        hwnd=101,
    )


class CancellationTokenTests(unittest.TestCase):
    def test_cancel_runs_hooks_once_and_ignores_hook_errors(self):
        tok = CancellationToken(epoch=3)
        self.assertEqual(tok.epoch, 3)
        self.assertFalse(tok.is_cancelled)
        self.assertFalse(tok.event.is_set())

        called = []

        def bad_hook():
            called.append("bad")
            raise RuntimeError("socket closed")

        tok.register_abort(bad_hook)
        tok.register_abort(lambda: called.append("good"))
        tok.cancel("user_stop")

        self.assertTrue(tok.is_cancelled)
        self.assertTrue(tok.event.is_set())
        self.assertEqual(tok.reason, "user_stop")
        self.assertEqual(called, ["bad", "good"])

        # Idempotent: second cancel does not re-run hooks or overwrite reason.
        tok.cancel("other")
        self.assertEqual(tok.reason, "user_stop")
        self.assertEqual(called, ["bad", "good"])

        # Registering after cancellation runs immediately.
        tok.register_abort(lambda: called.append("late"))
        self.assertEqual(called, ["bad", "good", "late"])


class PreemptionControllerTests(unittest.TestCase):
    def test_latest_command_wins_and_epoch_invalidated(self):
        ctrl = PreemptionController()
        t1 = ctrl.begin_execution(1)
        self.assertTrue(ctrl.is_current(1))
        self.assertFalse(ctrl.has_pending)
        self.assertIs(ctrl.active_token, t1)

        aborted = []
        t1.register_abort(lambda: aborted.append("t1"))

        cmd1 = PriorityCommand(text="Open Notepad", source="voice")
        cmd2 = PriorityCommand(text="Open Paint", source="text")
        ctrl.preempt(cmd1)
        self.assertTrue(t1.is_cancelled)
        self.assertEqual(aborted, ["t1"])
        self.assertFalse(ctrl.is_current(1))
        self.assertTrue(ctrl.has_pending)

        # Second command supersedes the first pending command.
        ctrl.preempt(cmd2)
        popped = ctrl.pop_next()
        self.assertIsNotNone(popped)
        self.assertEqual(popped.text, "Open Paint")
        self.assertEqual(popped.source, "text")
        self.assertIsNone(ctrl.pop_next())
        self.assertFalse(ctrl.has_pending)

        t2 = ctrl.begin_execution(2)
        self.assertFalse(ctrl.is_current(1))
        self.assertTrue(ctrl.is_current(2))
        self.assertIs(ctrl.active_token, t2)

    def test_cancel_only_clears_pending_and_stops_active(self):
        ctrl = PreemptionController()
        tok = ctrl.begin_execution(5)
        ctrl.preempt(PriorityCommand(text="Open Brave"))
        ctrl.cancel_only("stop_button")
        self.assertTrue(tok.is_cancelled)
        self.assertIsNone(ctrl.pop_next())
        self.assertFalse(ctrl.is_current(5))


class StopOnlyCommandTests(unittest.TestCase):
    def test_stop_only_positives(self):
        for s in (
            "stop",
            "Stop!",
            "stop it",
            "stop that now",
            "please stop",
            "cancel",
            "cancel that",
            "abort",
            "halt",
            "pause",
            "never mind",
            "nevermind",
            "forget it",
            "hey stop please",
        ):
            with self.subTest(text=s):
                self.assertTrue(is_stop_only_command(s), f"Expected stop-only: {s!r}")

    def test_stop_only_negatives(self):
        for s in (
            "",
            "open notepad",
            "stop the music on YouTube",
            "play non-stop jazz",
            "type stop",
            "cancel my subscription",
            "close the window",
            "introduce yourself",
        ):
            with self.subTest(text=s):
                self.assertFalse(is_stop_only_command(s), f"False positive stop-only: {s!r}")


class MidStepPreemptionGatesTests(unittest.TestCase):
    def test_cua_runner_aborts_before_decide_and_actuate_and_on_stream(self):
        # 1) Stop set during perception -> decide never called.
        stop1 = threading.Event()
        perc1 = Mock()
        def cap1(g, **kw):
            stop1.set()
            return _sample_obs(g)
        perc1.capture.side_effect = cap1
        perc1.reset.return_value = None
        backend1 = Mock()
        act1 = DesktopActuator(driver=Mock(), cursor_hide_settle_s=0.0)
        res1 = CuaRunner(perc1, act1, backend1).run("Do work", stop=stop1)
        self.assertEqual(res1.status, "stopped")
        backend1.decide.assert_not_called()

        # 2) Stop set during streamed action -> cancel_inflight called, second action skipped.
        stop2 = threading.Event()
        perc2 = Mock()
        perc2.capture.return_value = _sample_obs()
        perc2.reset.return_value = None
        driver2 = Mock()
        driver2.foreground_hwnd.return_value = 101
        act2 = DesktopActuator(driver=driver2, cursor_hide_settle_s=0.0)
        backend2 = Mock()
        def decide2(obs, stop, on_action=None):
            a1 = P.AgentAction("click", x=100, y=100)
            a2 = P.AgentAction("click", x=200, y=200)
            on_action(a1)
            stop2.set()
            on_action(a2)
            return [a1, a2]
        backend2.decide.side_effect = decide2
        res2 = CuaRunner(perc2, act2, backend2, streaming_dispatch=True).run("Two clicks", stop=stop2)
        self.assertEqual(res2.status, "stopped")
        self.assertEqual(driver2.click.call_count, 1)
        backend2.cancel_inflight.assert_called()

    def test_actuator_checks_stop_after_quick_probe_and_before_driver(self):
        stop = threading.Event()
        driver = Mock()
        driver.foreground_hwnd.return_value = 101

        def probe(**kw):
            stop.set()
            return Mock(thumb_gray=None)

        act = DesktopActuator(driver=driver, quick_probe_fn=probe, cursor_hide_settle_s=0.0)
        rec = act.execute(P.AgentAction("click", x=500, y=500), _sample_obs(), stop)
        self.assertEqual(rec.status, "stopped")
        driver.click.assert_not_called()

    def test_actuator_forwards_chat_safe_newlines_gracefully(self):
        seen_kw = {}
        driver = Mock()
        driver.foreground_hwnd.return_value = 101

        def fake_type(text, *, hwnd, stop, tolerance, allow_focus_transition=False, is_secret=False, chat_safe_newlines=False):
            seen_kw["text"] = text
            seen_kw["chat_safe_newlines"] = chat_safe_newlines

        driver.type_text = fake_type
        act = DesktopActuator(driver=driver, cursor_hide_settle_s=0.0)
        rec = act.execute(
            P.AgentAction("type", text="hello\nworld"),
            _sample_obs(),
            threading.Event(),
            verify_settle=False,
            chat_safe_newlines=True,
        )
        self.assertEqual(rec.status, "ok")
        self.assertEqual(seen_kw, {"text": "hello\nworld", "chat_safe_newlines": True})

        # Legacy driver without chat_safe_newlines param still works.
        legacy_driver = Mock()
        legacy_driver.foreground_hwnd.return_value = 101
        legacy_calls = []

        def legacy_type(text, *, hwnd, stop, tolerance):
            legacy_calls.append(text)

        legacy_driver.type_text = legacy_type
        act_legacy = DesktopActuator(driver=legacy_driver, cursor_hide_settle_s=0.0)
        rec_legacy = act_legacy.execute(
            P.AgentAction("type", text="hi\nthere"),
            _sample_obs(),
            threading.Event(),
            verify_settle=False,
            chat_safe_newlines=True,
        )
        self.assertEqual(rec_legacy.status, "ok")
        self.assertEqual(legacy_calls, ["hi\nthere"])


if __name__ == "__main__":
    unittest.main()
