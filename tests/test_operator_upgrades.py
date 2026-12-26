"""Comprehensive unit & integration tests for operator upgrades:
1. Always-on SessionLog + monotonic panel-level turn IDs
2. Higher-model escalation / stuck fallback + DeskForge done gate + confirm_risky + voice dropdown/fallback
3. User-command priority fail-safe preemption (typed + voice, epoch guard, mic-off redirect)
4. Multi-turn composition / dictation continuity + single-request API drafting + send confirmation gate
"""
from __future__ import annotations

import gc
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

from cua_protocol import AgentAction, StepReceipt
from app.clarifier import Clarification
from app.cua_loop import RunResult
from app import desktop_operator as op
from app.voice_models import DESKTOP, PARAKEET, REALTIME


def _make_panel(test_case, *, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=None):
    root = tk.Tk()
    root.withdraw()
    patches = [
        patch.object(op, "EmergencyKey", return_value=MagicMock()),
        patch.object(op, "AgentCursor", return_value=MagicMock()),
        patch("app.windows_direct.installed_apps", return_value=[]),
        patch.object(op, "load_voice", return_value=MagicMock(device="cpu", close=lambda: None)),
        patch.object(op, "listen", side_effect=lambda e, s, *a, **k: s.wait(2)),
        patch.object(op, "foreground", return_value=0),
        patch.object(op, "capture_target", return_value=None),
        patch.object(op.Panel, "_init_memory", return_value=None),
    ]
    for p in patches:
        p.start()
    with patch.object(op.Panel, "speak"):
        panel = op.Panel(root, debug=debug, mode=mode, cloud_escalate=cloud_escalate)

    def cleanup():
        try:
            panel.close()
        except Exception:
            pass
        if panel.audio_thread and panel.audio_thread.is_alive():
            panel.audio_thread.join(2.0)
        if panel.executor and panel.executor.is_alive():
            panel.executor.join(2.0)
        try:
            for cb in root.tk.splitlist(root.tk.call("after", "info")):
                root.after_cancel(cb)
        except Exception:
            pass
        try:
            root.destroy()
        except Exception:
            pass
        for p in reversed(patches):
            try:
                p.stop()
            except Exception:
                pass
        gc.collect()

    test_case.addCleanup(cleanup)
    return root, panel


def _drain_log_queue(slog, timeout=0.3):
    items = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            item = slog.queue.get_nowait()
            if item is not None:
                items.append(item)
        except Exception:
            break
    return items


class AlwaysOnLoggingAndTurnIdTests(unittest.TestCase):
    def test_session_log_and_trace_active_without_activity_and_shared_on_open(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        self.assertIsNone(panel.activity)
        self.assertIsNotNone(panel.session_log)
        self.assertIsNotNone(panel.trace)
        panel.session_log.close()

        # Re-open with a mock session log so we can inspect queued entries deterministically.
        mock_log = MagicMock()
        mock_log.bars = (None, None)
        mock_log.status = "Saving logs"
        panel.session_log = mock_log
        panel.log("Command", "hello before debug")
        mock_log.queue.put.assert_called_once()
        entry = mock_log.queue.put.call_args.args[0]
        self.assertEqual(entry[1], "Command")
        self.assertEqual(entry[2], "hello before debug")

        # Opening Debug window attaches to existing session_log without taking ownership.
        panel.toggle_debug()
        self.assertIsNotNone(panel.activity)
        self.assertIs(panel.activity.history, mock_log)
        self.assertFalse(panel.activity._owns_history)

        # Destroying activity flushes session_log cleanly (WM_DELETE_WINDOW only minimizes Activity).
        panel.activity.finish_history(MagicMock(widget=panel.activity.win))
        mock_log.close.assert_called_once()

    def test_standalone_activity_owns_its_own_session_log(self):
        from app.activity_window import Activity

        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch("app.activity_window.SessionLog") as slog_cls:
            slog_cls.return_value.bars = (None, None)
            slog_cls.return_value.status = "Saving logs"
            act = Activity(root, lambda: None)
            self.assertTrue(act._owns_history)
            act.finish_history(MagicMock(widget=act.win))
            slog_cls.return_value.close.assert_called_once()

    def test_monotonic_turn_ids_across_typed_and_voice_turns(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        seen_turn_ids = []
        fake_runner = MagicMock()

        def fake_run(goal, **kwargs):
            seen_turn_ids.append(kwargs.get("turn_id_override"))
            return RunResult("done", goal, 1, (), "ok", turn_id=kwargs.get("turn_id_override", ""))

        fake_runner.run.side_effect = fake_run

        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            # Turn 1: typed
            panel._set_request_text("Click refresh")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

            # Turn 2: simulated voice turn created via panel.trace.begin_turn()
            v_turn = panel.trace.begin_turn()
            panel._set_request_text("Click save")
            panel.prepare(turn=v_turn, typed_override=False)
            panel.executor.join(3)
            panel.poll()

            # Turn 3: typed again
            panel._set_request_text("Click export")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

        self.assertEqual(seen_turn_ids, ["turn-1", "turn-2", "turn-3"])
        self.assertEqual(len(set(seen_turn_ids)), 3)


class EscalationAndAuditFixTests(unittest.TestCase):
    def test_cloud_checkbox_label_and_thread_safe_cache(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=True)
        self.assertTrue(panel._cloud_enabled_cached)
        self.assertTrue(panel._cloud_active())

        # Checkbox text communicates cloud re-routing across modes.
        cloud_opt_texts = [str(w.cget("text")) for w in panel.options]
        self.assertTrue(any("re-routing" in t.lower() or "complex" in t.lower() for t in cloud_opt_texts))

        # Off-thread read uses cached bool without touching tk.BooleanVar.get().
        calls = []
        orig_get = panel.cloud.get
        panel.cloud.get = lambda: (calls.append(threading.get_ident()), orig_get())[1]

        out = []
        t = threading.Thread(target=lambda: out.append(panel._cloud_active()))
        t.start()
        t.join(2)
        self.assertEqual(out, [True])
        self.assertEqual(calls, [])

        panel.cloud.set(False)
        self.assertFalse(panel._cloud_enabled_cached)
        calls.clear()  # set() triggers main-thread trace_add("write") callback.
        out.clear()
        t = threading.Thread(target=lambda: out.append(panel._cloud_active()))
        t.start()
        t.join(2)
        self.assertEqual(out, [False])
        self.assertEqual(calls, [])

    def test_deskforge_proactive_escalation_keeps_local_warm_and_speaks_intro(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=True)
        local_backend = MagicMock()
        panel._cua_backend = local_backend
        panel._cua_backend_mode = op.MODE_DESKFORGE
        esc_tts = MagicMock()
        panel._escalated_tts = esc_tts

        seen = {}
        esc_runner = MagicMock()

        def fake_esc_run(goal, **kwargs):
            seen["goal"] = goal
            seen["kwargs"] = kwargs
            return RunResult("done", goal, 2, (), "Hi, I am AakashDive!")

        esc_runner.run.side_effect = fake_esc_run
        local_runner = MagicMock()

        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner) as esc_mock, \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner) as local_mock:
            panel._set_request_text("Introduce yourself")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

        esc_mock.assert_called_once()
        local_mock.assert_not_called()
        self.assertTrue(seen["kwargs"]["include_ui"])
        self.assertGreaterEqual(seen["kwargs"]["max_steps"], 15)
        self.assertIn("AakashDive", seen["goal"])
        # Local DeskForge backend remains warm & unclosed!
        local_backend.close.assert_not_called()
        self.assertIs(panel._cua_backend, local_backend)
        # Self-intro triggers TTS summary.
        esc_tts.speak.assert_called_once()

    def test_deskforge_paint_escalates_only_when_cloud_enabled_and_key_present(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=True)
        esc_runner = MagicMock()
        esc_runner.run.return_value = RunResult("done", "paint", 6, (), "Drew sunset")
        local_runner = MagicMock()
        local_runner.run.return_value = RunResult("done", "paint", 2, (), "Local done")

        # Enabled + key -> escalated with include_ui=True, max_steps=20
        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner) as esc_mock, \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner) as local_mock:
            panel._set_request_text("Paint a sunset")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        esc_mock.assert_called_once()
        local_mock.assert_not_called()
        self.assertTrue(esc_runner.run.call_args.kwargs["include_ui"])
        self.assertEqual(esc_runner.run.call_args.kwargs["max_steps"], 20)

        # Disabled -> stays on local DeskForge with include_ui=False
        panel.cloud.set(False)
        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner) as esc_mock, \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner) as local_mock:
            panel._set_request_text("Paint a house")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        esc_mock.assert_not_called()
        local_mock.assert_called_once()
        self.assertFalse(local_runner.run.call_args.kwargs["include_ui"])

    def test_stuck_fallback_triggers_once_for_stuck_and_never_for_stopped(self):
        _, panel = _make_panel(self, mode=op.MODE_LOCAL_CUA, debug=False, cloud_escalate=True)
        receipts = (
            StepReceipt(AgentAction("click", x=100, y=100), "unchanged", detail="NO_CHANGE"),
            StepReceipt(AgentAction("click", x=100, y=100), "unchanged", detail="NO_CHANGE"),
            StepReceipt(AgentAction("scroll", dy=-3), "unchanged", detail="NO_CHANGE"),
        )
        local_runner = MagicMock()
        local_runner.run.return_value = RunResult("stuck", "Open export panel", 3, receipts, "Stuck")
        esc_runner = MagicMock()
        esc_runner.run.return_value = RunResult("done", "Open export panel", 2, (), "Export opened")

        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner) as esc_mock:
            panel._set_request_text("Open export panel")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

        esc_mock.assert_called_once()
        esc_goal = esc_runner.run.call_args.args[0]
        self.assertIn("Recent attempts:", esc_goal)
        self.assertIn("scroll -> unchanged", esc_goal)

        # status == "stopped" MUST NEVER trigger stuck fallback!
        local_runner.run.return_value = RunResult("stopped", "Open export panel", 1, (), "Stopped")
        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner) as esc_mock:
            panel._set_request_text("Open export panel")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        esc_mock.assert_not_called()

    def test_deskforge_enables_done_gate_and_wires_confirm_risky(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        panel._cua_backend = MagicMock(no_mmproj_offload=False)
        panel._cua_perception = MagicMock()

        with patch("app.cua_loop.CuaRunner") as runner_cls, \
             patch("app.desktop_actuator.DesktopActuator") as act_cls:
            panel._make_cua_runner(op.MODE_DESKFORGE, None)

        self.assertTrue(runner_cls.call_args.kwargs.get("enable_done_gate"))
        confirm_cb = act_cls.call_args.kwargs.get("confirm_risky")
        self.assertIsNotNone(confirm_cb)

        # First call returns False & records reason (never silently clicks Send).
        self.assertFalse(confirm_cb(AgentAction("click", x=500, y=500), "Click Send"))
        self.assertEqual(panel._last_risky_reason, "Click Send")

        # When worker returns blocked after confirm_risky, poll() shows Clarification banner.
        panel.events.put(("cua_done", RunResult("blocked", "Click Send", 1, (), "Click Send")))
        panel.poll()
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._pending_clarification.clarification.reason, "confirm_risky")

        # User clicks/types "yes" -> approves once, then resets.
        fake_runner = MagicMock()
        def run_with_confirm(goal, **kwargs):
            self.assertTrue(confirm_cb(AgentAction("click", x=500, y=500), "Click Send"))
            self.assertFalse(confirm_cb(AgentAction("click", x=500, y=500), "Click Delete"))
            return RunResult("done", goal, 1, (), "Sent")
        fake_runner.run.side_effect = run_with_confirm

        panel._set_request_text("yes")
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

    def test_voice_dropdown_hides_uninstalled_parakeet_and_handles_voice_fallback(self):
        with patch.object(op, "available_voice_models", return_value=(DESKTOP, REALTIME)):
            _, panel = _make_panel(self, mode=op.MODE_MISTRAL, debug=False)
            voice_values = tuple(panel.selectors[0].cget("values"))
            self.assertNotIn(PARAKEET, voice_values)
            self.assertIn(REALTIME, voice_values)
            self.assertIn(DESKTOP, voice_values)

            # Voxtral transient fallback switches to DESKTOP and restarts audio without aborting.
            panel.hands_free = True
            panel.audio_stop = threading.Event()
            with patch.object(panel, "start_audio") as restart_mock, \
                 patch.object(panel, "_release_warm_voice") as rel_mock:
                panel.audio_event((panel.audio_stop, "voice_fallback", "WebSocket timeout"))
            self.assertEqual(panel.voice_name.get(), DESKTOP)
            rel_mock.assert_called_once()
            restart_mock.assert_called_once()

    def test_start_audio_logs_actual_resolved_stt_device(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        logged = []
        panel.log = lambda kind, msg, turn=None: logged.append((kind, msg))
        loaded_engine = MagicMock(device="cpu", close=lambda: None)

        with patch.object(panel, "_plan_stt", return_value=("cuda", "headroom")), \
             patch.object(op, "load_voice", return_value=loaded_engine), \
             patch.object(op, "listen", side_effect=lambda e, s, *a, **k: None):
            panel.hands_free = True
            panel.start_audio()
            panel.audio_thread.join(2)

        self.assertTrue(any(k == "Route" and "STT active -> cpu" in m for k, m in logged))


class PreemptionFailSafeTests(unittest.TestCase):
    def test_input_stays_enabled_during_execution_and_controls_default_still_disables(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        # Direct controls(True) with default keep_input=False still disables (test_minimal_ui contract).
        panel.controls(True)
        self.assertEqual(str(panel.request.cget("state")), "disabled")
        panel.controls(False)
        self.assertEqual(str(panel.request.cget("state")), "normal")

        # During prepare(), request & send button stay ENABLED for fail-safe preemption!
        started = threading.Event()
        release = threading.Event()
        fake_runner = MagicMock()

        def blocking_run(goal, **kwargs):
            started.set()
            release.wait(3)
            return RunResult("stopped", goal, 1, (), "Stopped")
        fake_runner.run.side_effect = blocking_run

        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel._set_request_text("Click slow button")
            panel.prepare(typed_override=True)
            self.assertTrue(started.wait(2))
            self.assertTrue(panel.working)
            self.assertEqual(str(panel.request.cget("state")), "normal")
            self.assertEqual(str(panel._send_btn.cget("state")), "normal")
            self.assertEqual(str(panel.review.cget("state")), "disabled")
            release.set()
            panel.executor.join(3)
            panel.poll()

    def test_typed_stop_only_cancels_without_queueing(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        started = threading.Event()
        cancelled = threading.Event()
        fake_runner = MagicMock()

        def blocking_run(goal, **kwargs):
            started.set()
            if kwargs["stop"].wait(3):
                cancelled.set()
            return RunResult("stopped", goal, 1, (), "Stopped")
        fake_runner.run.side_effect = blocking_run

        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel._set_request_text("Click something slow")
            panel.prepare(typed_override=True)
            self.assertTrue(started.wait(2))
            old_epoch = panel.epoch

            panel._set_request_text("stop")
            panel.submit_text()
            self.assertTrue(cancelled.wait(2))
            self.assertFalse(panel._preempt.has_pending)
            self.assertFalse(panel._preempt.is_current(old_epoch))
            panel.executor.join(3)
            panel.poll()

        self.assertFalse(panel.working)
        self.assertEqual(panel.status.cget("text"), "Stopped.")

    def test_typed_preemption_redirects_even_when_mic_off_and_discards_stale_epoch(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        panel.hands_free = False  # Mic Off!
        first_started = threading.Event()
        first_cancelled = threading.Event()
        goals_seen = []

        def fake_run(goal, **kwargs):
            goals_seen.append(goal)
            if goal == "Click first slow thing":
                first_started.set()
                if kwargs["stop"].wait(3):
                    first_cancelled.set()
                # Simulate stale completion result from old epoch
                return RunResult("done", goal, 1, (), "STALE_RESULT")
            return RunResult("done", goal, 1, (), "NEW_RESULT")

        fake_runner = MagicMock()
        fake_runner.run.side_effect = fake_run

        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel._set_request_text("Click first slow thing")
            panel.prepare(typed_override=True)
            self.assertTrue(first_started.wait(2))
            old_executor = panel.executor

            # Preempt via typed command while Mic is OFF.
            panel._set_request_text("Click second urgent thing")
            panel.submit_text()
            self.assertTrue(first_cancelled.wait(2))
            old_executor.join(3)

            # First poll discards stale epoch event AND immediately dispatches new command!
            panel.poll()
            self.assertIsNotNone(panel.executor)
            self.assertIsNot(panel.executor, old_executor)
            panel.executor.join(3)
            # Second poll receives NEW_RESULT.
            panel.poll()

        self.assertEqual(goals_seen, ["Click first slow thing", "Click second urgent thing"])
        self.assertEqual(panel.status.cget("text"), "NEW_RESULT")
        self.assertNotIn("STALE", panel.status.cget("text"))


class CompositionContinuityTests(unittest.TestCase):
    def test_composition_draft_rewrite_undo_readback_send_gate_and_escape(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=True)
        voice_eng = MagicMock()
        panel._warm_voice = voice_eng

        fake_target = (12345, (100, "Untitled - Notepad"))
        gen_calls = []

        def fake_gen(instruction, **kwargs):
            gen_calls.append((instruction, kwargs))
            if "shorter" in instruction.lower():
                return "Hi Alex, demo is ready.", {"used_cloud": True, "model": "mistral-large-latest"}
            return "Hi Alex, I wanted to share a quick update that our live demo is ready.", {
                "used_cloud": True,
                "model": "mistral-large-latest",
            }

        direct_calls = []

        def fake_direct(text, target, stop, *, replace_all=False, chat_safe=False):
            direct_calls.append((text, replace_all, chat_safe))
            return True

        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "capture_target", return_value=fake_target), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(op, "generate_composed_text", side_effect=fake_gen), \
             patch.object(panel, "_extract_target_identity", return_value=(12345, "notepad.exe", "Untitled - Notepad")), \
             patch.object(panel, "_deliver_text_direct", side_effect=fake_direct):
            # 1) Start high-intelligence email draft (target_hint="Alex" routes through CUA first, never blind direct typing!)
            esc_runner = MagicMock()
            esc_runner.run.return_value = RunResult("done", "draft", 1, (), "Typed draft")
            with patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner):
                panel._set_request_text("Draft a professional email to Alex about the demo")
                panel.prepare(typed_override=True)
                panel.executor.join(3)
                panel.poll()
            self.assertTrue(panel._composition.active)
            voice_eng.set_dictation_mode.assert_called_with(True)
            self.assertEqual(len(gen_calls), 1)
            self.assertIn("stop", gen_calls[0][1])
            self.assertIn("register_abort", gen_calls[0][1])
            self.assertEqual(len(direct_calls), 0)  # no blind direct typing when target_hint is set!
            self.assertIn("quick update", esc_runner.run.call_args.args[0])

            # 2) Rewrite follow-up -> single-request API escalation + replace_all=True
            panel._set_request_text("make it shorter")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
            self.assertEqual(len(gen_calls), 2)
            self.assertEqual(direct_calls[-1][0], "Hi Alex, demo is ready.")
            self.assertEqual(direct_calls[-1][1], True)

            # 3) Undo restores previous version
            panel._set_request_text("undo")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
            self.assertIn("quick update", direct_calls[-1][0])
            self.assertEqual(direct_calls[-1][1], True)

            # 4) Read back displays current draft without exiting composition
            panel._set_request_text("read it back")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
            self.assertTrue(panel._composition.active)
            self.assertIn("quick update", panel.status.cget("text"))

            # 5) "send it" MUST ALWAYS gate via explicit confirmation Clarification (never auto-send!)
            panel._set_request_text("send it")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
            self.assertIsNotNone(panel._pending_clarification)
            self.assertEqual(panel._pending_clarification.clarification.reason, "confirm_send_draft")
            self.assertTrue(panel._composition.active)

            # Cancelling keeps the draft intact.
            panel._set_request_text("no")
            panel.prepare(typed_override=True)
            self.assertTrue(panel._composition.active)
            self.assertIn("draft kept", panel.status.cget("text").lower())

            # 6) Explicit desktop command escapes composition cleanly & disables dictation mode
            fake_runner = MagicMock()
            fake_runner.run.return_value = RunResult("done", "open calculator", 1, (), "Opened Calculator")
            with patch.object(panel, "_assess_clarification", return_value=None), \
                 patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
                panel._set_request_text("open calculator")
                panel.prepare(typed_override=True)
                panel.executor.join(3)
                panel.poll()
            self.assertFalse(panel._composition.active)
            voice_eng.set_dictation_mode.assert_called_with(False)

    def test_chat_app_verbatim_dictation_uses_cua_on_start_and_chat_safe_on_followup(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=False)
        direct_calls = []
        local_runner = MagicMock()
        local_runner.run.return_value = RunResult("done", "dictate", 1, (), "Typed in chat")

        def fake_direct(text, target, stop, *, replace_all=False, chat_safe=False):
            direct_calls.append((text, replace_all, chat_safe))
            return True

        with patch.object(op, "capture_target", return_value=(999, (200, "WhatsApp"))), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_extract_target_identity", return_value=(999, "whatsapp.exe", "WhatsApp")), \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner), \
             patch.object(panel, "_deliver_text_direct", side_effect=fake_direct):
            # Initial start on WhatsApp routes through CUA (never blind keystrokes on chat list).
            panel._set_request_text("Dictate hello there how are you doing today")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
            self.assertTrue(panel._composition.active)
            self.assertTrue(panel._composition.is_chat_app)
            self.assertEqual(len(direct_calls), 0)
            self.assertEqual(local_runner.run.call_count, 1)

            # Follow-up continuation in focused chat compose box uses chat_safe=True.
            panel._set_request_text("add see you at five")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

        self.assertEqual(len(direct_calls), 1)
        self.assertTrue(direct_calls[0][2])  # chat_safe=True!

    def test_cloud_drafting_unavailable_never_types_raw_instruction_or_overwrites_draft(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=False)
        local_runner = MagicMock()
        local_runner.run.return_value = RunResult("done", "reply", 1, (), "Handled by CUA")
        direct_mock = MagicMock(return_value=True)

        # 1) Start with used_cloud=False clears comp & falls through to original goal (never raw text typing).
        with patch.object(op, "capture_target", return_value=(123, (100, "Untitled - Notepad"))), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_extract_target_identity", return_value=(123, "notepad.exe", "Untitled - Notepad")), \
             patch.object(op, "generate_composed_text", return_value=("Draft an email to Bob", {"used_cloud": False, "reason": "cloud_disabled"})), \
             patch.object(panel, "_ensure_cua_runner", return_value=local_runner), \
             patch.object(panel, "_deliver_text_direct", direct_mock):
            panel._set_request_text("Draft an email to Bob")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        self.assertFalse(panel._composition.active)
        direct_mock.assert_not_called()
        self.assertEqual(local_runner.run.call_args.args[0], "Draft an email to Bob")

        # 2) Rewrite with used_cloud=False preserves existing draft without typing or overwriting.
        panel._composition.start(kind="email", target_hwnd=123, target_app_exe="notepad.exe", target_title="Untitled - Notepad")
        panel._composition.record_text("Existing careful draft.")
        with patch.object(op, "capture_target", return_value=(123, (100, "Untitled - Notepad"))), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_extract_target_identity", return_value=(123, "notepad.exe", "Untitled - Notepad")), \
             patch.object(op, "generate_composed_text", return_value=("make it shorter", {"used_cloud": False, "reason": "http_500"})), \
             patch.object(panel, "_deliver_text_direct", direct_mock):
            panel._set_request_text("make it shorter")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        self.assertEqual(panel._composition.text, "Existing careful draft.")
        direct_mock.assert_not_called()
        self.assertIn("unavailable", panel.status.cget("text").lower())

    def test_confirm_send_draft_approves_risky_once_and_no_double_prompt(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=False)
        panel._composition.start(kind="email", target_hwnd=555, target_app_exe="chrome.exe", target_title="Gmail")
        panel._composition.record_text("Hi team, ready to ship.")
        clar = Clarification(
            question="Send this email?",
            original_goal="send it",
            suggested_rewrite="confirm send draft",
            reason="confirm_send_draft",
        )
        panel._set_clarification(clar)
        fake_runner = MagicMock()

        def run_send(goal, **kwargs):
            # Must succeed on first risky gate check without re-prompting!
            self.assertTrue(panel._confirm_risky_cb(AgentAction("click", x=100, y=100), "Click Send"))
            return RunResult("done", goal, 1, (), "Email sent")

        fake_runner.run.side_effect = run_send
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel._set_request_text("yes")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()
        self.assertFalse(panel._composition.active)
        self.assertFalse(panel._approved_risky_once)
        self.assertEqual(panel.status.cget("text"), "Email sent")

    def test_barge_in_kill_abort_hooks_and_idle_composition_cue(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=False)
        # 1) Barge-in fires registered CancellationToken abort hooks immediately.
        token = panel._preempt.begin_execution()
        barge_aborted = threading.Event()
        token.register_abort(barge_aborted.set)
        panel.hands_free = True
        panel.audio_stop = threading.Event()
        panel.working = True
        panel.stop = token.event
        panel.audio_event((panel.audio_stop, "barge_in", None))
        self.assertTrue(barge_aborted.is_set())

        # 2) next_turn idle status shows active composition cue.
        panel.working = False
        panel.pending.clear()
        panel._composition.start(kind="email", target_hwnd=1, target_app_exe="notepad.exe", target_title="Notepad")
        panel._composition.record_text("Hello world")
        panel.next_turn()
        self.assertIn("Composing email (11 chars)", panel.status.cget("text"))

        # 3) kill() fires CancellationToken abort hooks immediately.
        token2 = panel._preempt.begin_execution()
        kill_aborted = threading.Event()
        token2.register_abort(kill_aborted.set)
        panel.kill("test")
        self.assertTrue(kill_aborted.is_set())

    def test_no_focused_editor_routes_generated_text_through_cua_without_sending(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False, cloud_escalate=True)
        esc_runner = MagicMock()
        esc_runner.run.return_value = RunResult("done", "draft", 2, (), "Typed draft")

        with patch.object(op, "configured_key", return_value="sk-test"), \
             patch.object(op, "capture_target", return_value=(50, (300, "Program Manager"))), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(
                 op,
                 "generate_composed_text",
                 return_value=("Exact drafted body text.", {"used_cloud": True, "model": "mistral-large-latest"}),
             ), \
             patch.object(panel, "_extract_target_identity", return_value=(50, "explorer.exe", "Program Manager")), \
             patch.object(panel, "_ensure_escalated_runner", return_value=esc_runner):
            panel._set_request_text("Draft an email to Sam about launch")
            panel.prepare(typed_override=True)
            panel.executor.join(3)
            panel.poll()

        cua_goal = esc_runner.run.call_args.args[0]
        self.assertIn("Exact drafted body text.", cua_goal)
        self.assertIn("without sending", cua_goal.lower())


if __name__ == "__main__":
    unittest.main()
