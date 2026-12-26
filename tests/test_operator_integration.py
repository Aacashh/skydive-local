"""Integration tests for app/desktop_operator.py Phase 2 wiring (all mocked/offline)."""
from __future__ import annotations

import gc
import sys
from functools import partial
from pathlib import Path
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

from cua_protocol import AgentAction, AgentObservation, StepReceipt, UiNode
from app.cua_loop import RunResult
from app import desktop_operator as op
from app.desktop_perception import (
    DESKFORGE_CPU_VIT_PROFILE,
    DESKFORGE_VISION_PROFILE,
    LOCAL_9B_VISION_PROFILE,
    MISTRAL_VISION_PROFILE,
)
from app.memory_consolidator import ExplicitCommand
from app.voice_models import DESKTOP


def _make_panel(test_case, *, mode=op.MODE_LEGACY, debug=False, patch_memory=True, patch_backends=True):
    root = tk.Tk()
    root.withdraw()
    patches = [
        patch.object(op, "EmergencyKey", return_value=MagicMock()),
        patch.object(op, "AgentCursor", return_value=MagicMock()),
        patch("app.windows_direct.installed_apps", return_value=[]),
        patch.object(op, "load_voice", return_value=MagicMock(device="cpu", close=lambda: None)),
        patch.object(op, "listen", side_effect=lambda e, s, *a, **k: s.wait(2)),
    ]
    if patch_backends:
        patches.extend([
            patch("backends.deskforge.DeskForgePolicy", return_value=MagicMock(no_mmproj_offload=False, multimodal=True)),
            patch("backends.local_9b_cua.Local9BPolicy", return_value=MagicMock(multimodal=True)),
            patch("backends.mistral_cua.MistralRealtimePolicy", return_value=MagicMock()),
            patch("app.desktop_perception.DesktopPerception", return_value=MagicMock()),
        ])
    if patch_memory:
        patches.append(patch.object(op.Panel, "_init_memory", return_value=None))
    for p in patches:
        p.start()

    # Tests that need audio start it explicitly after installing their fixtures.
    with patch.object(op.Panel, "speak"):
        panel = op.Panel(root, debug=debug, mode=mode)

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


class DesktopOperatorIntegrationTests(unittest.TestCase):
    def test_operator_windows_hidden_during_input_and_restored_on_exit(self):
        from app.window_cloak import is_capture_excluded, top_level_hwnd
        from app.windows_observer import is_visible

        # 1) When WDA_EXCLUDEFROMCAPTURE is active (default on Win10/11), both HUD
        #    and Debug UI are invisible to model captures and stay hovering without flicker.
        root, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=True)
        panel.abort()
        root.deiconify()
        root.update_idletasks()
        windows = [top_level_hwnd(win) for win in (root, panel.activity.win)]
        def visible():
            return [bool(is_visible(hwnd)) for hwnd in windows]
        self.assertEqual(visible(), [True, True])
        if panel.hud_capture_excluded and panel.activity.capture_excluded:
            self.assertTrue(is_capture_excluded(windows[0]))
            self.assertTrue(is_capture_excluded(windows[1]))
            seen = []
            panel.request.delete("1.0", "end")
            panel.request.insert("1.0", "scroll down")
            with patch.object(op, "run_window_command", side_effect=lambda *a, **k: (seen.append(visible()), "ok")[1]):
                panel.prepare()
                panel.executor.join(3)
                panel.poll()
            self.assertEqual(seen, [[True, True]])
            self.assertEqual(visible(), [True, True])

        # 2) Fallback: when capture exclusion is unavailable, non-excluded windows hide
        #    during execution and restore cleanly on success, error, and cancel.
        panel.hud_capture_excluded = False
        panel.activity.capture_excluded = False
        for outcome in ("success", "error", "cancel"):
            seen = []
            def dispatch(text, target, stop, **kwargs):
                seen.append(visible())
                if outcome == "cancel":
                    stop.set()
                if outcome == "error":
                    raise RuntimeError("test")
                return "ok"
            panel.request.delete("1.0", "end")
            panel.request.insert("1.0", "scroll down")
            with patch.object(op, "run_window_command", side_effect=dispatch):
                panel.prepare()
                panel.executor.join(3)
                panel.poll()
            self.assertEqual(seen, [[False, False]])
            self.assertEqual(visible(), [True, True])

    def test_debug_default_voice_is_desktop(self):
        _, panel = _make_panel(self, mode=op.MODE_LEGACY, debug=True)
        self.assertEqual(panel.voice_name.get(), DESKTOP)

    def test_vision_profile_selection_and_cloud_memory_privacy(self):
        _, panel = _make_panel(self, mode=op.MODE_LEGACY, debug=False, patch_backends=False)
        panel._memory_retriever = MagicMock()
        panel._memory_consolidator = MagicMock()
        stop = threading.Event()

        with patch("app.desktop_perception.DesktopPerception") as perc_cls, \
             patch("app.cua_loop.CuaRunner") as runner_cls, \
             patch("app.desktop_actuator.DesktopActuator"):
            # 1) Mistral Realtime -> MISTRAL_VISION_PROFILE + allow_personal_memory=False
            with patch("backends.mistral_cua.MistralRealtimePolicy") as m_cls, \
                 patch.object(op, "configured_key", return_value="test-key"):
                panel._ensure_cua_runner(op.MODE_MISTRAL, stop, None)
                self.assertIs(perc_cls.call_args.kwargs["profile"], MISTRAL_VISION_PROFILE)
                self.assertFalse(runner_cls.call_args.kwargs["allow_personal_memory"])
                self.assertIs(runner_cls.call_args.kwargs["memory_retriever"], panel._memory_retriever)

            # 2) Local 9B -> LOCAL_9B_VISION_PROFILE + allow_personal_memory=True
            with patch("backends.local_9b_cua.Local9BPolicy"):
                panel._ensure_cua_runner(op.MODE_LOCAL_CUA, stop, None)
                self.assertIs(perc_cls.call_args.kwargs["profile"], LOCAL_9B_VISION_PROFILE)
                self.assertTrue(runner_cls.call_args.kwargs["allow_personal_memory"])

            # 3) DeskForge GPU mmproj -> DESKFORGE_VISION_PROFILE
            with patch("backends.deskforge.DeskForgePolicy") as df_cls:
                df_cls.return_value.no_mmproj_offload = False
                panel._ensure_cua_runner(op.MODE_DESKFORGE, stop, None)
                self.assertIs(perc_cls.call_args.kwargs["profile"], DESKFORGE_VISION_PROFILE)
                self.assertTrue(runner_cls.call_args.kwargs["allow_personal_memory"])

            # 4) DeskForge CPU ViT -> DESKFORGE_CPU_VIT_PROFILE
            panel.release_cua_workers()
            with patch("backends.deskforge.DeskForgePolicy") as df_cls:
                df_cls.return_value.no_mmproj_offload = True
                panel._ensure_cua_runner(op.MODE_DESKFORGE, stop, None)
                self.assertIs(perc_cls.call_args.kwargs["profile"], DESKFORGE_CPU_VIT_PROFILE)

            # 5) Memory toggle off passes None to CuaRunner
            panel.memory_enabled.set(False)
            panel._ensure_cua_runner(op.MODE_DESKFORGE, stop, None)
            self.assertIsNone(runner_cls.call_args.kwargs["memory_retriever"])
            self.assertIsNone(runner_cls.call_args.kwargs["memory_consolidator"])

    def test_cua_worker_uses_com_sta_and_deskforge_skips_ui_scan(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        sta_entered = threading.Event()
        sta_exited = threading.Event()
        run_kwargs = {}

        class FakeSta:
            def __enter__(self):
                sta_entered.set()
                return self

            def __exit__(self, *exc):
                sta_exited.set()

        fake_runner = MagicMock()
        def fake_run(goal, **kwargs):
            run_kwargs.update(kwargs)
            return RunResult("done", goal, 1, (), "ok")
        fake_runner.run.side_effect = fake_run

        panel.abort()
        if panel.audio_thread:
            panel.audio_thread.join(2)
        panel.request.insert("1.0", "Open Paint")
        panel.som.set(True)  # Must remain disabled for DeskForge
        with patch.object(op.u, "UIAutomationInitializerInThread", return_value=FakeSta()), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel.prepare()
            panel.executor.join(3)

        self.assertTrue(sta_entered.is_set())
        self.assertTrue(sta_exited.is_set())
        self.assertFalse(run_kwargs["include_ui"])
        self.assertFalse(run_kwargs["som"])

        # In Local 9B mode, include_ui=True and som follows toggle
        panel.working = False
        panel.busy = False
        panel.mode_name.set(op.MODE_LOCAL_CUA)
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "Click search")
        with patch.object(op.u, "UIAutomationInitializerInThread", return_value=FakeSta()), \
             patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel.prepare()
            panel.executor.join(3)
        self.assertTrue(run_kwargs["include_ui"])
        self.assertTrue(run_kwargs["som"])

    def test_rich_cua_step_log_formatting(self):
        _, panel = _make_panel(self, mode=op.MODE_LOCAL_CUA, debug=False)
        logged = []
        panel.log = lambda kind, msg, turn=None: logged.append((kind, msg))
        obs = AgentObservation(
            turn_id="t-1", epoch=1, step=2, max_steps=10,
            goal="Open settings", app_exe="SystemSettings.exe",
            window_title="Settings", cursor_norm=(500, 500),
        )
        receipt = StepReceipt(
            action=AgentAction("click", x=500, y=500),
            status="unchanged",
            pixel_delta=0.1,
            detail="NO_CHANGE (px=0.1%)",
        )
        panel.stop = threading.Event()
        panel.events.put(("cua_step", (2, obs, receipt)))
        panel.poll()
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0][0], "Tool")
        self.assertIn("Step 2 · «click!500,500» -> unchanged", logged[0][1])
        self.assertIn("NO_CHANGE (px=0.1%)", logged[0][1])
        self.assertIn("app=SystemSettings.exe", logged[0][1])

    def test_memory_commands_clear_and_replace_correction(self):
        _, panel = _make_panel(self, mode=op.MODE_LOCAL_CUA, debug=False)
        store = MagicMock()
        store.forget_all.return_value = 3
        store.stats.return_value = {"active": 5}
        consolidator = MagicMock()
        consolidator.handle_explicit_command.return_value = ExplicitCommand(
            action="upsert", kind="preference", scope="global",
            slot_key="browser", value="brave", summary="default browser = brave",
        )
        panel._memory_store = store
        panel._memory_consolidator = consolidator
        panel._memory_retriever = MagicMock()

        msg = panel._handle_memory_command("Remember my default browser is Brave")
        self.assertIn("Remembered", msg)
        consolidator.handle_explicit_command.assert_called_once()

        # In CUA voice routing, explicit memory command is handled before CuaRunner
        panel.hands_free = True
        panel.working = False
        panel.audio_stop = threading.Event()
        with patch.object(panel, "prepare") as prep:
            panel.audio_event((panel.audio_stop, "heard", ("Remember my browser is Brave", None, time.monotonic())))
            prep.assert_not_called()

        # Replace barge-in forwards correction to consolidator
        panel.audio_event((panel.audio_stop, "heard", ("replace: Open Firefox instead", None, time.monotonic())))
        consolidator.record_correction.assert_called_once()

        # Clear memory flushes & hard deletes
        self.assertEqual(panel.clear_memory(), 3)
        consolidator.flush.assert_called_once()
        store.forget_all.assert_called_once()

    def test_mode_switch_releases_gpu_voice_for_cpu_stt_and_context_push_throttled(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        fake_voice = MagicMock(device="cuda")
        panel._warm_voice = fake_voice
        panel._warm_voice_name = DESKTOP
        panel._warm_voice_device = "cuda"

        # Switching to Local 9B CUA plans CPU STT -> MUST release warm CUDA voice immediately!
        with patch.object(op, "plan_stt_device", return_value=("cpu", "9B needs VRAM")):
            panel.mode_name.set(op.MODE_LOCAL_CUA)
            panel._on_mode_selected()
        fake_voice.close.assert_called_once()
        self.assertIsNone(panel._warm_voice)

        # Throttled update_context replaces terms cleanly on window switch
        ctx_voice = MagicMock()
        self.assertTrue(panel._push_voice_context(ctx_voice, "whatsapp.exe", "WhatsApp", ["Ria", "All chats"]))
        # Duplicate within 1.5s is skipped
        self.assertFalse(panel._push_voice_context(ctx_voice, "whatsapp.exe", "WhatsApp", ["Ria", "All chats"]))
        # Window switch pushes immediately with NEW labels (no carryover)
        self.assertTrue(panel._push_voice_context(ctx_voice, "notepad.exe", "Notes", ["File"]))
        self.assertEqual(ctx_voice.update_context.call_count, 2)
        last_terms = ctx_voice.update_context.call_args_list[1].args[0]
        self.assertIn("notepad", last_terms)
        self.assertIn("File", last_terms)
        self.assertNotIn("Ria", last_terms)

    def test_worker_thread_memory_active_never_touches_tk_var(self):
        _, panel = _make_panel(self, mode=op.MODE_LEGACY, debug=False)
        panel._memory_consolidator = MagicMock()
        var_gets = []
        orig_get = panel.memory_enabled.get
        panel.memory_enabled.get = lambda: (var_gets.append(threading.get_ident()), orig_get())[1]

        def check_off_thread(expected):
            out = []
            t = threading.Thread(target=lambda: out.append(panel._memory_active()))
            t.start()
            t.join(2.0)
            self.assertEqual(out, [expected])

        # Main thread toggles -> trace updates cached value -> worker thread reads cache only.
        check_off_thread(True)
        self.assertEqual(var_gets, [])
        panel.memory_enabled.set(False)
        var_gets.clear()
        check_off_thread(False)
        self.assertEqual(var_gets, [])

    def test_real_correction_fields_forwarded_once_without_stale_replay(self):
        from app.conversation import Correction, Decision
        _, panel = _make_panel(self, mode=op.MODE_LEGACY, debug=False)
        consolidator = MagicMock()
        consolidator.handle_explicit_command.return_value = None
        panel._memory_consolidator = consolidator
        panel._memory_retriever = MagicMock()
        panel.hands_free = True
        panel.working = False
        panel.audio_stop = threading.Event()
        corr = Correction(old="Pune", new="Mumbai", label="Shipping city")

        # Turn 1: decision carries Correction(old=..., new=...) -> forwarded once
        with patch.object(panel.utterances, "accept", return_value="actually Mumbai"), \
             patch.object(panel.session, "resolve", return_value=Decision(None, "updated", correction=corr)):
            panel.pending.append(("actually Mumbai", None, time.monotonic(), MagicMock(), None, time.monotonic()))
            panel.next_turn()
        consolidator.record_correction.assert_called_once()
        kw = consolidator.record_correction.call_args.kwargs
        self.assertEqual(kw["old_value"], "Pune")
        self.assertEqual(kw["new_value"], "Mumbai")
        self.assertEqual(kw["label"], "Shipping city")

        # Turn 2: stale session.last_correction set, decision.correction=None -> MUST NOT re-record
        panel.session.last_correction = corr
        with patch.object(panel.utterances, "accept", return_value="scroll down"), \
             patch.object(panel.session, "resolve", return_value=Decision(None, "ok", correction=None)):
            panel.pending.append(("scroll down", None, time.monotonic(), MagicMock(), None, time.monotonic()))
            panel.next_turn()
        consolidator.record_correction.assert_called_once()

    def test_mistral_to_local_9b_releases_cuda_stt_with_real_plan_stt_device(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL, debug=False)
        fake_voice = MagicMock(device="cuda")
        panel._warm_voice = fake_voice
        panel._warm_voice_name = DESKTOP
        panel._warm_voice_device = "cuda"
        panel._cua_backend = outgoing = MagicMock()
        panel._cua_backend_mode = op.MODE_MISTRAL

        planner = partial(op.plan_stt_device, probe=lambda: (6144, 1344, 4800))
        with patch.object(op, "plan_stt_device", side_effect=planner):
            self.assertEqual(panel._plan_stt(op.MODE_LOCAL_CUA)[0], "cpu")
            panel.mode_name.set(op.MODE_LOCAL_CUA)
            panel._on_mode_selected()
        outgoing.close.assert_called_once()
        fake_voice.close.assert_called_once()
        self.assertIsNone(panel._warm_voice)

    def test_cua_warming_dedup_and_close_aborts_inflight_warm(self):
        errors = []
        def check_finalizers():
            gc.collect()
            self.assertEqual(errors, [])

        self.enterContext(patch.object(sys, "unraisablehook",
                                       lambda err: errors.append(str(err.exc_value))))
        self.addCleanup(check_finalizers)
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE)
        entered = threading.Event()
        stopped = threading.Event()
        listening = threading.Event()

        def slow_warm(stop):
            entered.set()
            if stop.wait(4):
                stopped.set()

        def listen(engine, stop, *args, **kwargs):
            listening.set()
            stop.wait(4)

        with patch("backends.deskforge.DeskForgePolicy") as policy, \
             patch.object(op, "listen", side_effect=listen), \
             patch.object(panel, "_plan_stt", return_value=("cpu", "test")):
            backend = policy.return_value
            backend.warm.side_effect = slow_warm
            panel.hands_free = True
            panel.start_audio()
            self.assertTrue(entered.wait(2))
            self.assertTrue(listening.wait(2))
            warm_thread = panel._cua_warm_thread
            panel.abort()
            panel.audio_thread.join(2)
            listening.clear()
            panel.hands_free = True
            panel.start_audio()
            self.assertTrue(listening.wait(2), "resume blocked on the warming backend")
            self.assertIs(panel._cua_warm_thread, warm_thread)
            panel.close()
            self.assertTrue(stopped.is_set())
            self.assertFalse(warm_thread.is_alive())
            backend.warm.assert_called_once()
            backend.close.assert_called_once()
            self.assertIsNone(panel._cua_backend)

    def test_switch_cancels_warm_even_when_backend_raises(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE)
        entered = threading.Event()

        def warm(stop):
            entered.set()
            if stop.wait(3):
                raise RuntimeError("Cancelled")

        with patch("backends.deskforge.DeskForgePolicy") as policy, \
             patch.object(panel, "_plan_stt", return_value=("cpu", "test")):
            backend = policy.return_value
            backend.warm.side_effect = warm
            panel.hands_free = True
            panel.start_audio()
            self.assertTrue(entered.wait(2))
            panel.abort()
            panel.mode_name.set(op.MODE_LOCAL_CUA)
            panel._on_mode_selected()
            panel._cua_warm_thread.join(2)
            self.assertFalse(panel._cua_warm_thread.is_alive())
            backend.close.assert_called_once()
            self.assertIsNone(panel._cua_backend)

    def test_switch_does_not_wait_for_or_attach_late_backend(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE)
        entered = threading.Event()
        finish = threading.Event()

        def warm(stop):
            entered.set()
            finish.wait(4)  # Server startup cannot observe cancellation yet.

        with patch("backends.deskforge.DeskForgePolicy") as policy, \
             patch.object(panel, "_plan_stt", return_value=("cpu", "test")):
            backend = policy.return_value
            backend.warm.side_effect = warm
            panel.hands_free = True
            panel.start_audio()
            try:
                self.assertTrue(entered.wait(2))
                panel.abort()
                panel.mode_name.set(op.MODE_LOCAL_CUA)
                panel._on_mode_selected()
                self.assertTrue(panel._cua_warm_stop.is_set())
                self.assertTrue(panel._cua_warm_thread.is_alive())
                backend.close.assert_not_called()
            finally:
                finish.set()
            panel._cua_warm_thread.join(2)
            self.assertFalse(panel._cua_warm_thread.is_alive())
            backend.close.assert_called_once()
            self.assertIsNone(panel._cua_backend)

    def test_preflight_summary_and_launchers(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        with patch.object(op, "query_vram_mib", return_value=(6144, 1500, 4644)), \
             patch.object(op, "plan_stt_device", return_value=("cpu", "headroom")):
            summary = panel.preflight_summary()
        self.assertIn("mode=DeskForge-Qwen3.5-4B", summary)
        self.assertIn("4644/6144 MiB free", summary)
        self.assertIn("STT=cpu", summary)

        root_dir = Path(__file__).resolve().parents[1]
        for fname in (
            "Start AakashDive DeskForge 4B.cmd",
            "Start AakashDive Local 9B.cmd",
            "Start AakashDive Live.cmd",
        ):
            text = (root_dir / fname).read_text(encoding="utf-8")
            self.assertIn("--endpoint-frames 24", text, fname)

    def test_clarifier_flow_ask_resolve_cancel_and_cua_ask(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=True)
        panel.abort()
        logged = []
        panel.log = lambda kind, msg, turn=None: logged.append((kind, msg))

        fake_runner = MagicMock()
        fake_runner.run.return_value = RunResult("done", "Open Brave browser", 1, (), "Opened")

        # 1) Garbled command triggers clarifier and skips CuaRunner completely
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "Open, Drew Brozo.")
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner) as ensure_mock:
            panel.prepare()
            panel.executor.join(3)
            panel.poll()
        ensure_mock.assert_not_called()
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._pending_clarification.clarification.suggested_rewrite, "Open Brave browser")
        self.assertTrue(any(k == "Ask" and "Brave browser" in m for k, m in logged))
        self.assertTrue(any(k == "Result" and m.startswith("ask ·") for k, m in logged))

        # 2) Replying "yes" resolves pending clarification and executes rewritten command
        logged.clear()
        seen_direct = []
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "yes")
        with patch.object(op, "run_window_command", side_effect=lambda t, *a, **k: (seen_direct.append(t), "Focused Brave")[1]):
            panel.prepare()
            panel.executor.join(3)
            panel.poll()
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(seen_direct, ["Open Brave browser"])
        self.assertTrue(any(k == "Route" and m == "Clarified -> Open Brave browser" for k, m in logged))

        # 3) New clarification cancelled with "no" never invokes CuaRunner or direct command
        logged.clear()
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "Standard.")
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner) as ensure_mock:
            panel.prepare()
            panel.executor.join(3)
            panel.poll()
        self.assertIsNotNone(panel._pending_clarification)
        ensure_mock.assert_not_called()

        logged.clear()
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "no")
        with patch.object(op, "run_window_command") as direct_mock, \
             patch.object(panel, "_ensure_cua_runner") as ensure_mock:
            panel.prepare()
            panel.poll()
        self.assertIsNone(panel._pending_clarification)
        direct_mock.assert_not_called()
        ensure_mock.assert_not_called()
        self.assertTrue(any(k == "Result" and m == "Cancelled." for k, m in logged))

        # 4) CuaRunner returning status="ask" stores _pending_clarification
        logged.clear()
        ask_runner = MagicMock()
        ask_runner.run.return_value = RunResult("ask", "Click submit", 2, (), "Which submit button?")
        panel.request.delete("1.0", "end")
        panel.request.insert("1.0", "Click submit")
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=ask_runner):
            panel.prepare()
            panel.executor.join(3)
            panel.poll()
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._pending_clarification.clarification.question, "Which submit button?")
        self.assertTrue(any(k == "Ask" and "Which submit button?" in m for k, m in logged))

        # 5) abort() clears pending clarification
        panel.abort()
        self.assertIsNone(panel._pending_clarification)

    def test_pause_during_voice_load_logs_paused_not_runtime_error(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=True)
        logged = []
        panel.log = lambda kind, msg, turn=None: logged.append((kind, msg))
        entered = threading.Event()
        release = threading.Event()

        def cancelling_load(name, stop, device="auto"):
            entered.set()
            release.wait(3)
            raise RuntimeError("Stopped")

        with patch.object(op, "load_voice", side_effect=cancelling_load), \
             patch.object(panel, "_plan_stt", return_value=("cpu", "test")):
            panel.hands_free = True
            panel.start_audio()
            self.assertTrue(entered.wait(2))
            panel.abort()
            release.set()
            panel.audio_thread.join(2)

        errors = [(k, m) for k, m in logged if k == "Error"]
        self.assertEqual(errors, [], f"Unexpected Error logs on pause during voice load: {errors}")
        self.assertTrue(any(k == "Result" and m == "Paused" for k, m in logged))


if __name__ == "__main__":
    unittest.main()
