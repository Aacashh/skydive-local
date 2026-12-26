"""Comprehensive tests for minimalistic floating HUD, model-invisible Debug UI,
non-killable debugger, agent non-touch guards, minimalistic cursor bubble, and UI performance.
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from cua_protocol import AgentAction, AgentObservation, ScreenFrame, UiNode
from app import agent_cursor as cursor_mod
from app.clarifier import Clarification, PendingClarification
from app.cua_loop import RunResult
from app import desktop_actuator as da
from app import desktop_operator as op
from app import live_history
from app import window_cloak as cloak
from app import windows_direct as wd


def _make_panel(test_case, *, mode=op.MODE_DESKFORGE, debug=False, show_bubble=True):
    root = tk.Tk()
    root.withdraw()
    patches = [
        patch.object(op, "EmergencyKey", return_value=MagicMock()),
        patch("app.windows_direct.installed_apps", return_value=[]),
        patch.object(op, "load_voice", return_value=MagicMock(device="cpu", close=lambda: None)),
        patch.object(op, "listen", side_effect=lambda e, s, *a, **k: s.wait(2)),
        patch.object(op.Panel, "_init_memory", return_value=None),
    ]
    for p in patches:
        p.start()
    with patch.object(op.Panel, "speak"):
        panel = op.Panel(root, debug=debug, mode=mode, show_bubble=show_bubble)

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


class WindowCloakTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows API")
    def test_capture_exclusion_and_role_registry_on_real_tk_windows(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        hwnd, excluded = cloak.cloak_tk_window(root, role="hud", rounded=True)
        self.assertTrue(hwnd > 0)
        self.assertTrue(excluded)
        self.assertTrue(cloak.is_capture_excluded(hwnd))
        self.assertEqual(cloak.window_role(hwnd), "hud")
        # minimize_debug_window MUST refuse non-debug roles (like HUD).
        self.assertFalse(cloak.minimize_debug_window(hwnd))

        dbg = tk.Toplevel(root)
        dbg.withdraw()
        dbg_hwnd, dbg_excluded = cloak.cloak_tk_window(dbg, role="debug", rounded=True)
        self.assertTrue(dbg_excluded)
        self.assertTrue(cloak.is_capture_excluded(dbg_hwnd))
        self.assertEqual(cloak.window_role(dbg_hwnd), "debug")
        dbg.destroy()
        self.assertNotIn(dbg_hwnd, cloak.protected_hwnds("debug"))


class DebugUiOptionalAndNonKillableTests(unittest.TestCase):
    def test_debug_ui_not_launched_when_debug_false_and_optional_toggle(self):
        _, panel = _make_panel(self, debug=False)
        self.assertIsNone(panel.activity)
        self.assertFalse(panel.debug_mode)

        # Optional toggle launches capture-invisible debug UI on demand.
        panel.toggle_debug()
        self.assertIsNotNone(panel.activity)
        self.assertTrue(panel.debug_mode)
        if sys.platform == "win32":
            self.assertTrue(panel.activity.capture_excluded)
            self.assertTrue(cloak.is_capture_excluded(panel.activity.hwnd))
            self.assertEqual(cloak.window_role(panel.activity.hwnd), "debug")

        # Calling toggle_debug while viewable minimizes (never destroys!).
        panel.activity.win.update()
        with patch.object(panel.activity, "minimize") as min_fn:
            panel.toggle_debug()
            min_fn.assert_called_once()
        self.assertIsNotNone(panel.activity)
        self.assertTrue(panel.activity.win.winfo_exists())

    def test_debug_ui_wm_delete_minimizes_instead_of_destroying(self):
        _, panel = _make_panel(self, debug=True)
        self.assertIsNotNone(panel.activity)
        with patch.object(panel.activity.win, "iconify") as iconify_mock:
            panel.activity.minimize()
            iconify_mock.assert_called_once()
        # Window still exists after minimize!
        self.assertTrue(panel.activity.win.winfo_exists())

    def test_direct_commands_never_kill_debug_or_aakashdive(self):
        stop = threading.Event()
        with patch.object(wd, "minimize_all_debug_windows", return_value=1) as min_all:
            msg = wd.run_window_command("close debug window", None, stop)
            self.assertIn("Minimized debug", msg)
            min_all.assert_called_once()

        with patch.object(wd, "minimize_all_debug_windows", return_value=0) as min_all:
            msg = wd.run_window_command("kill activity", None, stop)
            self.assertIn("already minimized", msg)
            min_all.assert_called_once()

        msg = wd.run_window_command("close AakashDive", None, stop)
        self.assertIn("cannot be closed", msg)

    def test_driver_minimizes_debug_window_under_pointer_instead_of_clicking_it(self):
        driver = da.Win32InputDriver()
        stop = threading.Event()
        with patch.object(da, "window_at_point", side_effect=[(555, "debug"), (999, None)]), \
             patch.object(da, "minimize_debug_window", return_value=True) as min_dbg:
            driver._guard_pointer_target(100, 100, stop)
            min_dbg.assert_called_once_with(555)


class FloatingHudAndAgentNonTouchTests(unittest.TestCase):
    def test_minimalistic_hud_is_frameless_topmost_draggable_and_interactive_while_listening(self):
        root, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        self.assertTrue(bool(root.overrideredirect()))
        self.assertTrue(bool(root.attributes("-topmost")))
        if sys.platform == "win32":
            self.assertTrue(panel.hud_capture_excluded)
            self.assertTrue(cloak.is_capture_excluded(panel.hud_hwnd))
            self.assertEqual(cloak.window_role(panel.hud_hwnd), "hud")

        # Start listening (Mic ON) -> mode selector and floating textbox MUST stay interactive!
        panel.hands_free = True
        panel.start_audio()
        self.assertFalse(panel.busy)
        self.assertEqual(str(panel.selectors[1]["state"]), "readonly")
        self.assertEqual(str(panel.request.cget("state")), "normal")
        self.assertIn("Mic On", str(panel.voice.cget("text")))

        # Draggable HUD moves smoothly on drag events.
        with patch.object(op, "metric", side_effect={76: 0, 77: 0, 78: 1920, 79: 1080}.get):
            panel._start_drag(SimpleNamespace(x_root=100, y_root=100))
            panel._on_drag(SimpleNamespace(x_root=180, y_root=140))
            root.update_idletasks()
            self.assertIsNotNone(panel._drag_origin)

        # Toggle Mic OFF cleanly.
        panel.speak()
        self.assertFalse(panel.hands_free)
        self.assertIn("Mic Off", str(panel.voice.cget("text")))

    def test_agent_never_clicks_floating_hud_returns_blocked(self):
        driver = da.Win32InputDriver()
        stop = threading.Event()
        obs = AgentObservation(
            turn_id="t1", epoch=1, step=1, max_steps=5,
            goal="click button", app_exe="notepad.exe", window_title="Notepad",
            cursor_norm=(500, 500),
            frame=ScreenFrame("", 640, 384, (0, 0, 1001, 1001)),
        )
        actuator = da.DesktopActuator(driver=driver, cursor_hide_settle_s=0.0)
        with patch.object(da, "window_at_point", return_value=(777, "hud")), \
             patch("app.windows_mouse.emit") as emit_mock:
            receipt = actuator.execute(AgentAction("click", x=500, y=500), obs, stop, verify_settle=False)
        self.assertEqual(receipt.status, "blocked")
        self.assertIn("floating input", receipt.detail)
        emit_mock.assert_not_called()

    def test_agent_never_sends_keyboard_to_own_pid_window(self):
        driver = da.Win32InputDriver()
        stop = threading.Event()
        with patch("app.windows_mouse.foreground", return_value=777), \
             patch("app.windows_mouse.is_window", return_value=False), \
             patch("app.windows_focus.safe_identity", return_value=(os.getpid(), "AakashDive", (0, 0, 400, 80), "TkTopLevel")), \
             patch("app.windows_observer.capture_target", return_value=None):
            with self.assertRaises(cloak.ProtectedUiError):
                driver._make_keyboard_mouse(0, stop, 5)


class MinimalisticCursorAndPerformanceTests(unittest.TestCase):
    def test_cursor_labels_are_always_max_5_words_and_redact_passwords(self):
        obs = AgentObservation(
            turn_id="t1", epoch=1, step=1, max_steps=5,
            goal="search", app_exe="brave.exe", window_title="Brave",
            cursor_norm=(500, 500),
            nodes=(
                UiNode(1, "button", "Sign in with Google Account Now Please", (10, 10, 50, 50)),
                UiNode(2, "field", "Password", (10, 60, 50, 90), states=("password", "focused")),
            ),
        )
        actions = [
            AgentAction("click", target_id=1),
            AgentAction("click", x=500, y=500),
            AgentAction("double", target_id=1),
            AgentAction("right", x=100, y=100),
            AgentAction("scroll", x=500, y=500, dy=-3),
            AgentAction("scroll", x=500, y=500, dy=3),
            AgentAction("hscroll", x=500, y=500, dy=2),
            AgentAction("type", text="hello world this is a very long sentence to type"),
            AgentAction("key", keys="ctrl+l"),
            AgentAction("key", keys="return"),
            AgentAction("open", text="Visual Studio Code Insiders Edition"),
            AgentAction("url", text="https://www.youtube.com/watch?v=123"),
            AgentAction("wait", ms=500),
            AgentAction("ask", text="Which one?"),
        ]
        for act in actions:
            label = cursor_mod.format_cursor_label(act, obs)
            self.assertTrue(len(label) > 0, f"Empty label for {act}")
            self.assertLessEqual(len(label.split()), 5, f"Exceeded 5 words: {label!r}")

        # Password field MUST be redacted!
        pwd_obs = AgentObservation(
            turn_id="t1", epoch=1, step=1, max_steps=5,
            goal="login", app_exe="brave.exe", window_title="Login",
            cursor_norm=(500, 500),
            focused_control="field (password)",
        )
        pwd_label = cursor_mod.format_cursor_label(AgentAction("type", text="SuperSecret123!"), pwd_obs)
        self.assertNotIn("SuperSecret123", pwd_label)
        self.assertEqual(pwd_label, "Typing sensitive text")

    def test_cursor_stationary_skip_and_optional_bubble_toggle(self):
        tip = object.__new__(cursor_mod.AgentCursor)
        tip.overlay, tip.hwnd = Mock(), 1
        tip.board = tip.layout = None
        tip.show_bubble = True
        tip.status_text = ""
        tip._measure_cache = {}
        with patch.object(cursor_mod, "position") as move, \
             patch.object(cursor_mod, "metric", side_effect={76: 0, 77: 0, 78: 1920, 79: 1080}.get), \
             patch.object(cursor_mod, "cursor", return_value=(300, 300)):
            tip.update("follow", "Clicking Search")
            tip.refresh()
            self.assertEqual(move.call_count, 1)
            self.assertEqual(tip.status_text, "Clicking Search")
            # Second refresh at identical cursor position -> ZERO SetWindowPos calls!
            tip.refresh()
            self.assertEqual(move.call_count, 1)
            # Toggle bubble off -> redraws without bubble.
            tip.update("bubble", False)
            self.assertFalse(tip.show_bubble)
            self.assertEqual(move.call_count, 2)

    @unittest.skipUnless(sys.platform == "win32", "Windows API")
    def test_real_agent_cursor_is_capture_excluded(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        cur = cursor_mod.AgentCursor(root, show_bubble=True)
        self.assertTrue(cur.capture_excluded)
        self.assertTrue(cloak.is_capture_excluded(cur.hwnd))
        self.assertEqual(cloak.window_role(cur.hwnd), "cursor")

    def test_ui_computational_efficiency_throttles(self):
        # 1. SessionLog sampling interval is throttled (>= 2.0s, not 0.25s).
        self.assertGreaterEqual(live_history.SAMPLE_INTERVAL_S, 2.0)

        # 2. Panel.poll() backs off to >= 80ms when idle, faster when active.
        _, panel = _make_panel(self, debug=False)
        panel.working = False
        panel.pointer.following = False
        panel.poll()
        self.assertGreaterEqual(panel._last_poll_ms, 80)
        panel.working = True
        panel.poll()
        self.assertLessEqual(panel._last_poll_ms, 45)

        # 3. Activity.refresh_metrics skips canvas redraw when minimized / not viewable.
        _, dbg_panel = _make_panel(self, debug=True)
        act = dbg_panel.activity
        act.memory.delete = Mock()
        with patch.object(act.win, "winfo_viewable", return_value=False):
            act.refresh_metrics()
        act.memory.delete.assert_not_called()

        # 4. Panel.render() is a no-op when options drawer is collapsed and no goals.
        panel._drawer_open = False
        panel.goals = ()
        panel.art.delete = Mock()
        panel.render()
        panel.art.delete.assert_not_called()


class ClarificationBannerAndWaitTests(unittest.TestCase):
    def test_banner_hidden_by_default_then_shown_and_waits_in_hands_free(self):
        root, panel = _make_panel(self, mode=op.MODE_MISTRAL, debug=False)
        self.assertEqual(panel._clar_frame.winfo_manager(), "")

        # Simulate hands-free voice session with a stale queued command.
        panel.hands_free = True
        panel.audio_stop = threading.Event()
        panel.working = True
        panel.pending.append(("Open Calculator", None, 9999999999.0, None, None, 0.0))

        clar = Clarification(
            question="Did you mean 'Open Brave browser'?",
            original_goal="Open, Drew Brozo.",
            candidates=("Open Brave browser",),
            suggested_rewrite="Open Brave browser",
            reason="asr_fuzzy",
        )
        res = RunResult("ask", "Open, Drew Brozo.", 0, (), clar.question)
        panel.events.put(("cua_ask", (res, clar)))
        panel.poll()

        # Question is prominently visible in the always-visible banner AND status strip.
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")
        self.assertEqual(panel.clar_label.cget("text"), clar.question)
        self.assertEqual(panel.status.cget("text"), clar.question)
        self.assertEqual(panel.last.cget("text"), clar.question)
        self.assertIsNotNone(panel._pending_clarification)
        # Stale queued command was cleared and did NOT auto-execute.
        self.assertEqual(len(panel.pending), 0)
        self.assertFalse(panel.working)
        self.assertIn("Waiting for answer", root.title())
        chip_labels = [b.cget("text") for b in panel._clar_buttons.winfo_children()]
        self.assertEqual(chip_labels, ["Yes", "Cancel"])

        # Incoming voice_status ("Listening · ...") must NOT overwrite the question.
        panel.audio_event((panel.audio_stop, "voice_status", "Listening · Voxtral"))
        self.assertEqual(panel.status.cget("text"), clar.question)
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")

        # Calling next_turn() with empty queue must NOT overwrite the question.
        panel.next_turn()
        self.assertEqual(panel.status.cget("text"), clar.question)

        # Typing an answer (firing <<Modified>> / changed()) MUST preserve _pending_clarification.
        panel.request.insert("1.0", "y")
        panel.request.edit_modified(True)
        panel.changed(None)
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")
        self.assertEqual(panel.status.cget("text"), clar.question)

    def test_quick_reply_chip_resolves_and_resumes_and_dismiss_clears(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        clar = Clarification(
            question="Windows Settings or Brave settings?",
            original_goal="open settings",
            candidates=("Windows Settings", "Brave settings"),
            reason="ambiguous_scope",
        )
        panel.events.put(("cua_ask", (RunResult("ask", "open settings", 0, (), clar.question), clar)))
        panel.poll()
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")
        buttons = {b.cget("text"): b for b in panel._clar_buttons.winfo_children()}
        self.assertIn("Windows Settings", buttons)
        self.assertIn("Brave settings", buttons)
        self.assertIn("Cancel", buttons)

        seen_direct = []
        with patch.object(op, "run_window_command", side_effect=lambda t, *a, **k: (seen_direct.append(t), "Opened")[1]):
            buttons["Brave settings"].invoke()
            if panel.executor is not None:
                panel.executor.join(3)
            panel.poll()
        self.assertEqual(seen_direct, ["Open Brave settings"])
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "")

        # Cancel chip dismisses cleanly without running anything.
        panel.events.put(("cua_ask", (RunResult("ask", "open settings", 0, (), clar.question), clar)))
        panel.poll()
        cancel_btn = [b for b in panel._clar_buttons.winfo_children() if b.cget("text") == "Cancel"][0]
        cancel_btn.invoke()
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "")
        self.assertEqual(panel.status.cget("text"), "Cancelled.")

    def test_cua_done_ask_combines_freeform_answer_and_ttl_expires(self):
        import time as _time
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        panel.events.put(("cua_done", RunResult("ask", "Click submit", 2, (), "Which submit button?")))
        panel.poll()
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")
        self.assertEqual(panel.clar_label.cget("text"), "Which submit button?")

        # Answer with free-form clarification -> combined with original goal.
        seen_goal = []
        fake_runner = MagicMock()
        fake_runner.run.side_effect = lambda g, **kw: (seen_goal.append(g), RunResult("done", g, 1, (), "Done"))[1]
        panel._set_request_text("the green save button")
        with patch.object(op, "run_window_command", return_value=None), \
             patch.object(panel, "_assess_clarification", return_value=None), \
             patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
            panel.submit_text()
            if panel.executor is not None:
                panel.executor.join(3)
            panel.poll()
        self.assertEqual(seen_goal, ["Click submit (clarification: the green save button)"])
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "")

        # TTL expiry clears stale question and hides banner on poll().
        panel.events.put(("cua_done", RunResult("ask", "Click save", 1, (), "Which one?")))
        panel.poll()
        self.assertIsNotNone(panel._pending_clarification)
        panel._pending_clarification = PendingClarification(
            clarification=panel._pending_clarification.clarification,
            created_at=_time.monotonic() - 60.0,
            ttl_s=30.0,
        )
        panel.poll()
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "")

    def test_start_audio_preserves_active_clarification(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        clar = Clarification(question="Did you mean 'Open Brave browser'?", original_goal="Open, Drew Brozo.",
                             suggested_rewrite="Open Brave browser", reason="asr_fuzzy")
        panel._set_clarification(clar)
        panel.hands_free = True
        panel.start_audio()
        self.assertIsNotNone(panel._pending_clarification)
        self.assertEqual(panel._clar_frame.winfo_manager(), "pack")
        self.assertEqual(panel.status.cget("text"), clar.question)

    def test_bottom_edge_clamp_legacy_reply_and_class_defaults(self):
        # Class defaults prevent AttributeError on legacy Panel.__new__(Panel) instances.
        bare = op.Panel.__new__(op.Panel)
        self.assertIsNone(bare._pending_clarification)
        self.assertFalse(bare._request_focused)

        root, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        # Expanding near bottom edge shifts HUD upward above the taskbar.
        with patch.object(op, "primary_monitor_rect", return_value=(0, 0, 1920, 1080)), \
             patch.object(root, "winfo_x", return_value=700), \
             patch.object(root, "winfo_y", return_value=980), \
             patch.object(root, "winfo_reqheight", return_value=160), \
             patch.object(root, "winfo_height", return_value=160), \
             patch.object(root, "geometry") as geom_mock:
            panel._clamp_hud_vertical()
            geom_mock.assert_called_once_with("+700+872")

        # Legacy kind=="reply" in hands-free mode keeps reply visible (not clobbered by next_turn).
        panel.hands_free = True
        panel.mode_name.set(op.MODE_LEGACY)
        panel.pending.clear()
        panel.events.put(("reply", "Focus a browser to search YouTube."))
        panel.poll()
        self.assertEqual(panel.status.cget("text"), "Focus a browser to search YouTube.")
        self.assertEqual(panel.status.cget("fg"), op.HUD_AMBER)
        # Next normal listening turn resets fg back to muted.
        panel.next_turn()
        self.assertEqual(panel.status.cget("fg"), op.HUD_MUTED)


class TextboxPlaceholderOverlayTests(unittest.TestCase):
    def test_placeholder_lifecycle_never_overlaps_or_blocks(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE, debug=False)
        ph = panel._placeholder

        # Font matches the textbox so metrics never mismatch.
        self.assertEqual(str(ph.cget("font")), str(panel.request.cget("font")))

        # Empty, unfocused, enabled -> shown cleanly.
        panel._request_focused = False
        panel._clear_request_text()
        with patch.object(panel.root, "focus_get", return_value=None):
            panel._refresh_placeholder()
            self.assertEqual(ph.winfo_manager(), "place")

        # Clicking the placeholder hides it immediately and returns "break".
        evt = SimpleNamespace(widget=ph)
        res = panel._focus_request(evt)
        self.assertEqual(res, "break")
        self.assertTrue(panel._request_focused)
        self.assertEqual(ph.winfo_manager(), "")

        # Losing focus while still empty shows placeholder again.
        panel._on_request_focus_out()
        with patch.object(panel.root, "focus_get", return_value=None):
            panel._refresh_placeholder()
            self.assertEqual(ph.winfo_manager(), "place")

        # Pressing a printable key hides placeholder immediately (before KeyRelease).
        panel._on_request_key_press(SimpleNamespace(char="O"))
        self.assertEqual(ph.winfo_manager(), "")

        # Whitespace-only text hides placeholder even when unfocused.
        panel._request_focused = False
        panel._set_request_text(" ")
        self.assertEqual(ph.winfo_manager(), "")

        # Programmatic voice text via _set_request_text hides placeholder immediately.
        panel._set_request_text("Open Brave browser")
        self.assertEqual(ph.winfo_manager(), "")

        # Direct external request.insert(...) is caught and hidden on next poll().
        panel._clear_request_text()
        with patch.object(panel.root, "focus_get", return_value=None):
            panel._refresh_placeholder()
            self.assertEqual(ph.winfo_manager(), "place")
            panel.request.insert("1.0", "External text")
            panel.poll()
            self.assertEqual(ph.winfo_manager(), "")

        # Disabling textbox (busy) hides placeholder even when empty & unfocused.
        panel._clear_request_text()
        with patch.object(panel.root, "focus_get", return_value=None):
            panel.controls(True)
            self.assertEqual(ph.winfo_manager(), "")
            panel.controls(False)
            self.assertEqual(ph.winfo_manager(), "place")


if __name__ == "__main__":
    unittest.main()
