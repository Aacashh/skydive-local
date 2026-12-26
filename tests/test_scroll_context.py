"""Unit & integration tests for context-aware, section-targeted, and continuous scrolling."""
from __future__ import annotations

import gc
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

from app import clarifier
from app import desktop_operator as op
from app import scroll_profiles
from app import windows_direct as wd
from app.scroll_context import (
    ScrollCommand,
    ScrollSession,
    is_mic_pause_command,
    is_scroll_stop_command,
    parse_scroll_command,
    resolve_scroll_target,
)


def _make_panel(test_case, *, mode=op.MODE_DESKFORGE):
    root = tk.Tk()
    root.withdraw()
    patches = [
        patch.object(op, "EmergencyKey", return_value=MagicMock()),
        patch.object(op, "AgentCursor", return_value=MagicMock()),
        patch("app.windows_direct.installed_apps", return_value=[]),
        patch.object(op, "load_voice", return_value=MagicMock(device="cpu", close=lambda: None)),
        patch.object(op, "listen", side_effect=lambda e, s, *a, **k: s.wait(2)),
        patch.object(op.Panel, "_init_memory", return_value=None),
    ]
    for p in patches:
        p.start()
    with patch.object(op.Panel, "speak"):
        panel = op.Panel(root, debug=False, mode=mode)

    def cleanup():
        try:
            panel.close()
        except Exception:
            pass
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


class ScrollSectionTargetingTests(unittest.TestCase):
    def test_chat_app_separates_chat_list_from_active_chat_messages(self):
        sess = ScrollSession()
        # Explicit chat list -> left pane
        cmd_list = parse_scroll_command("scroll down the chat list", sess)
        self.assertIsNotNone(cmd_list)
        self.assertEqual(cmd_list.section, "chat_list")
        tgt_list = resolve_scroll_target(cmd_list, sess, hwnd=10, app_exe="whatsapp.exe", window_title="WhatsApp")
        self.assertLess(tgt_list.fx, 0.25)
        self.assertEqual(tgt_list.section, "chat_list")

        # Active chat messages -> right/main pane (not dead center border)
        cmd_msg = parse_scroll_command("scroll up in this chat", sess)
        self.assertIsNotNone(cmd_msg)
        self.assertEqual(cmd_msg.direction, "up")
        tgt_msg = resolve_scroll_target(cmd_msg, sess, hwnd=10, app_exe="whatsapp.exe", window_title="WhatsApp")
        self.assertGreater(tgt_msg.fx, 0.55)
        self.assertEqual(tgt_msg.section, "chat_messages")
        self.assertFalse(tgt_msg.needs_chat_switch)

        # Named chat matching open window title scrolls directly; different chat signals needs_chat_switch!
        cmd_alice = parse_scroll_command("scroll up in Alice's chat", sess)
        self.assertIsNotNone(cmd_alice)
        self.assertEqual(cmd_alice.chat_name, "Alice")
        tgt_open = resolve_scroll_target(cmd_alice, sess, hwnd=10, app_exe="whatsapp.exe", window_title="Alice - WhatsApp")
        self.assertFalse(tgt_open.needs_chat_switch)
        self.assertIn("Alice", tgt_open.label)

        tgt_other = resolve_scroll_target(cmd_alice, sess, hwnd=10, app_exe="whatsapp.exe", window_title="Bob - WhatsApp")
        self.assertTrue(tgt_other.needs_chat_switch)

    def test_webpage_and_ide_sections(self):
        # YouTube watch page: comments vs recommendations vs main
        cmd_comments = parse_scroll_command("scroll down the comments section")
        self.assertIsNotNone(cmd_comments)
        tgt_c = resolve_scroll_target(cmd_comments, app_exe="brave.exe", window_title="Cool Demo - YouTube - Brave")
        self.assertEqual(tgt_c.section, "comments")
        self.assertLess(tgt_c.fx, 0.50)

        cmd_rec = parse_scroll_command("scroll down the recommendations")
        tgt_r = resolve_scroll_target(cmd_rec, app_exe="brave.exe", window_title="Cool Demo - YouTube - Brave")
        self.assertEqual(tgt_r.section, "sidebar_right")
        self.assertGreater(tgt_r.fx, 0.75)

        # Shorts comments should use wheel mode (not skip-Short key mode!)
        prof_shorts_comments = scroll_profiles.select_scroll_profile(
            app_exe="brave.exe", window_title="YouTube Shorts - Brave", section="comments"
        )
        self.assertEqual(prof_shorts_comments.mode, "wheel")

        # VS Code explorer vs terminal
        tgt_exp = resolve_scroll_target(parse_scroll_command("scroll the explorer"), app_exe="code.exe", window_title="app.py - Visual Studio Code")
        self.assertLess(tgt_exp.fx, 0.20)
        tgt_term = resolve_scroll_target(parse_scroll_command("scroll the terminal"), app_exe="code.exe", window_title="app.py - Visual Studio Code")
        self.assertGreater(tgt_term.fy, 0.75)

    def test_compute_scroll_point_avoids_floating_hud(self):
        target = resolve_scroll_target(parse_scroll_command("scroll down"), app_exe="brave.exe", window_title="Home - Brave")
        # Simulate HUD overlapping default (fx=0.5, fy=0.52) -> point shifts vertically off HUD.
        def fake_win_at_pt(x, y):
            return (1, "hud") if 450 <= y <= 600 else (2, None)

        with patch("app.window_cloak.window_at_point", side_effect=fake_win_at_pt):
            px, py = wd.compute_scroll_point((0, 0, 1000, 1000), target)
        self.assertEqual(px, 500)
        self.assertFalse(450 <= py <= 600)


class OngoingScrollIntuitionAndStopWordsTests(unittest.TestCase):
    def test_repeated_down_and_keep_going_intuition_no_clarifier(self):
        sess = ScrollSession()
        # Standalone repeated chains work anytime without clarifying questions
        for phrase, exp_dir, exp_cont, min_rep in [
            ("down down down", "down", False, 3),
            ("down, down, down", "down", False, 3),
            ("up up up", "up", False, 3),
            ("down down down keep going", "down", True, 3),
            ("up up keep going", "up", True, 2),
            ("keep scrolling", "down", True, 1),
            ("keep scrolling up", "up", True, 1),
            ("scroll down. scroll down.", "down", False, 2),
            ("scroll down the tweets", "down", False, 1),
        ]:
            with self.subTest(phrase=phrase):
                cmd = parse_scroll_command(phrase, sess)
                self.assertIsNotNone(cmd, f"Missed scroll command: {phrase!r}")
                self.assertEqual(cmd.direction, exp_dir)
                self.assertEqual(cmd.continuous, exp_cont)
                self.assertGreaterEqual(cmd.repeat_count, min_rep)
                # Clarifier MUST NEVER intercept these!
                self.assertIsNone(clarifier.assess_command(phrase), f"Clarifier false positive on {phrase!r}")

        # After scrolling UP, "keep scrolling" and "keep going" remember UP!
        sess.record_scroll(direction="up", hwnd=77, app_exe="whatsapp.exe", window_title="WhatsApp", section="chat_messages", fx=0.65, fy=0.52)
        c_keep = parse_scroll_command("keep scrolling", sess, hwnd=77, app_exe="whatsapp.exe")
        self.assertEqual((c_keep.direction, c_keep.continuous), ("up", True))

        c_going = parse_scroll_command("keep going", sess, hwnd=77, app_exe="whatsapp.exe")
        self.assertEqual((c_going.direction, c_going.continuous), ("up", True))

        # Section lock persists for follow-ups in the same window
        tgt = resolve_scroll_target(c_going, sess, hwnd=77, app_exe="whatsapp.exe", window_title="WhatsApp")
        self.assertEqual(tgt.section, "chat_messages")
        self.assertAlmostEqual(tgt.fx, 0.65, places=2)

        # Follow-ups like "more", "up", "down", "other way", "faster", "slower" work cleanly
        self.assertEqual(parse_scroll_command("more", sess, hwnd=77, app_exe="whatsapp.exe").direction, "up")
        self.assertEqual(parse_scroll_command("other way", sess, hwnd=77, app_exe="whatsapp.exe").direction, "down")
        self.assertGreater(parse_scroll_command("faster", sess, hwnd=77, app_exe="whatsapp.exe").speed_delta, 0)
        self.assertLess(parse_scroll_command("slower", sess, hwnd=77, app_exe="whatsapp.exe").speed_delta, 0)
        self.assertIsNone(clarifier.assess_command("keep going", scroll_active=True))
        self.assertIsNone(clarifier.assess_command("more", scroll_active=True))

        # Compound non-scroll tasks and quick_commands stay untouched
        self.assertIsNone(parse_scroll_command("scroll down and click the first video", sess))
        self.assertIsNone(parse_scroll_command("scroll to the top", sess))
        self.assertIsNone(parse_scroll_command("scroll down to the third video", sess))

    def test_stop_related_words_and_mic_pause_separation(self):
        stop_words = (
            "stop",
            "stop scrolling",
            "halt",
            "freeze",
            "enough",
            "that's enough",
            "hold on",
            "hold up",
            "wait",
            "wait a second",
            "woah",
            "whoa",
            "right there",
            "right here",
            "there",
            "here",
            "that's good",
            "good",
            "perfect",
            "okay",
            "ok stop",
            "done",
            "got it",
            "found it",
            "cancel",
        )
        for word in stop_words:
            with self.subTest(word=word):
                self.assertTrue(is_scroll_stop_command(word), f"Expected stop word: {word!r}")
                self.assertFalse(is_mic_pause_command(word), f"Should NOT pause mic: {word!r}")

        # Explicit mic pause stays distinct
        for mic_cmd in ("pause listening", "stop listening", "pause the agent", "stop the agent", "mute mic"):
            with self.subTest(mic_cmd=mic_cmd):
                self.assertTrue(is_mic_pause_command(mic_cmd))
                self.assertFalse(is_scroll_stop_command(mic_cmd))

        # Media commands are NEVER misclassified as scroll stop
        for media in ("stop the video", "pause the video", "pause YouTube"):
            self.assertFalse(is_scroll_stop_command(media))


class PanelContinuousScrollIntegrationTests(unittest.TestCase):
    def test_continuous_scroll_live_adjust_and_stop_word_keeps_mic_on(self):
        _, panel = _make_panel(self, mode=op.MODE_DESKFORGE)
        panel.hands_free = True
        panel.audio_stop = threading.Event()
        fake_target = (900, (123, "Home / X - Brave"))
        panel.target = fake_target

        first_tick = threading.Event()
        ticks_seen = []

        def fake_burst(cmd, tgt, target, stop, *, speed_scale=1.0, continuous_step=False, pointer_callback=None):
            ticks_seen.append((cmd.direction, round(speed_scale, 2), tgt.section))
            first_tick.set()
            return scroll_profiles.ScrollProfile("feed", 3, 3, 18)

        with patch.object(op, "capture_target", return_value=fake_target), \
             patch.object(op, "foreground", return_value=900), \
             patch.object(op, "execute_scroll_burst", side_effect=fake_burst), \
             patch.object(panel, "_extract_target_identity", return_value=(900, "brave.exe", "Home / X - Brave")):
            panel._set_request_text("down down down keep going")
            panel.prepare(typed_override=False)
            self.assertTrue(first_tick.wait(2.0))
            self.assertTrue(panel._scroll_session.continuous_active)

            # Live voice steering: "faster" speeds up without restarting!
            panel.audio_event((panel.audio_stop, "heard", ("faster", fake_target, time.monotonic())))
            self.assertGreater(panel._scroll_session.speed_scale, 1.0)
            self.assertTrue(panel._scroll_session.continuous_active)

            # Live voice partial stop word ("right there") halts immediately AND keeps mic ON!
            panel.audio_event((panel.audio_stop, "partial", "right there"))
            self.assertFalse(panel._scroll_session.continuous_active)
            panel.executor.join(3.0)
            panel.poll()

        self.assertTrue(panel.hands_free, "Stopping continuous scroll must keep microphone ON!")
        self.assertFalse(panel.working)
        self.assertIn("Stopped scrolling", panel.status.cget("text"))
        self.assertGreaterEqual(len(ticks_seen), 1)
        self.assertEqual(ticks_seen[0][0], "down")


if __name__ == "__main__":
    unittest.main()
