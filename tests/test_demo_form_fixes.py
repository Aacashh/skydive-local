"""Tests for demo form-filling fixes:
1. Stopping continuous scroll ("stop") never shuts off the microphone (incl. post-partial race).
2. "Keep scrolling till you see X" parsing, visible-text matching, and loop termination.
3. Clipboard copy/paste verification in DesktopActuator, CuaRunner, and Tier-0 browser URL copy.
4. Outsourcing form/prose drafting to Mistral 5 Flash (without 240-char goal truncation).
5. Restart Session HUD button resetting API cost to $0.0000 and clearing all session state.
"""
from __future__ import annotations

import gc
import http.client
import json
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import MagicMock, Mock, patch

import cua_protocol as P
from app import api_cost
from app import clarifier
from app import clipboard_util
from app import composition
from app import cua_loop
from app import desktop_actuator as da
from app import desktop_operator as op
from app import quick_commands
from app import scroll_context as sc
from app import scroll_profiles
from app import windows_direct as wd
from app.clarifier import Clarification
from app.cua_loop import RunResult


def _make_panel(test_case, *, mode=op.MODE_MISTRAL, debug=False, cloud_escalate=True):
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
        panel = op.Panel(root, debug=debug, mode=mode, cloud_escalate=cloud_escalate)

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


class StopScrollKeepsMicAliveTests(unittest.TestCase):
    def test_stop_after_keep_scrolling_survives_partial_emergency_pause_and_heard_race(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL)
        panel.hands_free = True
        panel.audio_stop = threading.Event()
        fake_target = (900, (123, "Application Form - Google Forms - Brave"))
        panel.target = fake_target

        first_tick = threading.Event()

        def fake_burst(cmd, tgt, target, stop, *, speed_scale=1.0, continuous_step=False, pointer_callback=None):
            first_tick.set()
            return scroll_profiles.ScrollProfile("feed", 3, 3, 18)

        with patch.object(op, "capture_target", return_value=fake_target), \
             patch.object(op, "foreground", return_value=900), \
             patch.object(op, "execute_scroll_burst", side_effect=fake_burst), \
             patch.object(panel, "_extract_target_identity", return_value=(900, "brave.exe", "Application Form - Google Forms - Brave")):
            panel._set_request_text("keep scrolling down")
            panel.prepare(typed_override=False)
            self.assertTrue(first_tick.wait(2.0))
            self.assertTrue(panel._scroll_session.continuous_active)

            # 1) Partial "Stop" arrives first and stops scrolling immediately.
            panel.audio_event((panel.audio_stop, "partial", "Stop"))
            self.assertFalse(panel._scroll_session.continuous_active)
            panel.executor.join(3.0)
            panel.poll()
            self.assertFalse(panel.working)
            self.assertTrue(panel.hands_free)
            self.assertFalse(panel.audio_stop.is_set())

            # 2) Trailing Voxtral on_barge_in / StreamingTurn emergency_pause("Stop.") arrives AFTER worker exited!
            panel.audio_event((panel.audio_stop, "emergency_pause", "Stop."))
            self.assertTrue(panel.hands_free, "Trailing emergency_pause('Stop.') must NOT kill the mic!")
            self.assertFalse(panel.audio_stop.is_set())

            # 3) Trailing final heard("Stop.") arrives right after!
            panel.audio_event((panel.audio_stop, "heard", ("Stop.", fake_target, time.monotonic())))
            self.assertTrue(panel.hands_free, "Trailing heard('Stop.') must NOT kill the mic!")
            self.assertFalse(panel.audio_stop.is_set())
            self.assertEqual(len(panel.pending), 0)
            self.assertFalse(panel.working)

    def test_bare_stop_while_idle_keeps_mic_on_but_stop_listening_pauses_mic(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL)
        panel.hands_free = True
        panel.audio_stop = threading.Event()

        panel.audio_event((panel.audio_stop, "emergency_pause", "stop"))
        self.assertTrue(panel.hands_free)
        self.assertFalse(panel.audio_stop.is_set())

        panel.audio_event((panel.audio_stop, "heard", ("Stop", None, time.monotonic())))
        self.assertTrue(panel.hands_free)
        self.assertFalse(panel.audio_stop.is_set())

        # Explicit mic pause still pauses the mic as intended.
        panel.audio_event((panel.audio_stop, "heard", ("stop listening", None, time.monotonic())))
        self.assertFalse(panel.hands_free)
        self.assertTrue(panel.audio_stop.is_set())


class ScrollUntilVisibleTests(unittest.TestCase):
    def test_parse_scroll_until_and_matching(self):
        sess = sc.ScrollSession()
        cases = [
            ("keep scrolling down till you see LinkedIn", "down", "LinkedIn"),
            ("keep scrolling until you see the submit button", "down", "the submit button"),
            ("scroll down till you find resume upload", "down", "resume upload"),
            ("scroll up until you see email address", "up", "email address"),
            ("keep scrolling till it shows Why do you want to join", "down", "Why do you want to join"),
        ]
        for phrase, exp_dir, exp_target in cases:
            with self.subTest(phrase=phrase):
                cmd = sc.parse_scroll_command(phrase, sess)
                self.assertIsNotNone(cmd)
                self.assertTrue(cmd.continuous)
                self.assertEqual(cmd.direction, exp_dir)
                self.assertEqual(cmd.until_text, exp_target)
                self.assertIsNone(clarifier.assess_command(phrase))

        # Compound action after scroll-until still routes to CUA.
        self.assertIsNone(sc.parse_scroll_command("keep scrolling down until you see LinkedIn and click it", sess))

        # Visible text matching handles ASR splits and wrapper words.
        visible = ("Application Form", "Your LinkedIn Profile URL *", "Submit")
        self.assertIsNotNone(sc.matches_scroll_target(visible, "LinkedIn"))
        self.assertIsNotNone(sc.matches_scroll_target(visible, "linked in"))
        self.assertIsNotNone(sc.matches_scroll_target(visible, "the submit button"))
        self.assertIsNone(sc.matches_scroll_target(visible, "GitHub repository"))

    def test_scroll_until_loop_stops_when_target_appears(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL)
        fake_target = (901, (123, "Form - Google Forms - Brave"))
        pages = [
            ("Full Name", "Email Address"),
            ("Phone Number", "Location"),
            ("LinkedIn Profile URL *", "Your answer"),
        ]
        idx = {"n": 0}

        def fake_texts(hwnd, app_exe=""):
            i = min(idx["n"], len(pages) - 1)
            return pages[i]

        def fake_burst(cmd, tgt, target, stop, *, speed_scale=1.0, continuous_step=False, pointer_callback=None):
            idx["n"] += 1
            return scroll_profiles.ScrollProfile("feed", 3, 3, 18)

        cmd = sc.parse_scroll_command("keep scrolling down till you see LinkedIn")
        tgt = sc.resolve_scroll_target(cmd, app_exe="brave.exe", window_title="Form - Google Forms - Brave")

        with patch.object(op, "foreground", return_value=901), \
             patch.object(op, "execute_scroll_burst", side_effect=fake_burst), \
             patch.object(panel, "_extract_target_identity", return_value=(901, "brave.exe", "Form - Google Forms - Brave")), \
             patch.object(panel, "_read_visible_content_texts", side_effect=fake_texts):
            ticks, msg = panel._run_continuous_scroll_loop(cmd, tgt, fake_target, threading.Event(), None)

        self.assertEqual(ticks, 2)
        self.assertIn("Found 'LinkedIn'", msg)
        self.assertFalse(panel._scroll_session.continuous_active)

    def test_scroll_until_precheck_returns_immediately_if_already_visible(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL)
        fake_target = (902, (123, "Form - Google Forms - Brave"))
        cmd = sc.parse_scroll_command("keep scrolling down till you see LinkedIn")
        tgt = sc.resolve_scroll_target(cmd, app_exe="brave.exe", window_title="Form - Google Forms - Brave")
        burst_mock = MagicMock()

        with patch.object(op, "execute_scroll_burst", burst_mock), \
             patch.object(panel, "_extract_target_identity", return_value=(902, "brave.exe", "Form - Google Forms - Brave")), \
             patch.object(panel, "_read_visible_content_texts", return_value=("LinkedIn URL *",)):
            ticks, msg = panel._run_continuous_scroll_loop(cmd, tgt, fake_target, threading.Event(), None)

        self.assertEqual(ticks, 0)
        self.assertIn("Found 'LinkedIn'", msg)
        burst_mock.assert_not_called()


class CopyPasteClipboardTests(unittest.TestCase):
    def test_sanitize_clipboard_preview_keeps_urls_and_redacts_secrets(self):
        self.assertEqual(
            clipboard_util.sanitize_clipboard_preview("https://www.linkedin.com/in/aakash-sharma"),
            "https://www.linkedin.com/in/aakash-sharma",
        )
        self.assertEqual(
            clipboard_util.sanitize_clipboard_preview("sk-1234567890abcdef123456"),
            "[redacted]",
        )
        self.assertEqual(
            clipboard_util.sanitize_clipboard_preview("hello", redact=True),
            "[redacted]",
        )

    def test_actuator_and_cua_runner_verify_ctrl_c_via_clipboard_not_pixel_delta(self):
        obs = P.AgentObservation(
            turn_id="t1", epoch=1, step=1, max_steps=5,
            goal="Open my LinkedIn profile, copy the link, and paste it in the text box",
            app_exe="brave.exe", window_title="Aakash | LinkedIn - Brave",
            cursor_norm=(500, 500),
            frame=P.ScreenFrame("", 640, 360, (0, 0, 1000, 1000), phash="0000000000000000"),
            hwnd=55,
        )
        driver = Mock()
        driver.foreground_hwnd.return_value = 55
        seq = {"v": 10}

        def fake_press(vks, **kw):
            if 0x11 in vks and ord("C") in vks:
                seq["v"] += 1

        driver.press_keys.side_effect = fake_press
        act = da.DesktopActuator(driver=driver, cursor_hide_settle_s=0.0)

        with patch.object(da, "get_clipboard_sequence", side_effect=lambda: seq["v"]), \
             patch.object(da, "read_clipboard_text", return_value="https://www.linkedin.com/in/aakash"):
            rec = act.execute(P.AgentAction("key", keys="ctrl+c"), obs, threading.Event(), verify_settle=True)

        self.assertEqual(rec.status, "changed")
        self.assertIn("Copied to clipboard", rec.detail)
        self.assertIn("linkedin.com/in/aakash", rec.detail)

        # Full streamed CuaRunner chain: ctrl+l > ctrl+c stays "changed" and step 2 receives Clip!
        perc = Mock()
        perc.reset.return_value = None
        perc.capture.side_effect = [obs, obs]
        seen_obs = []
        backend = Mock()
        step_counter = {"n": 0}

        def fake_decide(o, stop, on_action=None):
            seen_obs.append(o)
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                acts = [P.AgentAction("key", keys="ctrl+l"), P.AgentAction("key", keys="ctrl+c")]
                for a in acts:
                    if on_action:
                        on_action(a)
                return acts
            done_a = P.AgentAction("done")
            if on_action:
                on_action(done_a)
            return [done_a]

        backend.decide.side_effect = fake_decide
        with patch.object(da, "get_clipboard_sequence", side_effect=lambda: seq["v"]), \
             patch.object(da, "read_clipboard_text", return_value="https://www.linkedin.com/in/aakash"), \
             patch.object(cua_loop, "read_clipboard_text", return_value="https://www.linkedin.com/in/aakash"):
            res = cua_loop.CuaRunner(perc, act, backend, streaming_dispatch=True).run(obs.goal)

        self.assertEqual(res.status, "done")
        self.assertEqual(seen_obs[1].clipboard_preview, "https://www.linkedin.com/in/aakash")
        self.assertIn('Clip: "https://www.linkedin.com/in/aakash"', P.format_observation_text(seen_obs[1]))
        self.assertIn("ctrl+l>key!ctrl+c", P.RIL_SYSTEM_PROMPT)

    def test_tier0_copy_the_link_and_linkedin_alias(self):
        self.assertEqual(wd.website("linkedin"), "https://linkedin.com")
        self.assertEqual(quick_commands.quick_command("paste the link"), ("press", "ctrl+v"))
        # Box-targeted paste must NOT be hijacked by quick_command (needs CUA to click the box!).
        self.assertIsNone(quick_commands.quick_command("paste it in the LinkedIn text box"))

        sent_chords = []
        seq = {"v": 4}

        def fake_chord(hwnd, combo, stop):
            sent_chords.append(combo)
            if combo == "ctrl+c":
                seq["v"] += 1

        fake_target = (77, (456, "Profile | LinkedIn - Brave"))
        with patch.object(wd, "_refresh_external_target", return_value=fake_target), \
             patch.object(wd, "executable", return_value="brave.exe"), \
             patch.object(wd, "_activate_if_self"), \
             patch.object(wd, "_send_chord_direct", side_effect=fake_chord), \
             patch("app.clipboard_util.get_clipboard_sequence", side_effect=lambda: seq["v"]), \
             patch("app.clipboard_util.read_clipboard_text", return_value="https://www.linkedin.com/in/demo"):
            msg = wd.run_window_command("copy the link", fake_target, threading.Event())

        self.assertEqual(sent_chords, ["ctrl+l", "ctrl+c"])
        self.assertIn("Copied link: https://www.linkedin.com/in/demo", msg)


class Mistral5FlashDraftingTests(unittest.TestCase):
    def test_default_draft_model_is_mistral_5_flash_with_form_answer_detection(self):
        self.assertEqual(composition.DEFAULT_DRAFT_MODEL, "mistral-5-flash")

        for prompt in (
            "Draft an answer for why I want to join this company",
            "Properly draft something about my Skydive desktop agent",
            "For this question, write a short response explaining my AI projects",
            "Help me draft why I am a strong fit for this role",
        ):
            with self.subTest(prompt=prompt):
                intent = composition.detect_composition_start(prompt, app_exe="brave.exe", window_title="Application - Google Forms")
                self.assertIsNotNone(intent, f"Missed drafting prompt: {prompt!r}")
                self.assertTrue(intent.needs_high_intelligence)

        # Single-request call defaults to mistral-5-flash with reasoning_effort="low" and no temperature.
        calls = []

        class FakeResp:
            status = 200

            def read(self, _n=-1):
                return json.dumps({
                    "choices": [{"message": {"content": "I built Skydive to bring real-time voice desktop automation to Windows."}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 25},
                }).encode("utf-8")

        class FakeHTTPS:
            def __init__(self, host, timeout=20.0, **kw):
                self.sock = Mock()

            def request(self, method, path, body=None, headers=None):
                calls.append(json.loads(body.decode("utf-8")))

            def getresponse(self):
                return FakeResp()

            def close(self):
                pass

        with patch.object(http.client, "HTTPSConnection", FakeHTTPS):
            text, meta = composition.generate_composed_text(
                "Properly draft an answer about building Skydive",
                kind="answer",
                api_key="sk-test",
                cloud_enabled=True,
            )
        self.assertEqual(meta["model"], "mistral-5-flash")
        self.assertEqual(calls[0]["model"], "mistral-5-flash")
        self.assertEqual(calls[0].get("reasoning_effort"), "low")
        self.assertNotIn("temperature", calls[0])
        self.assertIn("Skydive", text)

    def test_long_drafted_text_is_not_truncated_in_cua_observation(self):
        long_draft = "I built Skydive, a real-time Windows desktop agent. " * 8
        self.assertGreater(len(long_draft), 350)
        obs = P.AgentObservation(
            turn_id="t1", epoch=1, step=1, max_steps=5,
            goal=f"User request: Draft an answer\nFocus the matching field and type this exact text:\n{long_draft}",
            app_exe="brave.exe", window_title="Google Forms - Brave",
            cursor_norm=(500, 500),
        )
        formatted = P.format_observation_text(obs, include_ui=False)
        self.assertIn(long_draft.strip(), formatted)


class RestartSessionButtonTests(unittest.TestCase):
    def test_restart_session_resets_api_cost_to_zero_and_clears_all_state(self):
        _, panel = _make_panel(self, mode=op.MODE_MISTRAL, debug=True)
        self.assertIsNotNone(panel.restart_btn)
        self.assertIsNotNone(panel.restart_drawer_btn)

        # Populate rich session state + non-zero Mistral API cost.
        panel.hands_free = True
        panel.audio_stop = threading.Event()
        api_cost.record_chat_usage(
            "mistral-5-flash",
            usage={"prompt_tokens": 5000, "completion_tokens": 800},
            source="cua",
        )
        api_cost.record_audio_usage("voxtral-mini-transcribe-realtime-3", seconds=45.0, source="stt_realtime")
        panel.poll()
        self.assertGreater(panel.cost_tracker.snapshot().total_usd, 0.0)
        self.assertNotEqual(panel.cost_label.cget("text"), "API $0.0000")

        fake_backend = MagicMock()
        fake_backend.session_id = "skydive-cua-oldsession"
        fake_backend.last_stats = {"ttft_ms": 210}
        fake_perc = MagicMock()
        panel._cua_backend = fake_backend
        panel._cua_perception = fake_perc
        panel._composition.start(kind="answer", target_hwnd=10, target_app_exe="brave.exe", text="Draft text")
        panel._scroll_session.record_scroll(direction="up", hwnd=10, app_exe="brave.exe", section="feed")
        panel._set_clarification(Clarification(question="Which one?", original_goal="open"))
        panel.pending.append(("stale", None, time.monotonic(), None, None, 0.0))
        panel._turn_counter = 7
        panel._set_request_text("leftover text")
        panel.activity.add("12:00:00", "Command", "old command", "turn-7")
        self.assertTrue(len(panel.activity.entries) >= 1)

        # Click the HUD Restart Session button!
        panel.restart_btn.invoke()
        panel.poll()

        snap = panel.cost_tracker.snapshot()
        self.assertEqual(snap.total_usd, 0.0)
        self.assertEqual(snap.calls, 0)
        self.assertEqual(panel.cost_label.cget("text"), "API $0.0000")
        self.assertIn("$0.0000 (0 calls)", panel.cost_detail.cget("text"))
        self.assertIn("$0.0000 (0 calls)", panel.activity.cost.cget("text"))
        self.assertFalse(panel._composition.active)
        self.assertEqual(panel._scroll_session.last_scroll_at, 0.0)
        self.assertIsNone(panel._pending_clarification)
        self.assertEqual(len(panel.pending), 0)
        self.assertEqual(panel._turn_counter, 0)
        self.assertEqual(panel.request.get("1.0", "end-1c"), "")
        self.assertNotEqual(fake_backend.session_id, "skydive-cua-oldsession")
        self.assertEqual(fake_backend.last_stats, {})
        fake_perc.reset.assert_called_once()
        # Mic state is preserved cleanly so user can start recording immediately!
        self.assertTrue(panel.hands_free)
        self.assertFalse(panel.audio_stop.is_set())
        self.assertIn("$0.0000", panel.status.cget("text"))


if __name__ == "__main__":
    unittest.main()
