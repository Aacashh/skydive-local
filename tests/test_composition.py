"""Unit tests for multi-turn composition, single-request drafting escalation, and voice hardening."""
import http.client
import json
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.composition import (
    CompositionIntent,
    CompositionSession,
    FollowupAction,
    classify_followup,
    detect_composition_start,
    generate_composed_text,
    strip_model_preamble,
)
from app.conversation import Session, Speech
from app.local_voice import (
    DEFAULT_MAX_FRAMES,
    DICTATION_ENDPOINT_FRAMES,
    LocalVoice,
    VoxtralVoice,
    capture,
    command,
    is_tight_barge_in,
    listen as voice_listen,
)
from app.mistral_realtime import (
    DICTATION_RECORD_SECONDS,
    RealtimeSession,
    TransientVoxtralError,
    detect_barge_in,
)
from app import pipeline


class CompositionDetectionTests(unittest.TestCase):
    def test_detects_high_intelligence_drafting_intents(self):
        cases = [
            ("Write a professional email to Alex about delaying the demo", "email", "Alex"),
            ("Draft an email asking Sarah for the Q4 numbers", "email", "Sarah"),
            ("Compose a friendly message to Ria wishing her happy birthday", "message", "Ria"),
            ("Reply to John politely declining the meeting", "message", "John"),
            ("Write a summary of the sprint goals", "document", ""),
            ("Draft a note about tomorrow's release checklist", "note", ""),
        ]
        for text, expected_kind, expected_hint in cases:
            with self.subTest(text=text):
                intent = detect_composition_start(text)
                self.assertIsInstance(intent, CompositionIntent)
                self.assertEqual(intent.kind, expected_kind)
                self.assertTrue(intent.needs_high_intelligence)
                self.assertEqual(intent.target_hint, expected_hint)

    def test_detects_verbatim_dictation_and_long_typing(self):
        intent_msg = detect_composition_start(
            "Type a message saying hey there I am typing using my new project"
        )
        self.assertIsNotNone(intent_msg)
        self.assertEqual(intent_msg.kind, "message")
        self.assertFalse(intent_msg.needs_high_intelligence)
        self.assertIn("hey there", intent_msg.literal_text.casefold())

        intent_dict = detect_composition_start(
            "Dictate: If you are reading this text then it is successful.",
            app_exe="notepad.exe",
        )
        self.assertIsNotNone(intent_dict)
        self.assertEqual(intent_dict.kind, "note")
        self.assertFalse(intent_dict.needs_high_intelligence)
        self.assertTrue(intent_dict.literal_text.startswith("If you are reading"))

        intent_mode = detect_composition_start("Start dictating", app_exe="WhatsApp.exe")
        self.assertIsNotNone(intent_mode)
        self.assertEqual(intent_mode.kind, "message")
        self.assertFalse(intent_mode.needs_high_intelligence)
        self.assertEqual(intent_mode.literal_text, "")

        # Long verbatim >= 8 words
        intent_long = detect_composition_start(
            "Type hello everyone please review the attached slides before our morning standup"
        )
        self.assertIsNotNone(intent_long)
        self.assertFalse(intent_long.needs_high_intelligence)

    def test_ignores_short_typing_and_desktop_commands(self):
        for text in ("type hello", "type youtube.com", "open Notepad", "click Send", "scroll down", "draw a sun"):
            with self.subTest(text=text):
                self.assertIsNone(detect_composition_start(text))


class CompositionSessionAndFollowupTests(unittest.TestCase):
    def test_session_ttl_undo_and_chat_app_property(self):
        session = CompositionSession(ttl_s=180.0)
        session.start(
            kind="message",
            target_hwnd=101,
            target_app_exe="WhatsApp.exe",
            target_title="WhatsApp",
            text="First draft",
            now=100.0,
        )
        self.assertTrue(session.is_chat_app)
        self.assertFalse(session.is_expired(now=279.0))
        self.assertTrue(session.is_expired(now=281.0))

        session.record_text("Second draft", now=110.0)
        session.record_text("Third draft", now=120.0)
        self.assertEqual(session.undo(now=125.0), "Second draft")
        self.assertEqual(session.undo(now=126.0), "First draft")
        self.assertIsNone(session.undo(now=127.0))

        session.clear()
        self.assertFalse(session.active)
        self.assertEqual(session.text, "")
        self.assertFalse(session.is_chat_app)

    def test_followup_continuity_controls_and_escape(self):
        session = CompositionSession()
        session.start(
            kind="email",
            target_hwnd=42,
            target_app_exe="OUTLOOK.EXE",
            target_title="Inbox - Outlook",
            text="Hi Alex, let's meet tomorrow.",
            now=10.0,
        )

        # Rewrite / edit -> high intelligence
        act = classify_followup("make it more formal", session, current_hwnd=42, current_app="OUTLOOK.EXE", now=20.0)
        self.assertEqual(act.action, "rewrite_or_edit")
        self.assertTrue(act.needs_high_intelligence)

        act_rep = classify_followup("replace tomorrow with Friday", session, current_hwnd=42, current_app="OUTLOOK.EXE", now=21.0)
        self.assertEqual(act_rep.action, "rewrite_or_edit")
        self.assertTrue(act_rep.needs_high_intelligence)

        act_para = classify_followup("add a paragraph about the agenda", session, current_hwnd=42, current_app="OUTLOOK.EXE", now=22.0)
        self.assertEqual(act_para.action, "rewrite_or_edit")

        # Undo, read back, send (gated!), finish, cancel
        self.assertEqual(classify_followup("undo", session, current_hwnd=42, now=23.0).action, "undo_edit")
        self.assertEqual(classify_followup("read it back", session, current_hwnd=42, now=24.0).action, "read_back")
        send_act = classify_followup("send the email", session, current_hwnd=42, now=25.0)
        self.assertEqual(send_act.action, "send")
        self.assertEqual(send_act.reason, "requires_confirmation")
        self.assertEqual(classify_followup("done", session, current_hwnd=42, now=26.0).action, "finish")
        self.assertEqual(classify_followup("discard draft", session, current_hwnd=42, now=27.0).action, "cancel")

        # Append verbatim / new paragraph / natural continuation
        app_act = classify_followup("add I will send the deck tonight", session, current_hwnd=42, now=28.0)
        self.assertEqual(app_act.action, "append_verbatim")
        self.assertEqual(app_act.text, "I will send the deck tonight")

        np_act = classify_followup("new paragraph Looking forward to it.", session, current_hwnd=42, now=29.0)
        self.assertEqual(np_act.action, "append_verbatim")
        self.assertEqual(np_act.text, "\n\nLooking forward to it.")

        cont = classify_followup("See you at 10 AM.", session, current_hwnd=42, now=30.0)
        self.assertEqual(cont.action, "append_verbatim")
        self.assertEqual(cont.reason, "continuation")

        # Explicit desktop escape commands
        for cmd in ("open Paint", "go to youtube.com", "click Refresh", "scroll down", "new tab", "close Notepad"):
            with self.subTest(cmd=cmd):
                self.assertEqual(classify_followup(cmd, session, current_hwnd=42, now=31.0).action, "escape")

        # Unrelated app switch escapes cleanly
        sw = classify_followup("hello there", session, current_hwnd=999, current_app="mspaint.exe", now=32.0)
        self.assertEqual(sw.action, "escape")
        self.assertEqual(sw.reason, "app_switched")

        # Expired session escapes cleanly
        exp = classify_followup("add more", session, current_hwnd=42, now=200.0)
        self.assertEqual(exp.action, "escape")
        self.assertEqual(exp.reason, "session_expired")

    def test_conversation_draft_aliases_keep_existing_behavior(self):
        conv = Session()
        sp = Speech(onset=1.0, editor=None)
        conv.resolve("start drafting a message hello world", sp, 1.0)
        self.assertEqual(conv.resolve("read it back", sp, 2.0).message, "hello world")
        self.assertEqual(conv.resolve("discard draft", sp, 3.0).message, "Draft discarded.")
        self.assertEqual(conv.resolve("show draft", sp, 4.0).message, "No pending message.")


class FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status = status
        self._raw = json.dumps(body).encode("utf-8")

    def read(self, _limit=-1):
        return self._raw


class GenerateComposedTextTests(unittest.TestCase):
    def test_strip_model_preamble_and_fences(self):
        raw = "Here is your email:\n\n```text\nDear Alex,\n\nWe need to reschedule.\n```"
        self.assertEqual(strip_model_preamble(raw), "Dear Alex,\n\nWe need to reschedule.")
        self.assertEqual(strip_model_preamble("Sure! Here's the revised message:\n\"See you soon.\""), "See you soon.")

    def test_single_request_and_fallback_to_mistral_5_flash(self):
        calls = []

        class FakeHTTPS:
            def __init__(self, host, timeout=20.0, **kwargs):
                self.host = host
                self.timeout = timeout
                self.sock = Mock()

            def request(self, method, path, body=None, headers=None):
                calls.append((method, path, json.loads(body.decode("utf-8"))))

            def getresponse(self):
                if len(calls) == 1:
                    return FakeResponse(429, {"error": "rate limit"})
                return FakeResponse(
                    200,
                    {"choices": [{"message": {"content": "Here is your email:\nDear Alex,\nSee you Friday."}}]},
                )

            def close(self):
                pass

        with patch.object(http.client, "HTTPSConnection", FakeHTTPS):
            text, meta = generate_composed_text(
                "Make it more formal",
                kind="email",
                existing_text="hey alex let's do friday",
                api_key="test-key",
                cloud_enabled=True,
                model="mistral-large-latest",
            )
        self.assertEqual(text, "Dear Alex,\nSee you Friday.")
        self.assertTrue(meta["used_cloud"])
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["model"], "mistral-5-flash")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][2]["model"], "mistral-large-latest")
        self.assertEqual(calls[1][2]["model"], "mistral-5-flash")
        self.assertFalse(calls[1][2]["stream"])
        self.assertNotIn("temperature", calls[1][2])

    def test_cloud_disabled_or_missing_key_falls_back_gracefully(self):
        text, meta = generate_composed_text("polish this", existing_text="hi there", api_key="k", cloud_enabled=False)
        self.assertEqual(text, "hi there")
        self.assertFalse(meta["used_cloud"])
        self.assertEqual(meta["reason"], "cloud_disabled")

        text2, meta2 = generate_composed_text("polish this", existing_text="hi there", api_key="", cloud_enabled=True)
        self.assertEqual(text2, "hi there")
        self.assertFalse(meta2["used_cloud"])
        self.assertEqual(meta2["reason"], "missing_api_key")

    def test_abort_hook_and_stop_event_cancel_inflight(self):
        stop = threading.Event()
        abort_hooks = []

        class BlockingHTTPS:
            def __init__(self, host, timeout=20.0, **kwargs):
                self.sock = Mock()

            def request(self, method, path, body=None, headers=None):
                stop.set()
                for fn in abort_hooks:
                    fn()

            def getresponse(self):
                raise OSError("socket closed")

            def close(self):
                pass

        with patch.object(http.client, "HTTPSConnection", BlockingHTTPS):
            text, meta = generate_composed_text(
                "rewrite politely",
                existing_text="no",
                api_key="test-key",
                cloud_enabled=True,
                stop=stop,
                register_abort=abort_hooks.append,
            )
        self.assertEqual(text, "")
        self.assertFalse(meta["used_cloud"])
        self.assertTrue(meta.get("cancelled"))
        self.assertTrue(abort_hooks)


class VoiceHardeningTests(unittest.TestCase):
    def test_capture_flushes_at_ceiling_when_enabled(self):
        frame = np.ones(512, np.float32)
        stop = threading.Event()
        blocks = [frame] * 680
        res = capture(
            blocks,
            lambda x: x[0],
            lambda: 99,
            lambda msg: None,
            stop,
            max_frames=DEFAULT_MAX_FRAMES,
            flush_on_limit=True,
        )
        self.assertIsNotNone(res)
        audio, target = res
        self.assertEqual(target, 99)
        self.assertEqual(len(audio), (DEFAULT_MAX_FRAMES + 1) * 512)

    def test_dictation_mode_extends_endpoint_frames_on_voice_engines(self):
        lv = LocalVoice.__new__(LocalVoice)
        lv._dictation_event = threading.Event()
        self.assertFalse(lv.is_dictation_mode())
        lv.set_dictation_mode(True)
        self.assertTrue(lv.is_dictation_mode())
        lv.set_dictation_mode(False)
        self.assertFalse(lv.is_dictation_mode())

        vv = VoxtralVoice.__new__(VoxtralVoice)
        vv._dictation_event = threading.Event()
        vv.realtime_session = Mock()
        vv.set_dictation_mode(True)
        self.assertTrue(vv.is_dictation_mode())
        vv.realtime_session.set_dictation_mode.assert_called_once_with(True)

        # Dynamic silence callable inside capture respects mid-turn dictation extension
        seen_sil = []
        frame = np.ones(512, np.float32)
        blocks = [frame] * 5 + [frame * 0] * DICTATION_ENDPOINT_FRAMES
        res = capture(
            blocks,
            lambda x: x[0],
            lambda: 1,
            lambda msg: None,
            threading.Event(),
            silence=lambda: DICTATION_ENDPOINT_FRAMES,
            flush_on_limit=True,
        )
        self.assertIsNotNone(res)
        self.assertEqual(len(res[0]), (5 + DICTATION_ENDPOINT_FRAMES) * 512)

    def test_tight_barge_in_and_media_verb_preservation(self):
        # Unambiguous partial barge-in commands fire immediately
        for phrase in ("cancel", "abort", "never mind", "no stop", "hold on", "pause listening", "stop listening"):
            with self.subTest(phrase=phrase):
                self.assertIn(is_tight_barge_in(phrase, partial=True), ("pause", "never mind"))
                self.assertTrue(detect_barge_in(phrase, partial=True))
        # Bare 'stop'/'pause' wait for final transcript so media verbs aren't aborted mid-clause
        for bare in ("stop", "pause"):
            with self.subTest(bare=bare):
                self.assertEqual(is_tight_barge_in(bare, partial=True), "")
                self.assertEqual(is_tight_barge_in(bare, partial=False), "pause")
                self.assertEqual(detect_barge_in(bare, partial=True), "")
                self.assertEqual(detect_barge_in(bare, partial=False), bare)
        for media in ("pause the", "stop the", "pause the video", "stop YouTube"):
            with self.subTest(media=media):
                self.assertEqual(is_tight_barge_in(media, partial=True), "")
                self.assertEqual(detect_barge_in(media, partial=True), "")
        self.assertEqual(command("no stop"), "pause")

    def test_pipeline_microphone_recovers_when_raise_on_overflow_false(self):
        block = np.zeros((320, 1), dtype=np.float32)
        flags = [True] * 10 + [False]
        reads = iter([(block, ov) for ov in flags])

        class FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def read(self, _n):
                return next(reads)

        fake_sd = SimpleNamespace(
            PortAudioError=RuntimeError,
            check_input_settings=lambda **kw: None,
            InputStream=lambda **kw: FakeStream(),
        )
        with patch.dict("sys.modules", {"sounddevice": fake_sd}):
            gen = pipeline.microphone(len(flags) / 50.0, raise_on_overflow=False)
            out = next(gen)
            self.assertEqual(len(out), 320)

    def test_listen_recovers_from_overflow_error(self):
        stop = threading.Event()
        calls = [0]
        events = []

        class FakeBlocks:
            def __init__(self, fail=False):
                self.fail = fail

            def __iter__(self):
                if self.fail:
                    raise RuntimeError("Microphone capture overran. Repeat the utterance.")
                stop.set()
                return iter([])

            def close(self):
                pass

        def fake_mic(seconds, raise_on_overflow=True):
            calls[0] += 1
            return FakeBlocks(fail=(calls[0] == 1))

        fake_engine = SimpleNamespace(device="Test", session=Mock(), is_dictation_mode=lambda: False)
        with patch("app.local_voice.microphone", side_effect=fake_mic):
            voice_listen(fake_engine, stop, lambda: None, lambda k, v: events.append((k, v)), endpoint_frames=16)
        self.assertEqual(calls[0], 2)
        self.assertTrue(any(k == "voice_status" and "recovering" in v.lower() for k, v in events))

    def test_listen_emits_voice_fallback_without_mic_error_on_retryable_exception(self):
        stop = threading.Event()
        done = threading.Event()
        events = []

        def record(kind, val):
            events.append((kind, val))
            if kind in ("voice_fallback", "mic_error"):
                stop.set()
                done.set()

        frame = np.ones(512, np.float32)

        class FakeBlocks:
            def __init__(self):
                self._sent = False

            def __iter__(self):
                if not self._sent:
                    self._sent = True
                    return iter([frame] * 5 + [frame * 0] * 24)
                stop.wait(timeout=1.0)
                return iter([])

            def close(self):
                pass

        fake_engine = SimpleNamespace(
            device="Test",
            session=Mock(),
            is_dictation_mode=lambda: False,
            decode=lambda _samples, **kw: (_ for _ in ()).throw(TransientVoxtralError("ws drop")),
        )
        with patch("app.local_voice.microphone", return_value=FakeBlocks()), \
             patch("app.local_voice.Detector", return_value=lambda x: x[0]):
            t = threading.Thread(
                target=voice_listen,
                args=(fake_engine, stop, lambda: None, record),
                kwargs={"endpoint_frames": 16},
                daemon=True,
            )
            t.start()
            self.assertTrue(done.wait(timeout=2.0))
            stop.set()
            t.join(timeout=2.0)

        kinds = [k for k, _ in events]
        self.assertIn("voice_fallback", kinds)
        self.assertNotIn("mic_error", kinds)

    def test_realtime_session_transient_error_and_dictation_flag(self):
        events = []
        session = RealtimeSession("test-key", auto_prewarm=False, sample_rate=16000)
        session.set_dictation_mode(True)
        self.assertTrue(session.is_dictation_mode())
        self.assertEqual(DICTATION_RECORD_SECONDS, 60)

        def fail_acquire(**kwargs):
            raise TimeoutError("ws timeout")

        with patch.object(session, "_acquire_socket", side_effect=fail_acquire):
            with self.assertRaises(TransientVoxtralError) as ctx:
                session.transcribe_turn(
                    iter([]),
                    threading.Event(),
                    retries=0,
                    on_error=events.append,
                )
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "voxtral_fallback")


if __name__ == "__main__":
    unittest.main()
