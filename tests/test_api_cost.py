"""Comprehensive offline unit & integration tests for Mistral API cost accounting and HUD display."""
from __future__ import annotations

import gc
from io import BytesIO
import json
import threading
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app import api_cost
from app import composition
from app import desktop_operator as op
from app import mistral_realtime
from app import mistral_voice
from app import native_plan
from app import planner
from backends.mistral_cua import MistralRealtimePolicy, MistralRealtimeTTS
from cua_protocol import AgentObservation, ScreenFrame, UiNode


def _sse_stream(chunks, finish="stop", usage=None):
    buf = bytearray()
    for text in chunks:
        ev = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        buf.extend(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
    tail = {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    buf.extend(b"data: " + json.dumps(tail).encode("utf-8") + b"\n\n")
    if usage is not None:
        buf.extend(b"data: " + json.dumps({"choices": [], "usage": usage}).encode("utf-8") + b"\n\n")
    buf.extend(b"data: [DONE]\n\n")
    return BytesIO(buf)


class _FakeResp:
    def __init__(self, status, body):
        self.status = status
        self._stream = BytesIO(body) if isinstance(body, (bytes, bytearray)) else body
        self._closed = False

    def isclosed(self):
        return self._closed

    def read(self, n=-1):
        data = self._stream.read(n)
        if n == -1 or data == b"":
            self._closed = True
        return data

    def readline(self, n=-1):
        data = self._stream.readline(n)
        if data == b"":
            self._closed = True
        return data


class _FakeConn:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.sock = MagicMock()
        self.timeout = 20

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, body))

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        pass


class _FakeWS:
    def __init__(self, events):
        self._events = list(events)
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def send(self, payload):
        self.sent.append(json.loads(payload))

    def recv(self, timeout=None):
        if not self._events:
            raise TimeoutError
        item = self._events.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, (str, bytes)) else json.dumps(item)

    def close(self):
        pass


def _sample_obs():
    return AgentObservation(
        turn_id="t-cost",
        epoch=1,
        step=1,
        max_steps=5,
        goal="Click OK",
        app_exe="brave.exe",
        window_title="Test - Brave",
        cursor_norm=(500, 500),
        frame=ScreenFrame(jpeg_b64="AAAA", width=1288, height=728, monitor_rect=(0, 0, 1920, 1080)),
        nodes=(UiNode(1, "button", "OK", (100, 100, 200, 150)),),
        hwnd=42,
    )


class ApiCostMathTests(unittest.TestCase):
    def test_chat_pricing_including_cached_tokens(self):
        # mistral-5-flash: $0.21/M input, $0.025/M cached, $0.60/M output
        cost = api_cost.compute_chat_cost_usd(
            "mistral-5-flash",
            prompt_tokens=1_000_000,
            cached_tokens=600_000,
            completion_tokens=500_000,
        )
        expected = (400_000 * 0.21 + 600_000 * 0.025 + 500_000 * 0.60) / 1_000_000.0
        self.assertAlmostEqual(cost, expected, places=9)

        # mistral-large-latest: $0.70/M input, $0.07/M cached, $2.10/M output
        cost_large = api_cost.compute_chat_cost_usd(
            "mistral-large-latest",
            prompt_tokens=100_000,
            cached_tokens=0,
            completion_tokens=10_000,
        )
        self.assertAlmostEqual(cost_large, (100_000 * 0.70 + 10_000 * 2.10) / 1_000_000.0, places=9)

        # mistral-5-nano & mistral-small-latest
        self.assertAlmostEqual(
            api_cost.compute_chat_cost_usd("mistral-5-nano", prompt_tokens=1_000_000, completion_tokens=0),
            0.105,
            places=6,
        )
        self.assertAlmostEqual(
            api_cost.compute_chat_cost_usd("mistral-small-latest", prompt_tokens=1_000_000, completion_tokens=1_000_000),
            0.75,
            places=6,
        )

    def test_audio_and_tts_pricing_and_formatting(self):
        self.assertAlmostEqual(
            api_cost.compute_audio_cost_usd("voxtral-mini-transcribe-realtime-3", 60.0),
            0.008,
            places=9,
        )
        self.assertAlmostEqual(
            api_cost.compute_audio_cost_usd("voxtral-mini-latest", 60.0),
            0.0035,
            places=9,
        )
        self.assertAlmostEqual(
            api_cost.compute_tts_cost_usd("voxtral-mini-tts", 1000),
            0.013,
            places=9,
        )
        self.assertEqual(api_cost.format_usd(0.0), "$0.0000")
        self.assertEqual(api_cost.format_usd(0.00425), "$0.0043")
        self.assertEqual(api_cost.format_usd(1.256), "$1.26")

    def test_extract_token_usage_handles_prompt_tokens_details_and_clamps(self):
        p, c, o = api_cost.extract_token_usage({
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 1024},
        })
        self.assertEqual((p, c, o), (1200, 1024, 80))
        # Clamp cached <= prompt
        p2, c2, o2 = api_cost.extract_token_usage({"prompt_tokens": 100, "cached_tokens": 500, "completion_tokens": 20})
        self.assertEqual((p2, c2, o2), (100, 100, 20))


class AllMistralCallSitesAccountedTests(unittest.TestCase):
    def setUp(self):
        self.prev_tracker = api_cost.get_cost_tracker()
        self.tracker = api_cost.SessionCostTracker()
        api_cost.set_cost_tracker(self.tracker)

    def tearDown(self):
        api_cost.set_cost_tracker(self.prev_tracker)

    def test_mistral_cua_records_usage_retries_and_stream_options_fallback(self):
        # Attempt 1 returns 422 rejecting stream_options -> retries without stream_options ->
        # Attempt 2 returns truncated length WITH usage -> Attempt 3 succeeds WITH usage!
        # Both HTTP 200 attempts MUST be accounted for!
        conn = _FakeConn([
            _FakeResp(422, b'{"message": "Extra inputs are not permitted: stream_options"}'),
            _FakeResp(200, _sse_stream([], finish="length", usage={"prompt_tokens": 2000, "completion_tokens": 500})),
            _FakeResp(200, _sse_stream(["«done"], finish="stop", usage={
                "prompt_tokens": 2000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 1000},
            })),
        ])
        policy = MistralRealtimePolicy(
            api_key="sk-test",
            model="mistral-5-flash",
            reasoning_effort="low",
            probe_reasoning=False,
            connection_factory=lambda h, t: conn,
        )
        actions = policy.decide(_sample_obs(), threading.Event())
        self.assertEqual([a.op for a in actions], ["done"])
        self.assertFalse(policy._include_stream_options)
        snap = self.tracker.snapshot()
        self.assertEqual(snap.calls, 2)
        self.assertEqual(snap.prompt_tokens, 4000)
        self.assertEqual(snap.cached_tokens, 1000)
        self.assertEqual(snap.completion_tokens, 600)
        expected = (
            api_cost.compute_chat_cost_usd("mistral-5-flash", prompt_tokens=2000, completion_tokens=500)
            + api_cost.compute_chat_cost_usd("mistral-5-flash", prompt_tokens=2000, cached_tokens=1000, completion_tokens=100)
        )
        self.assertAlmostEqual(snap.chat_usd, expected, places=9)
        self.assertAlmostEqual(policy.last_stats["cost_usd"], expected, places=9)
        policy.close()

    def test_mistral_tts_ws_and_rest_accounted(self):
        import base64
        ws = _FakeWS([
            {"type": "audio.delta", "audio": base64.b64encode(b"\x00\x01" * 16).decode("ascii")},
            {"type": "audio.done"},
        ])
        tts = MistralRealtimeTTS(
            api_key="sk-test",
            connect_fn=lambda *a, **k: ws,
            player_fn=lambda pcm, sr: None,
        )
        tts.speak("Hello world!", blocking=True)
        snap = self.tracker.snapshot()
        self.assertEqual(snap.tts_characters, 12)
        self.assertAlmostEqual(snap.tts_usd, 12 * 13.0 / 1_000_000.0, places=9)

        # REST fallback also records cost
        rest_conn = _FakeConn([_FakeResp(200, b"\x00\x01" * 16)])
        tts_rest = MistralRealtimeTTS(
            api_key="sk-test",
            connect_fn=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ws down")),
            connection_factory=lambda h, t: rest_conn,
            player_fn=lambda pcm, sr: None,
        )
        tts_rest.speak("Fallback!", blocking=True)
        snap2 = self.tracker.snapshot()
        self.assertEqual(snap2.tts_characters, 12 + 9)

    def test_composition_drafting_accounted(self):
        payload = json.dumps({
            "choices": [{"message": {"content": "Hi Alex, ready for demo."}}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 50},
        }).encode("utf-8")
        conn = _FakeConn([_FakeResp(200, payload)])
        with patch("app.composition.http.client.HTTPSConnection", return_value=conn):
            text, meta = composition.generate_composed_text(
                "Draft email to Alex",
                api_key="sk-test",
                model="mistral-large-latest",
            )
        self.assertEqual(text, "Hi Alex, ready for demo.")
        self.assertGreater(meta["cost_usd"], 0.0)
        snap = self.tracker.snapshot()
        expected = api_cost.compute_chat_cost_usd("mistral-large-latest", prompt_tokens=400, completion_tokens=50)
        self.assertAlmostEqual(snap.total_usd, expected, places=9)
        self.assertEqual(dict(snap.by_source)["composition"], expected)

    def test_voxtral_realtime_and_batch_stt_accounted(self):
        ws = _FakeWS([
            {"type": "session.created"},
            {"type": "session.updated", "session": {}},
            TimeoutError(),
            TimeoutError(),
            TimeoutError(),
            {"type": "transcription.done", "text": "scroll down"},
        ])
        session = mistral_realtime.RealtimeSession(
            "sk-test",
            sample_rate=16000,
            connect_fn=lambda *a, **k: ws,
            auto_prewarm=False,
        )
        # 1.5 seconds of 16 kHz mono audio = 24,000 samples
        blocks = [np.ones(8000, dtype=np.float32) * 0.1] * 3
        out = session.transcribe_turn(blocks, threading.Event())
        self.assertEqual(out, "scroll down")
        snap = self.tracker.snapshot()
        self.assertAlmostEqual(snap.audio_seconds, 1.5, places=3)
        self.assertAlmostEqual(snap.stt_usd, (1.5 / 60.0) * 0.008, places=9)
        session.close()

        # Batch STT (2.0 seconds)
        batch_conn = _FakeConn([_FakeResp(200, json.dumps({"text": "open notepad"}).encode("utf-8"))])
        with patch.object(mistral_voice, "HTTPSConnection", return_value=batch_conn):
            res = mistral_voice.transcribe(np.ones(32000, dtype=np.float32) * 0.1, "sk-test", threading.Event())
        self.assertEqual(res, "open notepad")
        snap2 = self.tracker.snapshot()
        self.assertAlmostEqual(snap2.audio_seconds, 3.5, places=3)
        self.assertAlmostEqual(
            snap2.stt_usd,
            (1.5 / 60.0) * 0.008 + (2.0 / 60.0) * 0.0035,
            places=9,
        )

    def test_native_plan_and_planner_accounted(self):
        np_body = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": '{"steps":["note hi"]}'}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 25},
        }).encode("utf-8")
        with patch.object(native_plan, "HTTPSConnection", return_value=_FakeConn([_FakeResp(200, np_body)])):
            steps = native_plan.language_steps("write hi", "sk-test", "system")
        self.assertEqual(steps, ["note hi"])

        pl_body = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": '{"question":"","actions":[{"op":"note","target":"","value":"hi","points":[]}]}'}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 40},
        }).encode("utf-8")
        with patch.object(planner, "HTTPSConnection", return_value=_FakeConn([_FakeResp(200, pl_body)])):
            acts = planner.cloud("note hi", "sk-test", None, planner.initial(), [])
        self.assertEqual(len(acts), 1)

        snap = self.tracker.snapshot()
        self.assertEqual(snap.calls, 2)
        self.assertIn("native_plan", dict(snap.by_source))
        self.assertIn("planner", dict(snap.by_source))
        self.assertGreater(snap.chat_usd, 0.0)


class HudSessionCostDisplayTests(unittest.TestCase):
    def test_hud_and_debug_window_display_live_session_cost(self):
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
            panel = op.Panel(root, debug=True, mode=op.MODE_MISTRAL)

        def cleanup():
            try:
                panel.close()
            except Exception:
                pass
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

        self.addCleanup(cleanup)

        # Starts at $0.0000
        self.assertEqual(panel.cost_label.cget("text"), "API $0.0000")
        self.assertIn("$0.0000", panel.cost_detail.cget("text"))
        self.assertIn("$0.0000", panel.activity.cost.cget("text"))

        # Record chat + STT + TTS usage from any thread -> poll() refreshes HUD + drawer + debug window!
        api_cost.record_chat_usage(
            "mistral-5-flash",
            usage={"prompt_tokens": 10_000, "completion_tokens": 1_000, "prompt_tokens_details": {"cached_tokens": 5_000}},
            source="cua",
        )
        api_cost.record_audio_usage("voxtral-mini-transcribe-realtime-3", seconds=30.0, source="stt_realtime")
        api_cost.record_tts_usage("voxtral-mini-tts", characters=100, source="tts_ws")
        panel.poll()

        expected_total = (
            api_cost.compute_chat_cost_usd("mistral-5-flash", prompt_tokens=10_000, cached_tokens=5_000, completion_tokens=1_000)
            + api_cost.compute_audio_cost_usd("voxtral-mini-transcribe-realtime-3", 30.0)
            + api_cost.compute_tts_cost_usd("voxtral-mini-tts", 100)
        )
        expected_hud = f"API {api_cost.format_usd(expected_total)}"
        self.assertEqual(panel.cost_label.cget("text"), expected_hud)
        self.assertEqual(panel.cost_label.cget("fg"), op.HUD_MINT)
        self.assertIn("LLM", panel.cost_detail.cget("text"))
        self.assertIn("STT", panel.cost_detail.cget("text"))
        self.assertIn("TTS", panel.cost_detail.cget("text"))
        self.assertEqual(panel.activity.cost.cget("text"), panel.cost_detail.cget("text"))


if __name__ == "__main__":
    unittest.main()
