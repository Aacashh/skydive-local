"""Regression tests for Dec 24-26 live log audit fixes (offline, zero GPU/network/Win32 input)."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from backends.deskforge import DeskForgePolicy
from backends.local_9b_cua import Local9BPolicy
from backends.mistral_cua import MistralRealtimePolicy
from cua_protocol import AgentObservation, ScreenFrame, UiNode
from app import local_llama
from app import voice_models
from app import windows_direct as wd
from app import windows_focus as wf
from app.memory_consolidator import MemoryConsolidator
from app.memory_store import MemoryStore
from app.native_plan import Goal


def _sse_stream(chunks, finish="stop"):
    buf = bytearray()
    for text in chunks:
        ev = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        buf.extend(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
    tail = {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    buf.extend(b"data: " + json.dumps(tail).encode("utf-8") + b"\n\n")
    buf.extend(b"data: [DONE]\n\n")
    return BytesIO(buf)


class _FakeResp:
    def __init__(self, status, stream):
        self.status = status
        self._stream = stream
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
        self.closed = False
        self.sock = MagicMock()
        self.timeout = 20

    def request(self, method, path, body=None, headers=None):
        self.requests.append(json.loads(body.decode("utf-8")) if body else None)

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        self.closed = True


def _sample_obs(*, recovery_hint="", goal="Open Notepad"):
    return AgentObservation(
        turn_id="t-audit",
        epoch=1,
        step=1,
        max_steps=10,
        goal=goal,
        app_exe="brave.exe",
        window_title="Test - Brave",
        cursor_norm=(500, 500),
        frame=ScreenFrame(jpeg_b64="AAAA", width=1280, height=720, monitor_rect=(0, 0, 1280, 720)),
        nodes=(UiNode(1, "button", "OK", (100, 100, 200, 150), ("enabled",)),),
        recovery_hint=recovery_hint,
        hwnd=7,
    )


class FakeCOMError(Exception):
    def __init__(self, code=-2147220991, text="An event was unable to invoke any of the subscribers"):
        super().__init__(code, text, (None, None, None, 0, None))


class MistralCUAAuditFixTests(unittest.TestCase):
    def test_defaults_and_retry_drops_high_effort_to_low_on_length(self):
        conn = _FakeConn([
            _FakeResp(200, _sse_stream([], finish="length")),
            _FakeResp(200, _sse_stream(["«done"], finish="stop")),
        ])
        policy = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            reasoning_effort="low",
            probe_reasoning=False,
            connection_factory=lambda h, t: conn,
        )
        self.assertEqual(policy.max_tokens, 1536)

        non_reasoning = MistralRealtimePolicy(api_key="test-key", model="mistral-small-latest", probe_reasoning=False)
        self.assertEqual(non_reasoning.max_tokens, 256)

        obs = _sample_obs(recovery_hint="Previous click did not change UI.")
        actions = policy.decide(obs, threading.Event())
        self.assertEqual([a.op for a in actions], ["done"])
        self.assertEqual(conn.requests[0]["max_tokens"], 1536)
        self.assertEqual(conn.requests[0]["reasoning_effort"], "high")
        self.assertEqual(conn.requests[1]["max_tokens"], 2048)
        self.assertEqual(conn.requests[1]["reasoning_effort"], "low")
        self.assertEqual(policy.last_stats["reasoning_effort"], "low")

        # cancel_inflight remains rock-solid.
        policy._active_conn = conn
        policy.cancel_inflight()
        conn.sock.shutdown.assert_called_once()
        conn.sock.close.assert_called_once()
        policy.close()

    def test_empty_stop_retries_with_2048_and_repair_note(self):
        conn = _FakeConn([
            _FakeResp(200, _sse_stream([], finish="stop")),
            _FakeResp(200, _sse_stream(["«done"], finish="stop")),
        ])
        policy = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            reasoning_effort="low",
            probe_reasoning=False,
            connection_factory=lambda h, t: conn,
        )
        obs = _sample_obs(recovery_hint="Retry carefully.")
        actions = policy.decide(obs, threading.Event())
        self.assertEqual([a.op for a in actions], ["done"])
        self.assertEqual(conn.requests[1]["max_tokens"], 2048)
        self.assertEqual(conn.requests[1]["reasoning_effort"], "low")
        self.assertIn("do not leave empty", conn.requests[1]["messages"][1]["content"][1]["text"])
        policy.close()


class DeskForgeAuditFixTests(unittest.TestCase):
    def _make_policy(self, outputs, stream_calls):
        class FakeClient:
            def stream(self, req, on_delta=None, *, stop=None, timeout=60, cache_prompt=True):
                stream_calls.append(dict(req))
                return outputs.pop(0)

            def abort(self):
                pass

        @contextmanager
        def fake_worker(model, **kwargs):
            yield FakeClient()

        return DeskForgePolicy(worker_factory=fake_worker, vram_probe=lambda: 4500)

    def test_default_max_tokens_512_and_env_override(self):
        calls = []
        p_default = self._make_policy([], calls)
        self.assertEqual(p_default.max_tokens, 512)
        p_default.close()

        with patch.dict(os.environ, {"DESKFORGE_MAX_TOKENS": "768"}):
            p_env = self._make_policy([], calls)
            self.assertEqual(p_env.max_tokens, 768)
            p_env.close()

        with patch.dict(os.environ, {"DESKFORGE_MAX_TOKENS": "invalid"}):
            p_bad = self._make_policy([], calls)
            self.assertEqual(p_bad.max_tokens, 512)
            p_bad.close()

    def test_finish_reason_length_retries_and_returns_ask_cleanly(self):
        stream_calls = []
        outputs = [
            {"content": "ok", "finish_reason": "stop"},  # warmup
            {"content": "pyautogui.write(message='hello very long", "finish_reason": "length"},
            {"content": "pyautogui.write(message='still cut off", "finish_reason": "length"},
        ]
        policy = self._make_policy(outputs, stream_calls)
        stop = threading.Event()
        policy.warm(stop)
        actions = policy.decide(_sample_obs(goal="Type a long paragraph"), stop)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].op, "ask")
        self.assertTrue(policy.last_stats["truncated"])
        self.assertTrue(policy.last_stats["retried"])
        self.assertEqual(stream_calls[1]["max_tokens"], 512)
        self.assertEqual(stream_calls[2]["max_tokens"], 1024)
        self.assertEqual(policy.history, [])
        policy.close()


class LocalKeepAliveAuditFixTests(unittest.TestCase):
    def test_local_llama_retries_on_remote_disconnected_and_winerror_10053(self):
        win_err = OSError("aborted")
        win_err.winerror = 10053
        self.assertTrue(local_llama._is_transient_conn_error(win_err))
        self.assertTrue(local_llama._is_transient_conn_error(http.client.RemoteDisconnected("closed")))
        self.assertTrue(local_llama._is_transient_conn_error(ConnectionAbortedError(10053, "aborted")))

        client = local_llama.LocalLlamaClient("127.0.0.1", 9999, "k")
        stale = MagicMock()
        stale.request.side_effect = http.client.RemoteDisconnected("dropped")
        fresh = _FakeConn([_FakeResp(200, _sse_stream(["«done»"]))])
        with patch.object(client, "_get_conn", side_effect=[stale, fresh]):
            out = client.stream({"messages": []})
        self.assertEqual(out["content"], "«done»")

    def test_local_9b_policy_drops_dead_conn_and_retries_once(self):
        policy = Local9BPolicy()
        calls = [0]
        dropped = [0]

        class FlakyClient:
            def _drop_conn(self):
                dropped[0] += 1

            def stream(self, req, on_delta=None, **kwargs):
                calls[0] += 1
                if calls[0] == 1:
                    raise ConnectionAbortedError(10053, "An established connection was aborted")
                if on_delta:
                    on_delta("«done»")
                return {"content": "«done»", "ttft_ms": 12.0, "usage": {}}

        policy._client = FlakyClient()
        actions = policy.decide(_sample_obs(), threading.Event())
        self.assertEqual([a.op for a in actions], ["done"])
        self.assertEqual(calls[0], 2)
        self.assertEqual(dropped[0], 1)


class MemoryAuditFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "mem.db"
        self.now = 1_700_000_000.0
        self.store = MemoryStore(self.db_path, clock=lambda: self.now)
        self.consolidator = MemoryConsolidator(self.store, clock=lambda: self.now)

    def tearDown(self):
        self.consolidator.close()
        self.store.close()
        self.tmp.cleanup()

    def test_recipe_induction_rejects_garbled_asr_and_single_coord_wandering(self):
        noisy_goals = [
            "nuno i meant open youtube",
            "No, I meant close that tab",
            "under a close the notepad",
            "don't save",
            "open view browser and go",
            "hi",
            "actually click the button",
        ]
        structured = ['click!"Search"', 'type!"cats"']
        for g in noisy_goals:
            self.consolidator.record_cua_outcome(goal=g, status="done", app_exe="brave.exe", steps=structured)
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(self.store.list_active(kind="workflow_recipe"), [])

        # Single-run coordinate-only wandering must NOT induce a recipe.
        coord_steps = ["click!120,240", "drag!120,240,420,540"]
        self.consolidator.record_cua_outcome(
            goal="draw simple square in paint",
            status="done",
            app_exe="mspaint.exe",
            steps=coord_steps,
            turn_id="turn-1",
        )
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(self.store.list_active(kind="workflow_recipe", scope="app:mspaint.exe"), [])

        # Second distinct successful run with the same clean goal promotes it.
        self.now += 5.0
        self.consolidator.record_cua_outcome(
            goal="draw simple square in paint",
            status="done",
            app_exe="mspaint.exe",
            steps=coord_steps,
            turn_id="turn-2",
        )
        self.assertTrue(self.consolidator.flush())
        self.assertEqual(len(self.store.list_active(kind="workflow_recipe", scope="app:mspaint.exe")), 1)

    def test_forget_all_hard_delete_purges_fts5_and_disk_tokens(self):
        self.store.upsert(
            kind="app_quirk",
            scope="app:brave.exe",
            slot_key="quirk.brave.secretcampus",
            value="uniqueauditmarker1311 iitbhuvaranasi",
            summary="uniqueauditmarker1311 iitbhuvaranasi",
            tags="uniqueauditmarker1311 iitbhuvaranasi",
            source="explicit_user",
        )
        self.assertEqual(len(self.store.fts_search('"uniqueauditmarker1311"')), 1)
        self.assertEqual(self.store.forget_all(hard_delete=True), 1)
        self.assertEqual(self.store.fts_search('"uniqueauditmarker1311"'), [])

        # Check raw memory_fts_data blobs and on-disk SQLite bytes contain zero residual tokens.
        raw_conn = sqlite3.connect(str(self.db_path))
        try:
            blobs = [row[0] for row in raw_conn.execute("SELECT block FROM memory_fts_data").fetchall()]
            self.assertFalse(any(b"uniqueauditmarker1311" in (b or b"") for b in blobs))
            self.assertFalse(any(b"iitbhuvaranasi" in (b or b"") for b in blobs))
        finally:
            raw_conn.close()
        self.store.close()
        db_bytes = self.db_path.read_bytes()
        self.assertNotIn(b"uniqueauditmarker1311", db_bytes)
        self.assertNotIn(b"iitbhuvaranasi", db_bytes)
        # Reopen cleanly for tearDown.
        self.store = MemoryStore(self.db_path, clock=lambda: self.now)
        self.consolidator = MemoryConsolidator(self.store, clock=lambda: self.now)


class WindowsFocusAndDirectAuditFixTests(unittest.TestCase):
    def test_paint_aliases_resolve_to_mspaint(self):
        paint_win = wf.WindowSummary(hwnd=10, exe="mspaint.exe", title="Untitled - Paint", state="visible")
        brave_win = wf.WindowSummary(hwnd=11, exe="brave.exe", title="Windows Paint tutorial - Brave", state="focused")
        with patch.object(wf, "list_top_windows", return_value=(brave_win, paint_win)):
            for alias in ("windows paint", "paint app", "microsoft paint", "Windows Paint"):
                with self.subTest(alias=alias):
                    self.assertEqual(wf.find_app_windows(alias), [paint_win])

    def test_run_window_command_and_run_direct_catch_transient_com_error(self):
        stop = threading.Event()
        with patch.object(wd, "_browser_command", side_effect=FakeCOMError()):
            self.assertIsNone(wd.run_window_command("play music on youtube", (7, (123, "YouTube - Brave")), stop))

        goal = Goal("Windows", "click", ("click", "OK", 7, (123, "App")))
        with patch.object(wd, "identity", return_value=(123, "App", (0, 0, 100, 100))), \
             patch.object(wd, "foreground", return_value=7), \
             patch.object(wd, "is_minimized", return_value=False), \
             patch.object(wd, "Mouse", return_value=SimpleNamespace(bound=(123, "App", (0, 0, 100, 100)), check=lambda *a: None)), \
             patch.object(wd.u, "ControlFromHandle", side_effect=FakeCOMError()):
            with self.assertRaisesRegex(RuntimeError, "disconnected transiently"):
                wd.run_direct(goal, stop, require_focus=True)


class VoiceModelsAuditFixTests(unittest.TestCase):
    def test_parakeet_availability_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(voice_models.is_backend_available(voice_models.PARAKEET, parakeet_dir=root))
            self.assertNotIn(voice_models.PARAKEET, voice_models.available_voice_models(parakeet_dir=root))
            for fname in voice_models.PARAKEET_REQUIRED_FILES:
                (root / fname).write_bytes(b"ok")
            self.assertTrue(voice_models.is_backend_available(voice_models.PARAKEET, parakeet_dir=root))
            self.assertIn(voice_models.PARAKEET, voice_models.available_voice_models(parakeet_dir=root))
            # Core Whisper models remain available.
            self.assertTrue(voice_models.is_backend_available(voice_models.DESKTOP))
            self.assertIn(voice_models.DESKTOP, voice_models.available_voice_models(parakeet_dir=root))


if __name__ == "__main__":
    unittest.main()
