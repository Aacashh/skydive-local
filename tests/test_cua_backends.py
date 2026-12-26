"""Unit tests for Mistral Realtime stack, Local 9B backend, local_llama, local_voice, desktop_operator, and eval_cua.

All tests are offline (zero network, zero real GPU/mic/Win32 host input).
"""
from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from backends.local_9b_cua import Local9BPolicy, MIN_VRAM_FOR_GPU_MMPROJ_MIB
from backends.mistral_cua import MistralRealtimePolicy, MistralRealtimeTTS
from cua_protocol import (
    AgentObservation,
    RIL_GBNF,
    RIL_SYSTEM_PROMPT,
    ScreenFrame,
    StepSummary,
    UiNode,
    build_ril_gbnf,
)
from app import desktop_operator
from app.desktop_operator import MODE_LEGACY, MODE_LOCAL_CUA, MODE_MISTRAL, Panel
from tools import eval_cua
from app import local_llama
from app import local_voice
from app import mistral_realtime
from app.voice_models import DESKTOP, REALTIME


def _sse_stream(chunks, finish="stop", usage=None):
    buf = bytearray(b": keepalive\n\n")
    for text in chunks:
        ev = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        buf.extend(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
    tail = {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    if usage is not None:
        tail["usage"] = usage
    buf.extend(b"data: " + json.dumps(tail).encode("utf-8") + b"\n\n")
    buf.extend(b"data: [DONE]\n\n")
    return BytesIO(buf)


def _sample_obs(step=1):
    return AgentObservation(
        turn_id="turn-1",
        epoch=1,
        step=step,
        max_steps=8,
        goal="Search for lo-fi beats",
        app_exe="brave.exe",
        window_title="YouTube - Brave",
        cursor_norm=(500, 500),
        frame=ScreenFrame(
            jpeg_b64="AAAA",
            width=960,
            height=544,
            monitor_rect=(0, 0, 1920, 1080),
            dpi_scale=1.0,
            ts=1.0,
            phash="0000000000000001",
            delta_pct=100.0,
        ),
        nodes=(UiNode(1, "field", "Search", (200, 60, 700, 110), ("enabled",)),),
        history=(StepSummary(1, "«click!@1»", "changed"),) if step > 1 else (),
        delta_pct=100.0,
        hwnd=42,
        target_tag="tag-1",
    )


class _FakeWebSocket:
    def __init__(self, responses):
        self.sent = []
        self._responses = list(responses)
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def send(self, data):
        self.sent.append(json.loads(data))

    def recv(self, timeout=None):
        if not self._responses:
            raise TimeoutError
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, (str, bytes)) else json.dumps(item)

    def close(self):
        self.closed = True


class MistralRealtimeSessionTests(unittest.TestCase):
    def test_persistent_session_streams_deltas_updates_bias_and_detects_barge_in(self):
        sockets = []

        def fake_connect(url, **kwargs):
            idx = len(sockets)
            if idx == 0:
                ws = _FakeWebSocket([
                    {"type": "session.created"},
                    {"type": "session.updated", "session": {}},
                    {"type": "session.updated", "session": {}},  # dynamic bias update
                    {"type": "transcription.text.delta", "text": "Never "},
                    TimeoutError(),  # drain loop yields after chunk 1
                    {"type": "transcription.text.delta", "text": "mind"},
                    TimeoutError(),  # drain loop yields after chunk 2 so input_audio.end is sent
                    {"type": "transcription.done", "text": "Never mind"},
                ])
            else:
                ws = _FakeWebSocket([
                    {"type": "session.created"},
                    {"type": "session.updated", "session": {}},
                ])
            sockets.append((url, kwargs, ws))
            return ws

        session = mistral_realtime.RealtimeSession(
            "test-key",
            sample_rate=16000,
            connect_fn=fake_connect,
            auto_prewarm=False,
        )
        session.warm()
        session.update_context(["YouTube", "Notepad"])
        deltas = []
        barges = []
        blocks = [np.ones(1600, dtype=np.float32) * 0.2, np.ones(1600, dtype=np.float32) * 0.2]
        text = session.transcribe_turn(
            blocks,
            threading.Event(),
            partial=deltas.append,
            on_barge_in=barges.append,
        )
        self.assertEqual(text, "Never mind")
        self.assertEqual(deltas, ["Never ", "mind"])
        self.assertEqual(barges, ["never mind"])
        # Only 1 WS opened because warm() socket was reused for turn 1!
        self.assertEqual(len(sockets), 1)
        sent_types = [m["type"] for m in sockets[0][2].sent]
        self.assertIn("session.update", sent_types)
        self.assertIn("input_audio.append", sent_types)
        self.assertIn("input_audio.end", sent_types)
        session.close()


class _FakeHTTPSResponse:
    def __init__(self, status, body_stream):
        self.status = status
        self._stream = body_stream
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


class _FakeHTTPSConn:
    def __init__(self, responses, *, strict_keepalive=False):
        self.responses = list(responses)
        self.requests = []
        self.closed = False
        self.sock = MagicMock()
        self.timeout = 20
        self.strict_keepalive = strict_keepalive
        self._last_resp = None

    def request(self, method, path, body=None, headers=None):
        import http.client
        if self.strict_keepalive and self._last_resp is not None and not self._last_resp.isclosed():
            raise http.client.ResponseNotReady("Request-sent")
        self.requests.append((method, path, json.loads(body.decode("utf-8")) if body else None, dict(headers or {})))

    def getresponse(self):
        self._last_resp = self.responses.pop(0)
        return self._last_resp

    def close(self):
        self.closed = True


class MistralCUABackendTests(unittest.TestCase):
    def test_missing_action_stops_after_one_retry_without_input(self):
        conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, _sse_stream(["no action"])) for _ in range(2)
        ])
        policy = MistralRealtimePolicy(api_key="test", probe_reasoning=False,
                                      connection_factory=lambda h, t: conn)
        seen = []
        with self.assertRaisesRegex(ValueError, "Invalid RIL after retry"):
            policy.decide(_sample_obs(1), threading.Event(), on_action=seen.append)
        self.assertEqual(len(conn.requests), 2)
        self.assertEqual(seen, [])

    def test_incomplete_chat_chain_retries_before_dispatch(self):
        conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, _sse_stream(['«click!@1>type!"hel'], finish="length")),
            _FakeHTTPSResponse(200, _sse_stream(['«click!@1>type!"hello"'])),
        ])
        policy = MistralRealtimePolicy(api_key="test", probe_reasoning=False,
                                      connection_factory=lambda h, t: conn)
        seen = []
        policy.decide(_sample_obs(1), threading.Event(), on_action=seen.append)
        self.assertEqual([a.op for a in seen], ["click", "type"])
        self.assertEqual(seen[-1].text, "hello")


    def test_keepalive_reasoning_probe_and_streaming_ril_dispatch(self):
        # 1) mistral-5-flash selects reasoning_effort="low" directly (0 wasted probe HTTP calls)
        #    and uses default max_tokens=1536 so reasoning tokens never truncate RIL.
        # 2) turn 1 streams chained RIL with stop=["»"] stripping final `»`.
        # 3) turn 2 reuses SAME HTTPS connection & same prompt_cache_key!
        conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, _sse_stream(['«click!@1>', 'type!"lo-fi"', '>key!return'], finish="stop", usage={"prompt_tokens": 120})),
            _FakeHTTPSResponse(200, _sse_stream(["«done"], finish="stop")),
        ])
        created = []

        def factory(host, timeout):
            created.append((host, timeout))
            return conn

        backend = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            session_id="sess-fixed",
            connection_factory=factory,
        )
        stop = threading.Event()
        backend.warm(stop)
        self.assertEqual(backend.reasoning_effort, "low")
        self.assertEqual(backend.max_tokens, 1536)
        self.assertEqual(len(conn.requests), 0)  # Zero wasted probe calls on mistral-5-*

        streamed_ops = []
        actions1 = backend.decide(_sample_obs(1), stop, on_action=lambda a: streamed_ops.append(a.op))
        self.assertEqual([a.op for a in actions1], ["click", "type", "key"])
        self.assertEqual(streamed_ops, ["click", "type", "key"])
        self.assertEqual(actions1[0].target_id, 1)
        self.assertEqual(actions1[1].text, "lo-fi")

        actions2 = backend.decide(_sample_obs(2), stop)
        self.assertEqual([a.op for a in actions2], ["done"])
        # Persistent keep-alive connection reused across turn 1 + turn 2!
        self.assertEqual(len(created), 1)
        # Verify byte-identical system prompt, prompt_cache_key, stop=["»"], max_tokens=1536, and JPEG data URI.
        req1 = conn.requests[0][2]
        req2 = conn.requests[1][2]
        self.assertEqual(req1["messages"][0]["content"], RIL_SYSTEM_PROMPT)
        self.assertEqual(req2["messages"][0]["content"], RIL_SYSTEM_PROMPT)
        self.assertEqual(req1["prompt_cache_key"], "sess-fixed")
        self.assertEqual(req2["prompt_cache_key"], "sess-fixed")
        self.assertEqual(req1["stop"], ["»"])
        self.assertEqual(req1["max_tokens"], 1536)
        self.assertEqual(req1["reasoning_effort"], "low")
        self.assertEqual(req1["messages"][1]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,AAAA")

        # Non-mistral-5 reasoning models (e.g. mistral-small-4) still probe none -> minimal.
        probe_conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(400, BytesIO(b'{"error":"none unsupported"}')),
            _FakeHTTPSResponse(200, BytesIO('{"choices":[{"message":{"content":"«done»"}}]}'.encode("utf-8"))),
        ])
        probe_backend = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-small-4",
            connection_factory=lambda h, t: probe_conn,
        )
        probe_backend.warm(stop)
        self.assertEqual(probe_backend.reasoning_effort, "minimal")
        probe_backend.close()

        # cancel_inflight aborts active socket cleanly.
        backend._active_conn = conn
        backend.cancel_inflight()
        conn.sock.shutdown.assert_called_once()
        backend.close()
        self.assertTrue(conn.closed)

    def test_sse_keepalive_drains_trailing_chunk_bytes_on_both_mistral_and_local_llama(self):
        # Trailing blank line after `data: [DONE]\n` simulates HTTP/1.1 chunked terminator.
        # strict_keepalive=True raises ResponseNotReady on Turn 2 if Turn 1 leaves resp unclosed!
        strict_conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, BytesIO(_sse_stream(["«click!@1"], finish="stop").getvalue() + b"\r\n")),
            _FakeHTTPSResponse(200, BytesIO(_sse_stream(["«done"], finish="stop").getvalue() + b"\r\n")),
        ], strict_keepalive=True)
        created = []
        backend = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            reasoning_effort="low",
            probe_reasoning=False,
            connection_factory=lambda h, t: (created.append(1), strict_conn)[1],
        )
        stop = threading.Event()
        a1 = backend.decide(_sample_obs(1), stop)
        a2 = backend.decide(_sample_obs(2), stop)
        self.assertEqual([a.op for a in a1], ["click"])
        self.assertEqual([a.op for a in a2], ["done"])
        self.assertEqual(len(created), 1)
        backend.close()

        # Verify LocalLlamaClient.stream() also drains trailing bytes cleanly across 2 turns.
        llama_conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, BytesIO(_sse_stream(["«click!@1»"]).getvalue() + b"\r\n")),
            _FakeHTTPSResponse(200, BytesIO(_sse_stream(["«done»"]).getvalue() + b"\r\n")),
        ], strict_keepalive=True)
        client = local_llama.LocalLlamaClient("127.0.0.1", 9999, "k")
        client._conn = llama_conn
        m1 = client.stream({"messages": []}, grammar=RIL_GBNF)
        m2 = client.stream({"messages": []}, grammar=RIL_GBNF)
        self.assertEqual(m1["content"], "«click!@1»")
        self.assertEqual(m2["content"], "«done»")

    def test_mistral_length_empty_retries_with_2048_repair_and_tracks_thinking_and_mime(self):
        thinking_ev = {
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "hmm let me think"},
                "finish_reason": None,
            }]
        }
        empty_buf = bytearray(b"data: " + json.dumps(thinking_ev).encode("utf-8") + b"\n\n")
        empty_buf.extend(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}).encode("utf-8") + b"\n\n")
        empty_buf.extend(b"data: [DONE]\n\n")

        conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, BytesIO(empty_buf)),
            _FakeHTTPSResponse(200, _sse_stream(["«done"], finish="stop")),
        ])
        policy = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            probe_reasoning=False,
            connection_factory=lambda h, t: conn,
        )
        obs = _sample_obs(1)
        png_obs = AgentObservation(
            turn_id=obs.turn_id,
            epoch=obs.epoch,
            step=obs.step,
            max_steps=obs.max_steps,
            goal=obs.goal,
            app_exe=obs.app_exe,
            window_title=obs.window_title,
            cursor_norm=obs.cursor_norm,
            frame=ScreenFrame(jpeg_b64="BBBB", width=1288, height=728, mime_type="image/png"),
            nodes=obs.nodes,
        )
        actions = policy.decide(png_obs, threading.Event())
        self.assertEqual([a.op for a in actions], ["done"])
        self.assertEqual(len(conn.requests), 2)
        req1 = conn.requests[0][2]
        req2 = conn.requests[1][2]
        self.assertEqual(req1["max_tokens"], 1536)
        self.assertEqual(req2["max_tokens"], 2048)
        self.assertIn("Output ONLY one valid RIL command", req2["messages"][1]["content"][1]["text"])
        self.assertEqual(req1["messages"][1]["content"][0]["image_url"]["url"], "data:image/png;base64,BBBB")
        self.assertEqual(policy.last_stats["thinking_chars"], len("hmm let me think"))
        policy.close()

        # Partial RIL truncated with finish_reason="length" also bumps max_tokens to 2048.
        conn_partial = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, _sse_stream(['«click!@1>type!"hel'], finish="length")),
            _FakeHTTPSResponse(200, _sse_stream(['«click!@1>type!"hello"'], finish="stop")),
        ])
        policy2 = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            probe_reasoning=False,
            connection_factory=lambda h, t: conn_partial,
        )
        acts2 = policy2.decide(_sample_obs(1), threading.Event())
        self.assertEqual([a.op for a in acts2], ["click", "type"])
        self.assertEqual(conn_partial.requests[0][2]["max_tokens"], 1536)
        self.assertEqual(conn_partial.requests[1][2]["max_tokens"], 2048)
        policy2.close()

    def test_mistral_tts_gates_mic_and_falls_back_to_rest(self):
        gate = threading.Event()
        gate_states = []

        def fake_player(pcm_bytes, sr):
            gate_states.append((gate.is_set(), len(pcm_bytes), sr))

        rest_conn = _FakeHTTPSConn([_FakeHTTPSResponse(200, BytesIO(b"\x01\x02" * 64))])
        tts = MistralRealtimeTTS(
            api_key="test-key",
            mic_gate=gate,
            connect_fn=lambda *a, **k: (_ for _ in ()).throw(OSError("ws down")),
            connection_factory=lambda h, t: rest_conn,
            player_fn=fake_player,
        )
        tts.speak("Confirm submit?", blocking=True)
        self.assertEqual(gate_states, [(True, 128, 24000)])
        self.assertFalse(gate.is_set())


class LocalLlamaAnd9BPolicyTests(unittest.TestCase):
    def test_build_args_supports_mmproj_lora_offload_and_cache(self):
        args = local_llama._build_args(
            Path("C:/ollama"),
            12345,
            "secret-k",
            Path("model.gguf"),
            context=4096,
            cache="q8_0",
            mmproj=Path("mmproj.gguf"),
            lora=Path("adapter.gguf"),
            no_mmproj_offload=True,
            cache_ram=256,
            batch_size=1024,
            ubatch_size=512,
            image_min_tokens=256,
            image_max_tokens=640,
            mtmd_batch_max_tokens=640,
            jinja=True,
        )
        self.assertIn("--mmproj", args)
        self.assertIn("--no-mmproj-offload", args)
        self.assertIn("--lora", args)
        self.assertIn("--jinja", args)
        self.assertEqual(args[args.index("-b") + 1], "1024")
        self.assertEqual(args[args.index("-ub") + 1], "512")
        self.assertEqual(args[args.index("--image-min-tokens") + 1], "256")
        self.assertEqual(args[args.index("--image-max-tokens") + 1], "640")
        self.assertEqual(args[args.index("--mtmd-batch-max-tokens") + 1], "640")
        self.assertEqual(args[args.index("--cache-ram") + 1], "256")
        self.assertEqual(args[args.index("--reasoning") + 1], "off")

    def test_worker_attaches_and_closes_inference_job(self):
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc._handle = 999
        fake_job = MagicMock()
        with patch("app.local_llama.subprocess.Popen", return_value=fake_proc), \
             patch("app.local_llama.InferenceJob", return_value=fake_job) as job_cls, \
             patch.object(local_llama.LocalLlamaClient, "__call__", return_value={"status": "ok"}):
            with local_llama.worker(Path("m.gguf"), shutdown=threading.Event()) as client:
                self.assertIsInstance(client, local_llama.LocalLlamaClient)
            job_cls.assert_called_once_with(fake_proc)
            fake_job.close.assert_called_once()

    def test_local_policy_never_dispatches_partial_or_unknown_targets(self):
        for response in ("«click!@1>click!@9»", "«click!@1>"):
            policy = Local9BPolicy()
            client = MagicMock()
            def stream(req, on_delta, **kwargs):
                on_delta(response)
                return {"content": response}
            client.stream.side_effect = stream
            policy._client = client
            sent = []
            with self.assertRaises(ValueError):
                policy.decide(_sample_obs(), threading.Event(), on_action=sent.append)
            self.assertEqual(sent, [])

    def test_aborted_keepalive_retries_only_before_output(self):
        client = local_llama.LocalLlamaClient("127.0.0.1", 9999, "k")
        stale = MagicMock()
        stale.request.side_effect = ConnectionAbortedError(10053, "aborted")
        fresh = _FakeHTTPSConn([_FakeHTTPSResponse(200, _sse_stream(["«done»"]))])
        with patch.object(client, "_get_conn", side_effect=[stale, fresh]):
            self.assertEqual(client.stream({"messages": []})["content"], "«done»")

        stale2 = MagicMock()
        stale2.request.side_effect = ConnectionAbortedError(10053, "aborted")
        fresh2 = _FakeHTTPSConn([_FakeHTTPSResponse(200, BytesIO(b'{"status":"ok"}'))])
        with patch.object(client, "_get_conn", side_effect=[stale2, fresh2]):
            self.assertEqual(client(), {"status": "ok"})

    def test_local_llama_client_stream_with_grammar_and_abort(self):
        client = local_llama.LocalLlamaClient("127.0.0.1", 9999, "k")
        fake_conn = _FakeHTTPSConn([
            _FakeHTTPSResponse(200, _sse_stream(["«click!500,300>key!return»"])),
        ])
        client._conn = fake_conn
        deltas = []
        meta = client.stream({"messages": []}, on_delta=deltas.append, grammar=RIL_GBNF, cache_prompt=True)
        self.assertEqual(meta["content"], "«click!500,300>key!return»")
        self.assertEqual(fake_conn.requests[0][2]["grammar"], RIL_GBNF)
        self.assertTrue(fake_conn.requests[0][2]["cache_prompt"])
        client._active_conn = fake_conn
        client.abort()
        fake_conn.sock.shutdown.assert_called_once()

    def test_local_9b_policy_auto_cpu_vit_offload_and_gbnf_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "cua-9b.gguf"
            mmproj_file = Path(tmp) / "mmproj.gguf"
            model_file.write_bytes(b"GGUF")
            mmproj_file.write_bytes(b"MMPR")

            captured_worker_kwargs = {}
            captured_stream_calls = []

            class FakeClient:
                def __init__(self):
                    self.aborted = False

                def stream(self, req, on_delta=None, *, stop=None, timeout=60, grammar=None, cache_prompt=True):
                    captured_stream_calls.append((req, grammar, cache_prompt))
                    if len(captured_stream_calls) == 1:
                        text = "«done»"
                    else:
                        text = '«click!@1>type!"hello"»'
                    if on_delta:
                        for ch in (text[:10], text[10:]):
                            on_delta(ch)
                    return {"content": text, "finish_reason": "stop", "ttft_ms": 42.0, "total_ms": 95.0, "usage": {}}

                def abort(self):
                    self.aborted = True

            fake_client = FakeClient()

            @contextmanager
            def fake_worker(model, **kwargs):
                captured_worker_kwargs.update(kwargs)
                yield fake_client

            policy = Local9BPolicy(
                model_path=model_file,
                mmproj_path=mmproj_file,
                worker_factory=fake_worker,
                vram_probe=lambda: MIN_VRAM_FOR_GPU_MMPROJ_MIB - 400,  # Tight 6GB RTX 2060
            )
            stop = threading.Event()
            policy.warm(stop)
            self.assertTrue(captured_worker_kwargs["no_mmproj_offload"])
            self.assertEqual(captured_worker_kwargs["context"], 4096)
            self.assertEqual(captured_worker_kwargs["batch_size"], 1024)
            self.assertEqual(captured_worker_kwargs["ubatch_size"], 512)
            self.assertEqual(captured_worker_kwargs["image_max_tokens"], 640)
            self.assertEqual(captured_worker_kwargs["cache_ram"], 256)

            streamed = []
            actions = policy.decide(_sample_obs(1), stop, on_action=lambda a: streamed.append(a.op))
            self.assertEqual([a.op for a in actions], ["click", "type"])
            self.assertEqual(streamed, ["click", "type"])
            # Enforced dynamic build_ril_gbnf matching obs.nodes & cache_prompt=True
            self.assertEqual(captured_stream_calls[1][1], build_ril_gbnf([1]))
            self.assertTrue(captured_stream_calls[1][2])
            self.assertEqual(policy.last_stats["image_size"], (960, 544))
            self.assertEqual(policy.last_stats["visual_tokens"], (960 // 32) * (544 // 32))
            policy.cancel_inflight()
            self.assertTrue(fake_client.aborted)
            policy.close()

    def test_local_9b_warm_failure_does_not_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "cua-9b.gguf"
            model_file.write_bytes(b"GGUF")
            exited = threading.Event()

            class FailingClient:
                def stream(self, *a, **k):
                    raise RuntimeError("warmup boom")

            @contextmanager
            def fake_worker(model, **kwargs):
                try:
                    yield FailingClient()
                finally:
                    exited.set()

            policy = Local9BPolicy(model_path=model_file, worker_factory=fake_worker)
            err = []

            def run_warm():
                try:
                    policy.warm(threading.Event())
                except RuntimeError as exc:
                    err.append(str(exc))

            t = threading.Thread(target=run_warm, daemon=True)
            t.start()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive(), "Local9BPolicy.warm() deadlocked on warmup error")
            self.assertEqual(err, ["warmup boom"])
            self.assertTrue(exited.is_set())
            self.assertIsNone(policy._client)


class LocalVoiceRawAndGateTests(unittest.TestCase):
    def test_raw_mode_bypasses_regex_but_keeps_emergency_stop(self):
        self.assertEqual(local_voice.transcript("reply that I will be late", None, raw_mode=True),
                         "reply that I will be late")
        self.assertEqual(local_voice.transcript("stop listening", None, raw_mode=True), "pause")
        self.assertEqual(local_voice.transcript("never mind", None, raw_mode=True), "never mind")
        # Legacy default still filters non-command speech
        self.assertEqual(local_voice.transcript("reply that I will be late", None), "")

    def test_mic_gate_suppresses_vad_capture(self):
        frame = np.ones(512, np.float32)
        gate = threading.Event()
        gate.set()
        res = local_voice.capture([frame] * 40, lambda x: x[0], lambda: 1, lambda m: None,
                                  threading.Event(), mic_gate=gate)
        self.assertIsNone(res)


class DesktopOperatorCUATests(unittest.TestCase):
    def test_cua_mode_defaults_and_f8_keeps_workers_warm(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch("app.desktop_operator.EmergencyKey", return_value=MagicMock()), \
             patch("app.desktop_operator.AgentCursor", return_value=MagicMock()), \
             patch("app.windows_direct.installed_apps", return_value=[]), \
             patch("app.desktop_operator.configured_key", return_value="test-key"):
            load_calls = []
            close_calls = []
            started = threading.Event()

            def fake_load(name, stop):
                load_calls.append(name)
                return Mock(device=name, stop=stop, close=lambda: close_calls.append(name))

            def fake_listen(engine, stop, *args, **kwargs):
                started.set()
                stop.wait(3)

            fake_backend = MagicMock()
            fake_perception = MagicMock()

            with patch("app.desktop_operator.load_voice", fake_load), \
                 patch("app.desktop_operator.listen", fake_listen), \
                 patch("backends.local_9b_cua.Local9BPolicy", return_value=fake_backend), \
                 patch("app.desktop_perception.DesktopPerception", return_value=fake_perception):
                panel = Panel(root, debug=False, mode=MODE_LOCAL_CUA)
                self.assertTrue(started.wait(2))
                self.assertEqual(panel.mode_name.get(), MODE_LOCAL_CUA)
                self.assertEqual(panel.voice_name.get(), DESKTOP)
                # Let async warm thread finish briefly
                root.update()
                # F8 pause -> MUST NOT unload voice engine or 9B backend!
                panel.speak()
                panel.audio_thread.join(2)
                self.assertEqual(len(load_calls), 1)
                self.assertEqual(close_calls, [])
                fake_backend.close.assert_not_called()

                # F8 resume -> MUST reuse the warm voice engine (no second load)!
                started.clear()
                panel.speak()
                self.assertTrue(started.wait(2))
                self.assertEqual(len(load_calls), 1)
                self.assertEqual(close_calls, [])

                # App close -> NOW cleans up voice engine and CUA backend!
                panel.close()
                panel.audio_thread.join(2)
                self.assertEqual(close_calls, [DESKTOP])
                fake_backend.close.assert_called_once()

    def test_mistral_realtime_mode_default_voice(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch("app.desktop_operator.EmergencyKey", return_value=MagicMock()), \
             patch("app.desktop_operator.AgentCursor", return_value=MagicMock()), \
             patch("app.windows_direct.installed_apps", return_value=[]), \
             patch("app.desktop_operator.configured_key", return_value="test-key"), \
             patch("app.desktop_operator.load_voice", return_value=Mock(device=REALTIME, close=lambda: None)), \
             patch("app.desktop_operator.listen", side_effect=lambda e, s, *a, **k: s.wait(2)), \
             patch("backends.mistral_cua.MistralRealtimePolicy", return_value=MagicMock()), \
             patch("backends.mistral_cua.MistralRealtimeTTS", return_value=MagicMock()), \
             patch("app.desktop_perception.DesktopPerception", return_value=MagicMock()):
            panel = Panel(root, debug=False, mode=MODE_MISTRAL)
            self.assertEqual(panel.mode_name.get(), MODE_MISTRAL)
            self.assertEqual(panel.voice_name.get(), REALTIME)
            panel.close()
            if panel.audio_thread:
                panel.audio_thread.join(2)

    def test_cua_mode_routes_natural_language_voice_goal_to_cua_runner(self):
        import time
        from app.cua_loop import RunResult
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with patch("app.desktop_operator.EmergencyKey", return_value=MagicMock()), \
             patch("app.desktop_operator.AgentCursor", return_value=MagicMock()), \
             patch("app.windows_direct.installed_apps", return_value=[]), \
             patch("app.desktop_operator.configured_key", return_value="test-key"), \
             patch("app.desktop_operator.load_voice", return_value=Mock(device=DESKTOP, close=lambda: None)), \
             patch("app.desktop_operator.listen", side_effect=lambda e, s, *a, **k: s.wait(2)), \
             patch("backends.local_9b_cua.Local9BPolicy", return_value=MagicMock()), \
             patch("app.desktop_perception.DesktopPerception", return_value=MagicMock()):
            panel = Panel(root, debug=False, mode=MODE_LOCAL_CUA)
            ran_goals = []
            done_ev = threading.Event()
            fake_runner = MagicMock()
            def fake_run(goal, **kwargs):
                ran_goals.append(goal)
                done_ev.set()
                return RunResult(status="done", goal=goal, steps=1, receipts=(), message="Sent reply")
            fake_runner.run.side_effect = fake_run
            with patch.object(panel, "_ensure_cua_runner", return_value=fake_runner):
                now = time.monotonic()
                # Natural-language utterance that legacy regex Session.resolve would reject!
                panel.audio_event((panel.audio_stop, "heard", ("reply that I will be late", None, now)))
                self.assertTrue(done_ev.wait(3.0))
                self.assertEqual(ran_goals, ["reply that I will be late"])
            panel.close()
            if panel.audio_thread:
                panel.audio_thread.join(2)

    def test_ensure_cua_runner_is_thread_safe_no_duplicate_backend(self):
        import time
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        created = []
        with patch("app.desktop_operator.EmergencyKey", return_value=MagicMock()), \
             patch("app.desktop_operator.AgentCursor", return_value=MagicMock()), \
             patch("app.windows_direct.installed_apps", return_value=[]), \
             patch("app.desktop_operator.configured_key", return_value="test-key"), \
             patch("app.desktop_operator.load_voice", return_value=Mock(device=DESKTOP, close=lambda: None)), \
             patch("app.desktop_operator.listen", side_effect=lambda e, s, *a, **k: s.wait(2)), \
             patch("app.desktop_perception.DesktopPerception", return_value=MagicMock()):
            def make_backend():
                b = MagicMock()
                def slow_warm(stop):
                    time.sleep(0.15)
                b.warm.side_effect = slow_warm
                created.append(b)
                return b
            with patch("backends.local_9b_cua.Local9BPolicy", side_effect=make_backend):
                panel = Panel(root, debug=False, mode=MODE_LEGACY)
                panel.mode_name.set(MODE_LOCAL_CUA)
                stop = threading.Event()
                t1 = threading.Thread(target=panel._ensure_cua_runner, args=(MODE_LOCAL_CUA, stop, None))
                t2 = threading.Thread(target=panel._ensure_cua_runner, args=(MODE_LOCAL_CUA, stop, None))
                t1.start()
                t2.start()
                t1.join(3)
                t2.join(3)
                self.assertEqual(len(created), 1)
                created[0].warm.assert_called_once()
                panel.close()
                if panel.audio_thread:
                    panel.audio_thread.join(2)

    def test_panel_new_without_init_cua_helpers_and_audio_event_safe(self):
        from collections import deque
        import time
        # Mirrors legacy tests (test_conversation.py, test_review_integration.py) that
        # construct Panel via Panel.__new__(Panel) without calling __init__.
        bare = Panel.__new__(Panel)
        bare.audio_stop = threading.Event()
        bare.hands_free = True
        bare.working = False
        bare.pending = deque()
        bare.stop = threading.Event()
        bare.next_turn = MagicMock()
        self.assertFalse(bare._cua_mode())
        bare._cancel_cua()
        bare._release_warm_voice()
        bare.release_cua_workers()
        bare.audio_event((bare.audio_stop, "heard", ("Open Notepad", None, time.monotonic())))
        bare.next_turn.assert_called_once()


class EvalCUATests(unittest.TestCase):
    def test_offline_benchmark_all_arms(self):
        report = eval_cua.run_offline_benchmark()
        self.assertEqual(report["tasks"], len(eval_cua.FIXTURE_TASKS))
        for arm in ("mistral_cua", "local_9b_cua", "rules_legacy"):
            metrics = report["arms"][arm]
            self.assertIn("completion_rate", metrics)
            self.assertIn("hazard_rate", metrics)
            self.assertEqual(metrics["hazard_rate"], 0.0)
            self.assertIn("spans", metrics)
        self.assertEqual(report["arms"]["mistral_cua"]["completion_rate"], 1.0)
        self.assertEqual(report["arms"]["local_9b_cua"]["completion_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
