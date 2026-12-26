"""Offline unit tests for Benson GUI speed/control upgrades and external routing fixes."""
from __future__ import annotations

import io
import json
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

from cua_protocol import AgentAction, AgentObservation, ScreenFrame, UiNode
from app.cua_loop import CuaRunner
from app.desktop_actuator import DesktopActuator, Win32InputDriver
from app.desktop_perception import (
    BoundedUiaScanner,
    MISTRAL_VISION_PROFILE,
    QuickProbe,
    ScreenCapturer,
    _StableNodeIdTracker,
    annotate_retry_marker,
    diff_ui_nodes,
    encode_jpeg_b64,
)
from app.local_voice import VoxtralVoice
from app.mistral_realtime import RealtimeSession
from app.quick_commands import quick_command
from app import windows_direct as wd
from backends.mistral_cua import MistralRealtimePolicy, _parse_endpoint_url


def _make_obs(
    *,
    goal: str = "Test",
    nodes: tuple[UiNode, ...] = (),
    phash: str = "0000000000000000",
    recovery_hint: str = "",
    step: int = 1,
) -> AgentObservation:
    frame = ScreenFrame("", 640, 360, (0, 0, 1000, 1000), dpi_scale=1.0, phash=phash)
    return AgentObservation(
        turn_id="t1",
        epoch=1,
        step=step,
        max_steps=6,
        goal=goal,
        app_exe="brave.exe",
        window_title="Brave",
        cursor_norm=(500, 500),
        frame=frame,
        nodes=nodes,
        hwnd=101,
        recovery_hint=recovery_hint,
    )


class _FakeResp:
    def __init__(self, status: int, lines: list[bytes], headers: dict | None = None):
        self.status = status
        self._buf = list(lines)
        self._closed = False
        self._headers = headers or {}

    def readline(self, _n=-1):
        if self._buf:
            return self._buf.pop(0)
        return b""

    def read(self, _n=-1):
        self._closed = True
        return b"".join(self._buf)

    def getheader(self, name):
        return self._headers.get(name)

    def isclosed(self):
        return self._closed


class _FakeConn:
    def __init__(self, responses: list[_FakeResp]):
        self._responses = list(responses)
        self.requests: list[tuple[str, str, dict]] = []
        self.sock = None

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, json.loads(body.decode("utf-8")) if body else {}))

    def getresponse(self):
        return self._responses.pop(0)

    def close(self):
        pass


class PerceptionUpgradesTests(unittest.TestCase):
    def test_stable_node_ids_and_label_beside(self):
        tracker = _StableNodeIdTracker()
        id_a = tracker.assign((10, (1, 2, 3)))
        id_b = tracker.assign((10, (4, 5, 6)))
        self.assertEqual(id_a, 1)
        self.assertEqual(id_b, 2)
        self.assertEqual(tracker.assign((10, (1, 2, 3))), 1)
        # Wraps cleanly inside 1..99
        for i in range(120):
            nid = tracker.assign((10, (99, i)))
            self.assertTrue(1 <= nid <= 99)

        scanner = BoundedUiaScanner(scan_fn=lambda *a: ())
        raw = [
            (7, 100, 200, "field", "", (200, 100, 400, 130), ("editable",), "", ""),
        ]
        labels = [("Email", (120, 102, 195, 128))]
        nodes = scanner._finalize_candidates(10, raw, 24, text_labels=labels)
        self.assertEqual(nodes[0].name, "Email")

    def test_diff_ui_nodes_and_retry_marker_and_adaptive_jpeg(self):
        before = (
            UiNode(1, "button", "Loading", (10, 10, 100, 40)),
            UiNode(2, "checkbox", "Bold", (110, 10, 160, 40), states=("unchecked",)),
        )
        after = (
            UiNode(2, "checkbox", "Bold", (110, 10, 160, 40), states=("checked",)),
            UiNode(3, "button", "Save", (200, 10, 260, 40)),
        )
        diff = diff_ui_nodes(before, after)
        self.assertIn('+[' , diff)
        self.assertIn('Save', diff)
        self.assertIn('Loading', diff)
        self.assertIn('Bold', diff)
        self.assertLessEqual(len(diff), 140)

        src = Image.new("RGB", (400, 300), "white")
        marked = annotate_retry_marker(src, (500, 500))
        self.assertEqual(src.getpixel((200, 150)), (255, 255, 255))
        self.assertNotEqual(marked.tobytes(), src.tobytes())

        b64_hi = encode_jpeg_b64(marked, quality=88, subsampling=0)
        b64_lo = encode_jpeg_b64(marked, quality=76, subsampling=2)
        self.assertLess(len(b64_lo), len(b64_hi))

    def test_quick_probe_zero_encode_and_focused_ctrl_delta(self):
        img_a = Image.new("RGB", (320, 180), "black")
        img_b = Image.new("RGB", (320, 180), "white")
        cap = ScreenCapturer(profile=MISTRAL_VISION_PROFILE, grab_fn=lambda r: img_a)
        probe_a = cap.capture_raw_thumb(rect=(0, 0, 320, 180))
        self.assertEqual(probe_a.thumb_gray.shape, (72, 128))
        self.assertIsNotNone(probe_a.tile_grid)

        probe_b = QuickProbe(
            thumb_gray=np.asarray(img_b.convert("L").resize((128, 72)), dtype=np.int16),
            phash="ffffffffffffffff",
            monitor_rect=(0, 0, 320, 180),
            ts=time.monotonic(),
        )
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        states = iter([(101, "brave.exe", "Brave", False, (10, (0, 0, 0, 0))),
                       (101, "brave.exe", "Brave", False, (20, (5, 5, 6, 20)))])
        obs = _make_obs()
        actuator = DesktopActuator(
            driver=driver,
            quick_probe_fn=lambda **kw: probe_b,
            light_state_fn=lambda h: next(states),
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
        )
        actuator._last_probe_thumb = probe_a.thumb_gray
        delta = actuator.verify_settle_delta(obs, 101, threading.Event(), click_px=(160, 90))
        self.assertTrue(delta.changed)
        self.assertTrue(delta.focused_ctrl_changed)
        self.assertGreater(delta.global_delta_pct, 50.0)


class ActuatorUpgradesTests(unittest.TestCase):
    def test_uia_invoke_fast_path_risk_gate_and_fallback(self):
        btn = UiNode(1, "button", "Refresh", (100, 100, 200, 140))
        risky_btn = UiNode(2, "button", "Delete Account", (100, 160, 260, 200))
        obs = _make_obs(nodes=(btn, risky_btn))
        stop = threading.Event()

        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        invoke = Mock(return_value=(True, "UIA Invoke 'Refresh'"))
        act = DesktopActuator(driver=driver, uia_invoke_fn=invoke, cursor_hide_settle_s=0.0)
        rec = act.execute(AgentAction("click", target_id=1), obs, stop, verify_settle=False)
        self.assertEqual(rec.status, "ok")
        self.assertIn("UIA Invoke", rec.detail)
        driver.click.assert_not_called()

        # Risky button MUST be blocked BEFORE UIA invoke!
        invoke.reset_mock()
        rec_risky = act.execute(AgentAction("click", target_id=2), obs, stop, verify_settle=False)
        self.assertEqual(rec_risky.status, "blocked")
        invoke.assert_not_called()

        # Invoke failure seamlessly falls back to Win32 mouse click.
        invoke.return_value = (False, "unsupported")
        rec_fb = act.execute(AgentAction("click", target_id=1), obs, stop, verify_settle=False)
        self.assertEqual(rec_fb.status, "ok")
        driver.click.assert_called_once()

    def test_near_miss_10px_snapping(self):
        node = UiNode(1, "button", "OK", (100, 100, 200, 140))
        obs = _make_obs(nodes=(node,))
        act = DesktopActuator(driver=Mock(), snap_radius_px=10)
        # 6 px outside left edge -> snaps to node center (150, 120).
        self.assertEqual(act._resolve_target_px(AgentAction("click", x=94, y=120), obs), (150, 120))
        # 25 px away -> left untouched.
        self.assertEqual(act._resolve_target_px(AgentAction("click", x=75, y=120), obs), (75, 120))
        # Inside node -> exact sub-point kept untouched.
        self.assertEqual(act._resolve_target_px(AgentAction("click", x=115, y=110), obs), (115, 110))

    def test_clipboard_paste_skips_short_and_multiline(self):
        stop = threading.Event()
        self.assertFalse(Win32InputDriver._try_clipboard_paste("short", Mock(), stop))
        self.assertFalse(Win32InputDriver._try_clipboard_paste("a" * 30 + "\n" + "b", Mock(), stop))


class MistralPolicyAndVoiceUpgradesTests(unittest.TestCase):
    def test_endpoint_url_validation(self):
        host, port, path, tls = _parse_endpoint_url("https://openrouter.ai/api/v1")
        self.assertEqual((host, port, path, tls), ("openrouter.ai", None, "/api/v1/chat/completions", True))
        host2, port2, path2, tls2 = _parse_endpoint_url("http://127.0.0.1:8080/v1")
        self.assertEqual((host2, port2, path2, tls2), ("127.0.0.1", 8080, "/v1/chat/completions", False))
        with self.assertRaises(ValueError):
            _parse_endpoint_url("http://remote.example.com/v1")

    def test_early_stream_emits_before_end_and_no_dup_on_truncation(self):
        # First action completes, second action truncates mid-string -> NO retry, NO double click!
        lines = [
            b'data: {"choices":[{"delta":{"content":"\xc2\xabclick!@1>"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"type!\\"hel"},"finish_reason":"length"}]}\n',
            b"data: [DONE]\n",
        ]
        conn = _FakeConn([_FakeResp(200, lines)])
        pol = MistralRealtimePolicy(
            api_key="test-key",
            probe_reasoning=False,
            early_stream=True,
            connection_factory=lambda h, t: conn,
        )
        emitted = []
        acts = pol.decide(_make_obs(), threading.Event(), on_action=lambda a: emitted.append(a))
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].op, "click")
        self.assertEqual(acts, emitted)
        self.assertEqual(len(conn.requests), 1)

    def test_retry_429_and_fallback_model_on_503_and_adaptive_effort(self):
        r429 = _FakeResp(429, [b"rate limit"], headers={"Retry-After": "0.01"})
        r503_1 = _FakeResp(503, [b"down"])
        r503_2 = _FakeResp(503, [b"down"])
        r503_3 = _FakeResp(503, [b"down"])
        r_ok = _FakeResp(200, [
            b'data: {"choices":[{"delta":{"content":"\xc2\xabdone\xc2\xbb"},"finish_reason":"stop"}]}\n',
            b"data: [DONE]\n",
        ])
        conns = [_FakeConn([r429]), _FakeConn([r503_1]), _FakeConn([r503_2]), _FakeConn([r503_3]), _FakeConn([r_ok])]
        idx = [0]
        def factory(h, t):
            c = conns[idx[0]]
            idx[0] += 1
            return c
        pol = MistralRealtimePolicy(
            api_key="test-key",
            model="mistral-5-flash",
            fallback_model="mistral-small-latest",
            probe_reasoning=False,
            reasoning_effort="low",
            connection_factory=factory,
        )
        with patch.object(threading.Event, "wait", return_value=False):
            acts = pol.decide(_make_obs(recovery_hint="try shortcut"), threading.Event())
        self.assertEqual(acts[0].op, "done")
        self.assertTrue(pol.last_stats["fallback_used"])
        self.assertEqual(pol.last_stats["model"], "mistral-small-latest")
        # Fallback to non-reasoning model omits reasoning_effort and sets temperature=0.
        self.assertIsNone(pol.last_stats["reasoning_effort"])
        fallback_req = conns[-1].requests[0][2]
        self.assertNotIn("reasoning_effort", fallback_req)
        self.assertEqual(fallback_req["temperature"], 0)
        # Primary request escalated reasoning_effort to "high" on recovery_hint.
        self.assertEqual(conns[0].requests[0][2]["reasoning_effort"], "high")

    def test_realtime_session_auto_prewarm_and_voxtral_async_context(self):
        ev = threading.Event()
        with patch.object(RealtimeSession, "_prewarm_async") as prewarm_mock:
            sess = RealtimeSession("valid-key", auto_prewarm=True)
            prewarm_mock.assert_called_once()
            sess.close()

        # update_context_async returns immediately without blocking caller.
        vv = object.__new__(VoxtralVoice)
        vv.stop = ev
        vv._ctx_lock = threading.Lock()
        vv._pending_ctx = None
        vv._ctx_running = False
        vv.realtime_session = Mock()
        started = threading.Event()
        release = threading.Event()
        def slow_update(terms):
            started.set()
            release.wait(2.0)
        vv.update_context = slow_update
        t0 = time.monotonic()
        vv.update_context_async(["Brave", "Search"])
        self.assertLess(time.monotonic() - t0, 0.1)
        self.assertTrue(started.wait(1.0))
        release.set()


class CuaLoopAndExternalRoutingUpgradesTests(unittest.TestCase):
    def test_done_gate_completes_simple_goal_and_vetoes_unchanged_chain(self):
        static_frame = ScreenFrame("", 320, 180, (0, 0, 1000, 1000), phash="0000000000000000", delta_pct=0.0)
        changed_frame = ScreenFrame("", 320, 180, (0, 0, 1000, 1000), phash="ffffffffffffffff", delta_pct=30.0)

        perc = Mock()
        perc.capture.side_effect = [
            _make_obs(goal="scroll down", phash=static_frame.phash),
            _make_obs(goal="scroll down", phash=changed_frame.phash, step=2),
        ]
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        act = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: changed_frame,
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        backend = Mock()
        backend.decide.return_value = [AgentAction("scroll", x=500, y=500, dy=-3)]
        res = CuaRunner(perc, act, backend, enable_done_gate=True, streaming_dispatch=False).run("scroll down")
        self.assertEqual((res.status, res.steps), ("done", 1))
        self.assertEqual(backend.decide.call_count, 1)

        # Veto chained >done when action produced NO change.
        seen_obs = []
        perc2 = Mock()
        perc2.capture.side_effect = lambda g, **kw: _make_obs(goal=g, phash=static_frame.phash, step=kw["step"])
        act2 = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: static_frame,
            settle_timeout_s=0.03,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        backend2 = Mock()
        def decide2(obs, stop, on_action=None):
            seen_obs.append(obs)
            if obs.step == 1:
                return [AgentAction("click", x=400, y=400), AgentAction("done")]
            return [AgentAction("done")]
        backend2.decide.side_effect = decide2
        res2 = CuaRunner(perc2, act2, backend2, enable_done_gate=True, streaming_dispatch=False, max_steps=3).run("Do task")
        self.assertEqual(res2.steps, 2)
        self.assertIn("NO visual or focus change", seen_obs[1].recovery_hint)

    def test_retry_marker_passed_on_missed_click(self):
        static_frame = ScreenFrame("", 320, 180, (0, 0, 1000, 1000), phash="0000000000000000", delta_pct=0.0)
        cap_calls = []
        class _Perc:
            def capture(self, goal, **kw):
                cap_calls.append(kw.get("retry_marker_norm"))
                return _make_obs(goal=goal, phash=static_frame.phash, step=kw["step"])
            def reset(self):
                pass
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        act = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: static_frame,
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        backend = Mock()
        backend.decide.side_effect = [[AgentAction("click", x=222, y=333)], [AgentAction("done")]]
        CuaRunner(_Perc(), act, backend, streaming_dispatch=False).run("Open the settings panel")
        self.assertEqual(cap_calls, [None, (222, 333)])

    def test_windows_direct_falls_through_instead_of_crashing(self):
        stop = threading.Event()
        # Non-browser target on "go back" returns None instead of raising ValueError.
        with patch.object(wd, "identity", return_value=(999, "Notepad", (0, 0, 800, 600))), \
             patch.object(wd, "executable", return_value="notepad.exe"), \
             patch.object(wd, "capture_target", return_value=(10, (999, "Notepad"))):
            self.assertIsNone(wd.run_window_command("go back", (10, (999, "Notepad")), stop))

        # Focus drift in _browser_command returns None instead of crashing.
        with patch.object(wd, "_browser_command", side_effect=RuntimeError("Browser focus changed.")):
            self.assertIsNone(wd.run_window_command("search youtube for lo-fi", None, stop))

        # New Tier-0 shortcuts resolve cleanly and win+left/right map to valid chords.
        self.assertEqual(quick_command("copy"), ("press", "ctrl+c"))
        self.assertEqual(quick_command("paste that"), ("press", "ctrl+v"))
        self.assertEqual(quick_command("save file"), ("press", "ctrl+s"))
        self.assertEqual(quick_command("snap left"), ("press", "win+left"))
        self.assertEqual(quick_command("tile right"), ("press", "win+right"))
        self.assertEqual(wd.chord("win+left"), (91, 37))
        self.assertEqual(wd.chord("win+right"), (91, 39))

    def test_done_gate_rejects_compound_search_and_type_goals(self):
        from app.cua_loop import _is_done_gate_simple_goal
        from cua_protocol import StepReceipt
        type_r = StepReceipt(AgentAction("type", text="jazz"), "changed")
        enter_r = StepReceipt(AgentAction("key", keys="return"), "changed")
        self.assertIsNone(
            _is_done_gate_simple_goal("search YouTube for jazz and play the first video", (type_r, enter_r), enter_r, None)
        )
        self.assertIsNone(
            _is_done_gate_simple_goal("type hello and click Save", (type_r,), type_r, None)
        )
        # Simple non-compound goals still pass.
        self.assertIsNotNone(
            _is_done_gate_simple_goal("search YouTube for jazz", (type_r, enter_r), enter_r, None)
        )
        self.assertIsNotNone(
            _is_done_gate_simple_goal("type hello world", (type_r,), type_r, None)
        )

    def test_quick_probe_rgb_fallback_and_cache_settled_isolation(self):
        import base64
        img_a = Image.new("RGB", (320, 180), "black")
        img_b = Image.new("RGB", (320, 180), "white")
        buf = io.BytesIO()
        img_a.save(buf, format="JPEG", quality=80)
        b64_a = base64.b64encode(buf.getvalue()).decode("ascii")
        frame_a = ScreenFrame(b64_a, 320, 180, (0, 0, 320, 180), dpi_scale=1.0, phash="0000000000000000", delta_pct=0.0)
        obs = AgentObservation("t1", 1, 1, 6, "Test", "brave.exe", "Brave", (500, 500), frame=frame_a, hwnd=101)
        probe_b = QuickProbe(
            thumb_gray=np.asarray(img_b.convert("L").resize((128, 72)), dtype=np.int16),
            phash="ffffffffffffffff",
            monitor_rect=(0, 0, 320, 180),
            ts=time.monotonic(),
        )
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        act = DesktopActuator(driver=driver, quick_probe_fn=lambda **kw: probe_b, settle_timeout_s=0.05, settle_poll_s=0.01)
        # _last_probe_thumb intentionally None -> must resize obs.frame JPEG to (72, 128) gray instead of (180, 320, 3)!
        delta = act.verify_settle_delta(obs, 101, threading.Event())
        self.assertTrue(delta.changed)
        self.assertGreater(delta.global_delta_pct, 50.0)

        # Pre-action capture_raw_thumb(clear_settled=True) must NOT poison _last_settled_pil.
        cap = ScreenCapturer(profile=MISTRAL_VISION_PROFILE, grab_fn=lambda r: img_a)
        cap.capture_raw_thumb(rect=(0, 0, 320, 180), cache_settled=True)
        self.assertIsNotNone(cap._last_settled_pil)
        cap.capture_raw_thumb(rect=(0, 0, 320, 180), cache_settled=False, clear_settled=True)
        self.assertIsNone(cap._last_settled_pil)


if __name__ == "__main__":
    unittest.main()
