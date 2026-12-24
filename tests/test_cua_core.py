"""Unit tests for core real-time CUA infrastructure (OS-free, zero host input).

Covers:
  - cua_protocol.py (RIL v1 parsing, streaming, GBNF, coords, observation format, risk gate)
  - desktop_perception.py (16px snapping, JPEG/phash/delta, SoM, bounded UIA on 2000+ nodes)
  - desktop_actuator.py (DPI grounding, risk gate, stop inhibition, settle verification, VK chords)
  - cua_loop.py (closed loop, O(1) history, streaming dispatch, loop breaker, barge-in cancel, tracing)
  - windows_mouse.py (cursor_tolerance_px backward compat + batched type_text)
"""
from __future__ import annotations

import base64
import io
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

import cua_protocol as P
from app.cua_loop import CuaRunner
from app.desktop_actuator import DesktopActuator, resolve_vk_chord
from app.desktop_perception import (
    API_TARGET_SIZE,
    BoundedUiaScanner,
    DesktopPerception,
    LOCAL_TARGET_SIZE,
    ScreenCapturer,
    annotate_som,
    fit_snapped_size,
)
from app.turn_trace import Trace
from app import windows_mouse as wm


def _solid_image(width: int, height: int, color=(240, 240, 240)) -> Image.Image:
    return Image.new("RGB", (width, height), color)


def _sample_frame(rect=(0, 0, 1920, 1080), phash="0000000000000000", delta_pct=100.0) -> P.ScreenFrame:
    return P.ScreenFrame(
        jpeg_b64="AA==",
        width=960,
        height=544,
        monitor_rect=rect,
        dpi_scale=1.25,
        ts=1.0,
        phash=phash,
        delta_pct=delta_pct,
    )


def _sample_obs(nodes=(), frame=None, hwnd=101, step=1) -> P.AgentObservation:
    return P.AgentObservation(
        turn_id="turn-1",
        epoch=1,
        step=step,
        max_steps=15,
        goal="Search YouTube for jazz",
        app_exe="brave.exe",
        window_title="YouTube - Brave",
        cursor_norm=(500, 500),
        frame=frame or _sample_frame(),
        nodes=tuple(nodes),
        history=(P.StepSummary(1, "«click!@1»", "changed"),),
        delta_pct=12.4,
        hwnd=hwnd,
    )


class FakeDriver:
    """In-memory InputDriver recording every action without touching Windows."""

    def __init__(self, hwnd: int = 101) -> None:
        self.hwnd = hwnd
        self.calls = []
        self.fail_on = None

    def foreground_hwnd(self) -> int:
        return self.hwnd

    def _record(self, name: str, *args, **kwargs):
        if self.fail_on == name:
            raise RuntimeError(f"Injected failure on {name}")
        self.calls.append((name, args, kwargs))

    def click(self, px, py, *, button, clicks, hwnd, stop, tolerance):
        self._record("click", px, py, button=button, clicks=clicks, hwnd=hwnd, tolerance=tolerance)

    def move(self, px, py, *, hwnd, stop, tolerance):
        self._record("move", px, py, hwnd=hwnd, tolerance=tolerance)

    def drag(self, x1, y1, x2, y2, *, hwnd, stop, tolerance):
        self._record("drag", x1, y1, x2, y2, hwnd=hwnd, tolerance=tolerance)

    def scroll(self, px, py, wheel_delta, *, hwnd, stop, tolerance):
        self._record("scroll", px, py, wheel_delta, hwnd=hwnd, tolerance=tolerance)

    def type_text(self, text, *, hwnd, stop, tolerance):
        self._record("type_text", text, hwnd=hwnd, tolerance=tolerance)

    def press_keys(self, vks, *, hwnd, stop, tolerance):
        self._record("press_keys", vks, hwnd=hwnd, tolerance=tolerance)

    def open_app(self, app_name, *, stop):
        self._record("open_app", app_name)
        return app_name

    def open_url(self, url, *, stop):
        self._record("open_url", url)


class CuaProtocolTests(unittest.TestCase):
    def test_parse_all_ops_and_roundtrip(self):
        samples = [
            '«click!511,413»',
            '«click!@4»',
            '«double!100,200»',
            '«double!@2»',
            '«right!999,1000»',
            '«right!@1»',
            '«move!0,0»',
            '«drag!10,20,300,400»',
            '«scroll!500,500,-3»',
            '«type!"Hello \\"world\\" > ok\\nLine 2"»',
            '«key!ctrl+shift+t»',
            '«open!"Notepad"»',
            '«url!"https://youtube.com/results?search_query=jazz"»',
            '«wait!500»',
            '«ask!"Which profile should I open?"»',
            '«done»',
        ]
        for s in samples:
            with self.subTest(sample=s):
                actions = P.parse_ril(s)
                self.assertEqual(len(actions), 1)
                reformatted = P.format_ril(actions)
                self.assertEqual(P.parse_ril(reformatted), actions)

    def test_chaining_and_ascii_delimiters(self):
        actions = P.parse_ril('«click!@2>type!"cats > dogs">key!return»')
        self.assertEqual([a.op for a in actions], ["click", "type", "key"])
        self.assertEqual(actions[0].target_id, 2)
        self.assertEqual(actions[1].text, "cats > dogs")
        self.assertEqual(actions[2].keys, "return")

        ascii_actions = P.parse_ril('<<click!500,80>type!"hi">> trailing ignored')
        self.assertEqual([a.op for a in ascii_actions], ["click", "type"])
        self.assertEqual((ascii_actions[0].x, ascii_actions[0].y), (500, 80))

        # More than 3 chained actions must be rejected.
        with self.assertRaises(ValueError):
            P.parse_ril('«click!1,1>click!2,2>click!3,3>click!4,4»')

    def test_streaming_ril_parser_emits_immediately(self):
        parser = P.StreamingRilParser()
        self.assertEqual(parser.feed("prefix «cli"), [])
        self.assertEqual(parser.feed("ck!@3"), [])
        first = parser.feed(">type!\"he")
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].op, "click")
        self.assertEqual(first[0].target_id, 3)

        # `>` and `»` inside quotes must not split or terminate.
        self.assertEqual(parser.feed('llo > » \\"ok\\"'), [])
        second = parser.feed('">key!')
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].op, "type")
        self.assertEqual(second[0].text, 'hello > » "ok"')

        third = parser.feed("return»")
        self.assertEqual(len(third), 1)
        self.assertEqual(third[0].op, "key")
        self.assertTrue(parser.done)
        self.assertEqual(len(parser.finish()), 3)

        # ASCII delimiter split across single-character chunks.
        p2 = P.StreamingRilParser()
        emitted = []
        for ch in '<<click!10,20>wait!250>>':
            emitted.extend(p2.feed(ch))
        self.assertTrue(p2.done)
        self.assertEqual([a.op for a in emitted], ["click", "wait"])

    def test_validation_rejects_malformed(self):
        bad = [
            "",
            "click!10,20",
            "«»",
            "«click!1001,10»",
            "«click!-1,10»",
            "«click!@0»",
            "«wait!10»",
            "«wait!5000»",
            "«scroll!500,500,0»",
            '«type!""»',
            '«url!"javascript:alert(1)"»',
            "«explode!1,2»",
            "«key!ctrl+ctrl+a»",
            "«click!10,20",  # missing closing delimiter
        ]
        for item in bad:
            with self.subTest(bad=item):
                with self.assertRaises(ValueError):
                    P.parse_ril(item)

    def test_coords_and_multimonitor_roundtrip(self):
        # Secondary monitor to the left of primary at 150% DPI.
        frame = _sample_frame(rect=(-1920, 100, 0, 1180))
        px, py = P.norm_to_screen(500, 500, frame)
        self.assertEqual((px, py), (-960, 640))
        nx, ny = P.screen_to_norm(px, py, frame.monitor_rect)
        self.assertEqual((nx, ny), (500, 500))
        self.assertEqual(P.norm_to_screen(0, 0, frame), (-1920, 100))
        self.assertEqual(P.norm_to_screen(1000, 1000, frame), (-1, 1179))

    def test_observation_text_format_matches_contract(self):
        nodes = (
            P.UiNode(1, "field", "Search", (200, 40, 600, 80), ("editable",)),
            P.UiNode(2, "button", "Play", (700, 40, 780, 80)),
        )
        obs = _sample_obs(nodes=nodes)
        text = P.format_observation_text(obs, include_ui=True)
        expected = (
            "Goal: Search YouTube for jazz\n"
            "App: brave.exe | YouTube - Brave | Cursor: 500,500 | Delta: 12% | Step: 1/15\n"
            "UI:\n"
            '@1 field "Search" [400,60]\n'
            '@2 button "Play" [740,60]\n'
            "Hist:\n"
            "1: «click!@1» -> changed"
        )
        self.assertEqual(text, expected)
        no_ui = P.format_observation_text(obs, include_ui=False)
        self.assertNotIn("UI:", no_ui)

    def test_risk_gate_and_gbnf_contract(self):
        self.assertIn("root ::=", P.RIL_GBNF)
        self.assertIn("norm-int ::=", P.RIL_GBNF)
        self.assertIn("wait-ms ::=", P.RIL_GBNF)
        # GBNF parity with parse_ril_subaction: non-zero scroll dy, non-empty qstr, >=3-char URL without `'`.
        self.assertIn('signed-int ::= "-1000" | "1000" | "-"? [1-9] [0-9]? [0-9]?', P.RIL_GBNF)
        self.assertNotIn('| "0"', P.RIL_GBNF)
        self.assertIn('qstr ::= "\\"" qchar+ "\\""', P.RIL_GBNF)
        self.assertIn('url-str ::= "\\"https://" url-char url-char url-char+ "\\""', P.RIL_GBNF)
        url_char_line = next(line for line in P.RIL_GBNF.splitlines() if line.startswith("url-char ::="))
        self.assertNotIn("'", url_char_line)

        nodes = (
            P.UiNode(1, "button", "Search", (100, 100, 200, 140)),
            P.UiNode(2, "button", "Send email", (300, 300, 400, 340)),
            P.UiNode(3, "field", "", (500, 500, 700, 540), ("focused", "password")),
        )
        obs = _sample_obs(nodes=nodes)

        self.assertIsNone(P.is_risky_action(P.AgentAction("click", target_id=1), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("click", target_id=2), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("click", x=350, y=320), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("click", target_id=3), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("type", text="secret"), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("key", keys="return"), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("key", keys="ctrl+e"), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("key", keys="alt+f4"), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("open", text="Windows PowerShell"), obs))
        self.assertIsNotNone(P.is_risky_action(P.AgentAction("url", text="http://example.com"), obs))
        self.assertIsNone(P.is_risky_action(P.AgentAction("url", text="https://example.com"), obs))


class DesktopPerceptionTests(unittest.TestCase):
    def test_snapping_and_capturer_delta(self):
        w_api, h_api = fit_snapped_size(1920, 1080, *API_TARGET_SIZE)
        self.assertEqual((w_api % 16, h_api % 16), (0, 0))
        self.assertLessEqual(w_api, API_TARGET_SIZE[0])
        self.assertLessEqual(h_api, API_TARGET_SIZE[1])

        w_loc, h_loc = fit_snapped_size(1920, 1080, *LOCAL_TARGET_SIZE)
        self.assertEqual((w_loc % 16, h_loc % 16), (0, 0))

        frames = [
            _solid_image(1280, 720, (250, 250, 250)),
            _solid_image(1280, 720, (250, 250, 250)),
            _solid_image(1280, 720, (20, 20, 20)),
        ]
        idx = [0]

        def fake_grab(rect):
            img = frames[idx[0]]
            idx[0] += 1
            return img

        cap = ScreenCapturer(target_size=LOCAL_TARGET_SIZE, grab_fn=fake_grab)
        f1 = cap.capture(rect=(0, 0, 1280, 720), dpi_scale=1.0)
        f2 = cap.capture(rect=(0, 0, 1280, 720), dpi_scale=1.0)
        f3 = cap.capture(rect=(0, 0, 1280, 720), dpi_scale=1.0)
        cap.close()

        self.assertEqual(f1.delta_pct, 100.0)
        self.assertEqual(f2.delta_pct, 0.0)
        self.assertGreater(f3.delta_pct, 90.0)
        self.assertEqual(len(f1.phash), 16)
        decoded = Image.open(io.BytesIO(base64.b64decode(f1.jpeg_b64)))
        self.assertEqual(decoded.format, "JPEG")
        self.assertEqual((decoded.width % 16, decoded.height % 16), (0, 0))

    def test_som_annotation_does_not_mutate_source(self):
        img = _solid_image(320, 192, (255, 255, 255))
        nodes = (P.UiNode(1, "button", "OK", (100, 100, 300, 250)),)
        out = annotate_som(img, nodes)
        self.assertEqual(img.getpixel((50, 30)), (255, 255, 255))
        self.assertNotEqual(out.tobytes(), img.tobytes())

    def test_bounded_uia_never_crashes_on_2000_controls_and_redacts_passwords(self):
        def make_ctrl(i, role, name, left, top, pwd=False, focused=False, children=()):
            br = SimpleNamespace(left=left, top=top, right=left + 80, bottom=top + 28)
            return SimpleNamespace(
                ControlTypeName=role + "Control",
                Name=name,
                IsOffscreen=False,
                IsPassword=pwd,
                IsEnabled=True,
                HasKeyboardFocus=focused,
                BoundingRectangle=br,
                GetChildren=lambda: children,
            )

        # Build a dense 2,000-node tree including a password field.
        kids = [make_ctrl(0, "Edit", "SuperSecret123", 50, 50, pwd=True, focused=True)]
        kids.extend(
            make_ctrl(i, "Button", f"Item {i}", (i % 10) * 100, (i // 10) * 32)
            for i in range(1, 2000)
        )
        root = make_ctrl(-1, "Window", "Dense App", 0, 0, children=kids)
        fake_u = SimpleNamespace(ControlFromHandle=lambda hwnd: root)

        scanner = BoundedUiaScanner(max_nodes=24, budget_s=0.25, max_visited=450, scan_fn=lambda *a: ())
        nodes = scanner._scan_uia(fake_u, 101, (0, 0, 1920, 1080), 24, 0.25)
        self.assertLessEqual(len(nodes), 24)
        self.assertGreater(len(nodes), 0)
        pwd_nodes = [n for n in nodes if "password" in n.states]
        self.assertEqual(len(pwd_nodes), 1)
        self.assertEqual(pwd_nodes[0].name, "")
        self.assertEqual(pwd_nodes[0].value, "")
        self.assertNotIn("SuperSecret123", repr(nodes))

    def test_desktop_perception_capture_combines_frame_and_uia(self):
        cap = ScreenCapturer(target_size=LOCAL_TARGET_SIZE, grab_fn=lambda rect: _solid_image(640, 384))
        scanner = BoundedUiaScanner(
            scan_fn=lambda hwnd, rect, limit, budget: (P.UiNode(1, "button", "Go", (100, 100, 200, 150)),)
        )
        perc = DesktopPerception(
            capturer=cap,
            scanner=scanner,
            window_info_fn=lambda: (42, "brave.exe", "Home", (0, 0, 1920, 1080), (960, 540), "tag-1"),
        )
        obs = perc.capture("Click Go", turn_id="t-1", epoch=2, step=1, max_steps=10)
        perc.close()
        self.assertEqual(obs.hwnd, 42)
        self.assertEqual(obs.cursor_norm, (500, 500))
        self.assertEqual(len(obs.nodes), 1)
        self.assertEqual(obs.nodes[0].name, "Go")
        self.assertIsNotNone(obs.frame)


class DesktopActuatorTests(unittest.TestCase):
    def test_vk_chord_resolution_and_reserved_blocks(self):
        self.assertEqual(resolve_vk_chord("ctrl+l"), (0x11, ord("L")))
        self.assertEqual(resolve_vk_chord("return"), (0x0D,))
        self.assertEqual(resolve_vk_chord("ctrl+shift+t"), (0x11, 0x10, ord("T")))
        for bad in ("ctrl+e", "f8", "ctrl+alt+f10", "ctrl+ctrl+a", "unknown_key"):
            with self.assertRaises(ValueError):
                resolve_vk_chord(bad)

    def test_grounding_risk_gate_scroll_and_settle(self):
        driver = FakeDriver(hwnd=101)
        cursor_events = []
        probe_frames = iter([_sample_frame(phash="1111111111111111", delta_pct=8.5)])
        actuator = DesktopActuator(
            driver=driver,
            pointer_callback=lambda k, d: cursor_events.append((k, d)),
            quick_frame_fn=lambda **kw: next(probe_frames),
            settle_timeout_s=0.15,
            settle_poll_s=0.01,
        )
        nodes = (
            P.UiNode(1, "button", "Search", (200, 100, 400, 200)),  # center (300, 150)
            P.UiNode(2, "button", "Delete forever", (500, 500, 600, 600)),
        )
        obs = _sample_obs(nodes=nodes, frame=_sample_frame(rect=(0, 0, 1001, 1001)))
        stop = threading.Event()

        # @id click grounds to center (300, 150) and verifies settle -> "changed".
        r1 = actuator.execute(P.AgentAction("click", target_id=1), obs, stop)
        self.assertEqual(r1.status, "changed")
        self.assertEqual(driver.calls[0][0], "click")
        self.assertEqual(driver.calls[0][1], (300, 150))
        self.assertEqual(cursor_events[0], ("aim", (300, 150)))

        # Risky click blocked with zero driver calls.
        count_before = len(driver.calls)
        r_block = actuator.execute(P.AgentAction("click", target_id=2), obs, stop)
        self.assertEqual(r_block.status, "blocked")
        self.assertEqual(len(driver.calls), count_before)

        # Scroll notch scaling: -3 -> -360.
        r_scroll = actuator.execute(P.AgentAction("scroll", x=500, y=500, dy=-3), obs, stop, verify_settle=False)
        self.assertEqual(r_scroll.status, "ok")
        self.assertEqual(driver.calls[-1][0], "scroll")
        self.assertEqual(driver.calls[-1][1], (500, 500, -360))

        # Unknown anchor fails cleanly.
        r_missing = actuator.execute(P.AgentAction("click", target_id=99), obs, stop, verify_settle=False)
        self.assertEqual(r_missing.status, "failed")

        # Stop event prevents dispatch immediately.
        stop.set()
        count_before = len(driver.calls)
        r_stop = actuator.execute(P.AgentAction("type", text="hello"), obs, stop)
        self.assertEqual(r_stop.status, "stopped")
        self.assertEqual(len(driver.calls), count_before)


class CuaLoopTests(unittest.TestCase):
    def _make_perception(self, frames_cycle=None):
        frames = list(frames_cycle or [_sample_frame(phash=f"{i:016x}", delta_pct=15.0) for i in range(1, 20)])
        idx = [0]

        class FakePerception:
            def __init__(self):
                self.seen_histories = []

            def reset(self):
                pass

            def capture(self, goal, *, turn_id, epoch, step, max_steps, history=(), include_ui=True, som=False):
                self.seen_histories.append(history)
                frame = frames[min(idx[0], len(frames) - 1)]
                idx[0] += 1
                return P.AgentObservation(
                    turn_id=turn_id,
                    epoch=epoch,
                    step=step,
                    max_steps=max_steps,
                    goal=goal,
                    app_exe="brave.exe",
                    window_title="Browser",
                    cursor_norm=(500, 500),
                    frame=frame,
                    nodes=(P.UiNode(1, "field", "Search", (200, 100, 600, 140)),),
                    history=tuple(history),
                    delta_pct=frame.delta_pct,
                    hwnd=101,
                )

        return FakePerception()

    def test_streaming_chain_and_closed_loop_completion_with_trace(self):
        driver = FakeDriver()
        perception = self._make_perception()
        probe_idx = [0]
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: _sample_frame(phash=f"ff{probe_idx[0]:014x}", delta_pct=20.0),
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
        )

        # Step 1 streams a 3-action chain; Step 2 returns «done».
        class StreamingBackend:
            def __init__(self):
                self.calls = 0
                self.cancelled = False

            def warm(self, stop):
                pass

            def decide(self, obs, stop, on_action=None):
                self.calls += 1
                if self.calls == 1:
                    acts = P.parse_ril('«click!@1>type!"lofi">key!return»')
                    if on_action:
                        for a in acts:
                            on_action(a)
                    return acts
                acts = P.parse_ril("«done»")
                if on_action:
                    on_action(acts[0])
                return acts

            def cancel_inflight(self):
                self.cancelled = True

            def close(self):
                pass

        events = []
        trace = Trace(sink=events.append)
        runner = CuaRunner(perception, actuator, StreamingBackend(), max_steps=6, max_history=2)
        res = runner.run("Play lofi", trace=trace)

        self.assertEqual(res.status, "done")
        self.assertEqual(res.steps, 2)
        # Exactly 3 driver calls (zero double-execution from streaming + return value).
        self.assertEqual([c[0] for c in driver.calls], ["click", "type_text", "press_keys"])
        spans = {e["span"] for e in events}
        self.assertTrue({"perception", "selection", "actuation"}.issubset(spans))

    def test_unchanged_loop_breaker_and_o1_history(self):
        driver = FakeDriver()
        static_frame = _sample_frame(phash="aaaaaaaaaaaaaaaa", delta_pct=0.0)
        perception = self._make_perception(frames_cycle=[static_frame])
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: static_frame,
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
        )

        class StuckBackend:
            def warm(self, stop): pass
            def decide(self, obs, stop, on_action=None):
                return P.parse_ril("«click!500,500»")
            def cancel_inflight(self): pass
            def close(self): pass

        runner = CuaRunner(perception, actuator, StuckBackend(), max_steps=10, max_unchanged_repeats=2)
        res = runner.run("Click frozen button")
        self.assertEqual(res.status, "stuck")
        self.assertEqual(res.steps, 2)

    def test_refresh_cannot_replay_in_chain_or_across_frames(self):
        for stream in (True, False):
            for chain in (True, False):
                driver = FakeDriver()
                backend = Mock()
                def decide(obs, stop, on_action=None):
                    if obs.step > 1:
                        self.assertIn("Since last input:", P.format_observation_text(obs))
                    actions = P.parse_ril("«key!ctrl+r>key!f5»" if chain else "«key!ctrl+r»")
                    if on_action:
                        for action in actions:
                            on_action(action)
                    return actions
                backend.decide.side_effect = decide
                runner = CuaRunner(self._make_perception(), DesktopActuator(driver=driver),
                                   backend, streaming_dispatch=stream)
                result = runner.run("Check a page")
                self.assertEqual(result.status, "blocked", result.message)
                self.assertEqual(len(driver.calls), 1)
                self.assertEqual(result.steps, 1 if chain else 2)

    def test_minimize_cannot_follow_focus_to_another_window(self):
        from dataclasses import replace
        driver = FakeDriver()
        perception = self._make_perception()
        capture = perception.capture
        def window(*args, **kwargs):
            driver.hwnd = 100 + kwargs["step"]
            return replace(capture(*args, **kwargs), hwnd=driver.hwnd, nodes=(
                P.UiNode(1, "button", "Minimize", (850, 0, 900, 40)),))
        perception.capture = window
        backend = Mock()
        backend.decide.side_effect = [P.parse_ril("«click!@1»"), P.parse_ril("«click!875,20»")]
        runner = CuaRunner(perception, DesktopActuator(driver=driver), backend)
        result = runner.run("Put the current window away")
        self.assertEqual(result.status, "blocked", result.message)
        self.assertEqual(len(driver.calls), 1)

    def test_barge_in_cancel_aborts_inflight_backend(self):
        driver = FakeDriver()
        perception = self._make_perception()
        actuator = DesktopActuator(driver=driver, settle_timeout_s=0.0)
        entered = threading.Event()
        aborted = threading.Event()

        class HangingBackend:
            def warm(self, stop): pass
            def decide(self, obs, stop, on_action=None):
                entered.set()
                aborted.wait(timeout=3.0)
                raise RuntimeError("socket closed")
            def cancel_inflight(self):
                aborted.set()
            def close(self): pass

        runner = CuaRunner(perception, actuator, HangingBackend(), max_steps=5)
        result_box = []
        t = threading.Thread(target=lambda: result_box.append(runner.run("Do something")), daemon=True)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        runner.cancel()
        t.join(timeout=2.0)
        self.assertTrue(aborted.is_set())
        self.assertEqual(len(result_box), 1)
        self.assertEqual(result_box[0].status, "stopped")
        self.assertEqual(driver.calls, [])


class WindowsMouseUpgradeTests(unittest.TestCase):
    def test_cursor_tolerance_preserves_default_and_allows_jitter(self):
        stop = threading.Event()
        with patch.object(wm, "identity", return_value=(123, "App", (0, 0, 800, 600))), \
             patch.object(wm, "foreground", return_value=7), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", side_effect=[(100, 100), (100, 100), (101, 100)]):
            m_strict = wm.Mouse(7, stop, time.monotonic() + 5)  # default tol=0
            with self.assertRaisesRegex(RuntimeError, "You have control"):
                m_strict.check()

        with patch.object(wm, "identity", return_value=(123, "App", (0, 0, 800, 600))), \
             patch.object(wm, "foreground", return_value=7), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", side_effect=[(100, 100), (100, 100), (104, 103), (107, 100)]):
            m_tol = wm.Mouse(7, stop, time.monotonic() + 5, cursor_tolerance_px=5)
            m_tol.check()  # +4,+3 within tolerance
            with self.assertRaisesRegex(RuntimeError, "You have control"):
                m_tol.check()  # +7 exceeds tolerance

    def test_fast_type_text_batches_unicode_events(self):
        stop = threading.Event()
        with patch.object(wm, "identity", return_value=(123, "App", (0, 0, 800, 600))), \
             patch.object(wm, "foreground", return_value=7), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", return_value=(100, 100)), \
             patch.object(wm, "emit") as emit:
            m = wm.Mouse(7, stop, time.monotonic() + 5, cursor_tolerance_px=5)
            m.type_text("Hi\n\t!", chunk_size=16, delay=0)
            emit.assert_called_once()
            # 5 chars * 2 events (down+up) = 10 Input structs in a single SendInput batch.
            self.assertEqual(len(emit.call_args.args), 10)


if __name__ == "__main__":
    unittest.main()
