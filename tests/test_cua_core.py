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
    def test_single_click_goal_ends_after_one_dispatch_even_in_a_chain(self):
        for stream in (True, False):
            for goal, count in [("Click on Bluetooth and devices", 1),
                                ("Click on Search and then click Videos", 2)]:
                driver = FakeDriver()
                backend = Mock()
                def decide(obs, stop, on_action=None):
                    actions = P.parse_ril("«click!150,200>click!850,600»" if obs.step == 1 else "«done»")
                    if on_action:
                        for action in actions:
                            on_action(action)
                    return actions
                backend.decide.side_effect = decide
                runner = CuaRunner(self._make_perception(), DesktopActuator(
                    driver=driver, quick_frame_fn=lambda **kw: _sample_frame(phash="ffffffffffffffff"),
                    cursor_hide_settle_s=0), backend, streaming_dispatch=stream)
                result = runner.run(goal)
                self.assertEqual(len(driver.calls), count)
                self.assertEqual(backend.decide.call_count, count)
                self.assertEqual(result.status, "done")

    def test_moving_screen_does_not_authorize_a_second_click(self):
        frames = [_sample_frame(phash=f"{i*0x1111:016x}", delta_pct=18) for i in range(1, 10)]
        for stream in (True, False):
            for chain in (True, False):
                driver = FakeDriver()
                backend = Mock()
                def decide(obs, stop, on_action=None):
                    ril = "«click!500,500>click!505,503»" if chain else (
                        "«click!500,500»" if obs.step == 1 else "«click!505,503»")
                    actions = P.parse_ril(ril)
                    if on_action:
                        for action in actions:
                            on_action(action)
                    return actions
                backend.decide.side_effect = decide
                runner = CuaRunner(self._make_perception(frames), DesktopActuator(
                    driver=driver, quick_frame_fn=lambda **kw: frames[-1], cursor_hide_settle_s=0),
                    backend, max_steps=6, streaming_dispatch=stream)
                result = runner.run("go to home")
                self.assertEqual(len(driver.calls), 1)
                self.assertEqual((result.status, result.steps), ("stuck", 1 if chain else 2))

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

    def test_legitimate_multi_step_chat_flow_not_blocked_by_goal_regex(self):
        # Replaces old brittle profile_goal/message_goal regex tests:
        # selecting a chat -> scrolling/clicking -> typing -> pressing enter must succeed.
        driver = FakeDriver()
        backend = Mock()
        backend.decide.side_effect = [
            P.parse_ril("«click!500,500»"),
            P.parse_ril('«click!500,850>type!"send help">key!return»'),
            P.parse_ril("«done»"),
        ]
        runner = CuaRunner(self._make_perception(), DesktopActuator(driver=driver), backend, max_steps=5)
        result = runner.run("Send a message saying send help")
        self.assertEqual(result.status, "done")
        self.assertEqual([c[0] for c in driver.calls], ["click", "click", "type_text", "press_keys"])

    def test_loop_detector_jitter_non_button_cycle_and_two_stage_recovery(self):
        static_frame = _sample_frame(phash="aaaaaaaaaaaaaaaa", delta_pct=0.0)

        # 1. Coordinate-jitter unchanged clicks: Strike 1 nudges, Strike 2 stops stuck.
        seen_obs = []
        driver = FakeDriver()
        perception = self._make_perception(frames_cycle=[static_frame])
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: static_frame,
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )

        class JitterBackend:
            def warm(self, stop): pass
            def decide(self, obs, stop, on_action=None):
                seen_obs.append(obs)
                return P.parse_ril("«click!501,980»" if obs.step == 1 else "«click!508,975»")
            def cancel_inflight(self): pass
            def close(self): pass

        res = CuaRunner(perception, actuator, JitterBackend(), max_steps=6).run("Activate stuck button")
        self.assertEqual((res.status, res.steps), ("stuck", 2))
        self.assertIn("Do NOT repeat", seen_obs[1].recovery_hint)

        # 2. Recovery after Stage 1 nudge completes done.
        seen_rec = []
        changed_frame = _sample_frame(phash="ffffffffffffffff", delta_pct=25.0)
        actuator_rec = DesktopActuator(
            driver=FakeDriver(),
            quick_frame_fn=lambda **kw: static_frame if len(seen_rec) <= 1 else changed_frame,
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )

        class RecoverBackend:
            def warm(self, stop): pass
            def decide(self, obs, stop, on_action=None):
                seen_rec.append(obs)
                if obs.step == 1:
                    return P.parse_ril("«click!500,500»")
                if obs.step == 2:
                    return P.parse_ril("«key!return»")
                return P.parse_ril("«done»")
            def cancel_inflight(self): pass
            def close(self): pass

        res_rec = CuaRunner(self._make_perception(frames_cycle=[static_frame]), actuator_rec, RecoverBackend(), max_steps=6).run("Open item")
        self.assertEqual((res_rec.status, res_rec.steps), ("done", 3))
        self.assertTrue(seen_rec[1].recovery_hint)
        self.assertEqual(seen_rec[2].recovery_hint, "")

        # 3. Non-button UIA node ("tab") renumbered @id -> caught as same semantic target.
        from dataclasses import replace
        tab_obs_seq = [
            P.UiNode(1, "tab", "Bluetooth", (100, 200, 300, 250), ("selected",)),
            P.UiNode(7, "tab", "Bluetooth", (105, 205, 305, 255), ("selected",)),
        ]
        tab_perc = self._make_perception(frames_cycle=[static_frame])
        orig_cap = tab_perc.capture
        tab_perc.capture = lambda *a, **kw: replace(
            orig_cap(*a, **kw),
            nodes=(tab_obs_seq[min(kw["step"] - 1, 1)],),
        )
        seen_tab = []
        tab_backend = Mock()
        def tab_decide(obs, stop, on_action=None):
            seen_tab.append(obs)
            return P.parse_ril("«click!@1»" if obs.step == 1 else "«click!@7»")
        tab_backend.decide.side_effect = tab_decide
        res_tab = CuaRunner(tab_perc, actuator, tab_backend, max_steps=5).run("Open Bluetooth")
        self.assertEqual((res_tab.status, res_tab.steps), ("stuck", 2))
        self.assertIn("already selected", seen_tab[1].recovery_hint)

        # 4. A-B-A-B alternating click/key cycle: nudge on step 4, stuck on step 5.
        cycle_seen = []
        cycle_backend = Mock()
        def cycle_decide(obs, stop, on_action=None):
            cycle_seen.append(obs)
            return P.parse_ril("«click!200,200»" if obs.step % 2 == 1 else "«key!tab»")
        cycle_backend.decide.side_effect = cycle_decide
        res_cycle = CuaRunner(
            self._make_perception(),
            DesktopActuator(driver=FakeDriver(), settle_timeout_s=0.0),
            cycle_backend,
            max_steps=8,
        ).run("Refresh loop")
        self.assertEqual((res_cycle.status, res_cycle.steps), ("stuck", 5))
        self.assertIn("A-B-A-B", cycle_seen[4].recovery_hint)

        # 5. Idempotent open!"Brave" when Brave is already focused short-circuits without launching.
        idemp_driver = FakeDriver()
        idemp_seen = []
        idemp_backend = Mock()
        def idemp_decide(obs, stop, on_action=None):
            idemp_seen.append(obs)
            return P.parse_ril('«open!"Brave"»' if obs.step == 1 else "«done»")
        idemp_backend.decide.side_effect = idemp_decide
        res_idemp = CuaRunner(
            self._make_perception(),
            DesktopActuator(driver=idemp_driver, settle_timeout_s=0.0),
            idemp_backend,
            max_steps=4,
        ).run("Open Brave")
        self.assertEqual(res_idemp.status, "done")
        self.assertEqual(idemp_driver.calls, [])
        self.assertIn("already open and focused", idemp_seen[1].recovery_hint)

    def test_chain_refreshes_hwnd_and_emits_on_step_post_settle(self):
        # click changes foreground hwnd 101 -> 202; type & key must receive hwnd=202!
        class FocusChangingDriver(FakeDriver):
            def click(self, px, py, *, button, clicks, hwnd, stop, tolerance):
                super().click(px, py, button=button, clicks=clicks, hwnd=hwnd, stop=stop, tolerance=tolerance)
                self.hwnd = 202

        driver = FocusChangingDriver(hwnd=101)
        changed_frame = _sample_frame(phash="1111111111111111", delta_pct=15.0)
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: changed_frame,
            settle_timeout_s=0.04,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        logged = []
        backend = Mock()
        def decide(obs, stop, on_action=None):
            if obs.step == 1:
                acts = P.parse_ril('«click!@1>type!"hi">key!return»')
                for a in acts:
                    on_action(a)
                return acts
            acts = P.parse_ril("«done»")
            on_action(acts[0])
            return acts
        backend.decide.side_effect = decide
        runner = CuaRunner(
            self._make_perception(),
            actuator,
            backend,
            max_steps=4,
            streaming_dispatch=True,
            on_step=lambda s, obs, rec: logged.append((s, obs.hwnd, rec.action.op, rec.status)),
        )
        res = runner.run("Search hi")
        self.assertEqual(res.status, "done")
        # type_text & press_keys received refreshed hwnd=202 (not stale 101).
        self.assertEqual(driver.calls[0][2]["hwnd"], 101)
        self.assertEqual(driver.calls[1][2]["hwnd"], 202)
        self.assertEqual(driver.calls[2][2]["hwnd"], 202)
        # Final sub-action logged AFTER settle verification ("changed", not "ok").
        self.assertEqual(logged[2], (1, 202, "key", "changed"))

    def test_memory_retriever_and_consolidator_hooks(self):
        retriever = Mock()
        retriever.retrieve.return_value = SimpleNamespace(
            lines=("[pref] Default browser is Brave",),
            item_ids=("mem-1",),
        )
        consolidator = Mock()
        seen_obs = []
        backend = Mock()
        def decide(obs, stop, on_action=None):
            seen_obs.append(obs)
            return P.parse_ril("«done»")
        backend.decide.side_effect = decide
        runner = CuaRunner(
            self._make_perception(),
            DesktopActuator(driver=FakeDriver()),
            backend,
            memory_retriever=retriever,
            memory_consolidator=consolidator,
            allow_personal_memory=False,
        )
        res = runner.run("Check browser")
        self.assertEqual(res.status, "done")
        self.assertEqual(seen_obs[0].memory_hints, ("[pref] Default browser is Brave",))
        self.assertFalse(retriever.retrieve.call_args.kwargs["allow_personal"])
        consolidator.record_use.assert_called_once_with(("mem-1",), turn_id=res.turn_id)
        consolidator.record_cua_outcome.assert_called_once()
        kw = consolidator.record_cua_outcome.call_args.kwargs
        self.assertEqual(kw["status"], "done")
        self.assertEqual(kw["injected_item_ids"], ("mem-1",))

    def test_streamed_idempotent_open_and_before_state_and_chain_edge_cases(self):
        # 1. Streamed open!"Brave" with quick_frame_fn stays "Already focused" (not clobbered by NO_CHANGE).
        static_frame = _sample_frame(phash="aaaaaaaaaaaaaaaa", delta_pct=0.0)
        idemp_driver = FakeDriver()
        idemp_seen = []
        idemp_backend = Mock()
        def idemp_decide(obs, stop, on_action=None):
            idemp_seen.append(obs)
            acts = P.parse_ril('«open!"Brave"»' if obs.step == 1 else "«done»")
            for a in acts:
                on_action(a)
            return acts
        idemp_backend.decide.side_effect = idemp_decide
        res_idemp = CuaRunner(
            self._make_perception(frames_cycle=[static_frame]),
            DesktopActuator(driver=idemp_driver, quick_frame_fn=lambda **kw: static_frame, settle_timeout_s=0.02, settle_poll_s=0.01),
            idemp_backend,
            streaming_dispatch=True,
        ).run("Open Brave")
        self.assertEqual(res_idemp.status, "done")
        self.assertEqual(res_idemp.receipts[0].status, "changed")
        self.assertEqual(res_idemp.receipts[0].detail, "Already focused")
        self.assertIn("already open and focused", idemp_seen[1].recovery_hint)

        # 2. Streamed light_state_fn title change detected via pre-captured before_state.
        state_val = [(101, "brave.exe", "Page A", False, ("tab", "A", 1, 0))]
        class TitleChangingDriver(FakeDriver):
            def click(self, px, py, *, button, clicks, hwnd, stop, tolerance):
                super().click(px, py, button=button, clicks=clicks, hwnd=hwnd, stop=stop, tolerance=tolerance)
                state_val[0] = (101, "brave.exe", "Page B", False, ("tab", "B", 2, 0))
        act_title = DesktopActuator(
            driver=TitleChangingDriver(hwnd=101),
            quick_frame_fn=lambda **kw: static_frame,
            light_state_fn=lambda hwnd: state_val[0],
            settle_timeout_s=0.03,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        logged = []
        title_backend = Mock()
        def title_decide(obs, stop, on_action=None):
            acts = P.parse_ril("«click!500,500»" if obs.step == 1 else "«done»")
            for a in acts:
                on_action(a)
            return acts
        title_backend.decide.side_effect = title_decide
        res_title = CuaRunner(
            self._make_perception(frames_cycle=[static_frame]),
            act_title,
            title_backend,
            streaming_dispatch=True,
            on_step=lambda s, obs, rec: logged.append((rec.action.op, rec.status, rec.detail)),
        ).run("Switch tab")
        self.assertEqual(res_title.status, "done")
        self.assertEqual(logged[0][1], "changed")
        self.assertIn("title->'Page B'", logged[0][2])

        # 3. «click!500,500>wait!50» on static frame still runs settle and stops stuck on repeat.
        cw_seen = []
        cw_backend = Mock()
        def cw_decide(obs, stop, on_action=None):
            cw_seen.append(obs)
            acts = P.parse_ril("«click!500,500>wait!50»")
            for a in acts:
                on_action(a)
            return acts
        cw_backend.decide.side_effect = cw_decide
        res_cw = CuaRunner(
            self._make_perception(frames_cycle=[static_frame]),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=lambda **kw: static_frame, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
            cw_backend,
            max_steps=6,
            streaming_dispatch=True,
        ).run("Activate frozen button")
        self.assertEqual((res_cw.status, res_cw.steps), ("stuck", 2))
        self.assertTrue(cw_seen[1].recovery_hint)

        # 4. «type!"hi">key!return» on unchanged screen blocks duplicate type on step 2.
        tk_backend = Mock()
        tk_backend.decide.return_value = P.parse_ril('«type!"hi">key!return»')
        res_tk = CuaRunner(
            self._make_perception(frames_cycle=[static_frame]),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=lambda **kw: static_frame, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
            tk_backend,
            max_steps=5,
            streaming_dispatch=False,
        ).run("Send hi")
        self.assertEqual((res_tk.status, res_tk.steps), ("blocked", 2))
        self.assertIn("Identical text already typed", res_tk.message)

        # 5. Forward-progress click -> scroll -> click -> scroll with changing phash does NOT false-trigger A-B-A-B.
        fwd_frames = [_sample_frame(phash=f"{(i * 0x1111):016x}", delta_pct=20.0) for i in range(1, 10)]
        fwd_idx = [0]
        def fwd_probe(**kw):
            fwd_idx[0] += 1
            return fwd_frames[min(fwd_idx[0], len(fwd_frames) - 1)]
        fwd_backend = Mock()
        fwd_backend.decide.side_effect = [
            P.parse_ril("«click!900,500»"),
            P.parse_ril("«scroll!500,500,-3»"),
            P.parse_ril("«click!900,500»"),
            P.parse_ril("«scroll!500,500,-3»"),
            P.parse_ril("«done»"),
        ]
        res_fwd = CuaRunner(
            self._make_perception(frames_cycle=fwd_frames),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=fwd_probe, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
            fwd_backend,
            max_steps=6,
            streaming_dispatch=False,
        ).run("Browse pages")
        self.assertEqual(res_fwd.status, "done")

    def test_cross_hwnd_repeat_spot_pointer_ab_cycle_and_clarify_on_stuck(self):
        from dataclasses import replace

        # 1. Cross-hwnd taskbar repeat clicking (same xy, different hwnd & phash every click):
        #    Step 2 injects recovery_hint forbidding the spot; Step 3 escalates to stuck (or ask when clarify_on_stuck=True).
        for clarify, expected_status in ((False, "stuck"), (True, "ask")):
            seen = []
            perc = self._make_perception()
            orig_cap = perc.capture
            perc.capture = lambda *a, **kw: replace(
                orig_cap(*a, **kw),
                hwnd=100 + kw["step"],
                app_exe="explorer.exe",
            )
            driver = FakeDriver(hwnd=101)
            idx = [0]
            def probe(**kw):
                idx[0] += 1
                return _sample_frame(phash=f"{idx[0] * 0x2222:016x}", delta_pct=25.0)
            backend = Mock()
            def decide(obs, stop, on_action=None):
                seen.append(obs)
                return P.parse_ril("«click!544,973»")
            backend.decide.side_effect = decide
            res = CuaRunner(
                perc,
                DesktopActuator(driver=driver, quick_frame_fn=probe, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
                backend,
                max_steps=6,
                streaming_dispatch=False,
                clarify_on_stuck=clarify,
            ).run("Open Chrome")
            self.assertEqual((res.status, res.steps), (expected_status, 3))
            self.assertIn("544,973", seen[2].recovery_hint)
            if clarify:
                self.assertIn("Open Chrome", res.message)
                self.assertIn("explorer", res.message)

        # 2. Pointer A-B-A-B toggle oscillation across changed screens & different phashes.
        toggle_seen = []
        toggle_idx = [0]
        def toggle_probe(**kw):
            toggle_idx[0] += 1
            return _sample_frame(phash=f"{toggle_idx[0] * 0x3333:016x}", delta_pct=22.0)
        toggle_backend = Mock()
        def toggle_decide(obs, stop, on_action=None):
            toggle_seen.append(obs)
            return P.parse_ril("«click!450,23»" if obs.step % 2 == 1 else "«click!236,204»")
        toggle_backend.decide.side_effect = toggle_decide
        res_toggle = CuaRunner(
            self._make_perception(),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=toggle_probe, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
            toggle_backend,
            max_steps=8,
            streaming_dispatch=False,
        ).run("Switch tab")
        self.assertEqual((res_toggle.status, res_toggle.steps), ("stuck", 5))
        self.assertIn("A-B-A-B", toggle_seen[4].recovery_hint)

        # 3. Immediate repeat-click with clarify_on_stuck=True returns concise clarifying question.
        frames = [_sample_frame(phash=f"{i * 0x1111:016x}", delta_pct=18.0) for i in range(1, 10)]
        rep_backend = Mock()
        rep_backend.decide.side_effect = [P.parse_ril("«click!500,500»"), P.parse_ril("«click!504,502»")]
        res_rep = CuaRunner(
            self._make_perception(frames),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=lambda **kw: frames[-1], cursor_hide_settle_s=0.0),
            rep_backend,
            max_steps=5,
            streaming_dispatch=False,
            clarify_on_stuck=True,
        ).run("Go to Videos")
        self.assertEqual((res_rep.status, res_rep.steps), ("ask", 2))
        self.assertIn("unsure which button to click in brave", res_rep.message)
        self.assertIn("Go to Videos", res_rep.message)

    def test_wait_loop_stops_without_spending_all_fifteen_steps(self):
        backend = Mock()
        backend.decide.return_value = P.parse_ril("«wait!50»")
        runner = CuaRunner(self._make_perception(), DesktopActuator(driver=FakeDriver()),
                           backend, max_steps=15)
        result = runner.run("Go to YouTube")
        self.assertEqual((result.status, result.steps), ("stuck", 3))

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

        seen = []
        class StuckBackend:
            def warm(self, stop): pass
            def decide(self, obs, stop, on_action=None):
                seen.append(obs)
                return P.parse_ril("«click!500,500»")
            def cancel_inflight(self): pass
            def close(self): pass

        runner = CuaRunner(perception, actuator, StuckBackend(), max_steps=10, max_unchanged_repeats=2)
        res = runner.run("Activate frozen button")
        self.assertEqual(res.status, "stuck")
        self.assertEqual(res.steps, 2)
        # Stage 1 injected recovery_hint on step 2 before Stage 2 aborted.
        self.assertTrue(seen[1].recovery_hint)
        self.assertEqual(len(perception.seen_histories[1]), 1)
        self.assertTrue(perception.seen_histories[1][0].delta_note)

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

    def test_title_confirmed_navigation_stops_at_step_one_without_hurting_compound_goals(self):
        # 1. Single-destination profile open: title changes "Home / X - Brave" -> "Paul Mert (@paulmert) / X - Brave"
        #    Must stop immediately at step 1 without calling backend.decide a second time!
        state_val = [(101, "brave.exe", "Home / X - Brave", False, None)]

        class ProfileDriver(FakeDriver):
            def click(self, px, py, *, button, clicks, hwnd, stop, tolerance):
                super().click(px, py, button=button, clicks=clicks, hwnd=hwnd, stop=stop, tolerance=tolerance)
                state_val[0] = (101, "brave.exe", "Paul Mert (@paulmert) / X - Brave", False, None)

        backend = Mock()
        backend.decide.side_effect = [
            P.parse_ril("«click!285,333»"),
            P.parse_ril("«click!98,210»"),  # would wrongly click Home if not stopped!
        ]
        driver = ProfileDriver(hwnd=101)
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: _sample_frame(phash="ffffffffffffffff", delta_pct=25.0),
            light_state_fn=lambda hwnd: state_val[0],
            settle_timeout_s=0.03,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        res = CuaRunner(self._make_perception(), actuator, backend, max_steps=8, streaming_dispatch=False).run(
            "open the profile of Paul Mert"
        )
        self.assertEqual((res.status, res.steps), ("done", 1))
        self.assertEqual(len(driver.calls), 1)
        self.assertEqual(backend.decide.call_count, 1)

        # 2. Compound goal ("Open Paul Mert's profile and follow him") MUST NOT stop at step 1!
        state_val[0] = (101, "brave.exe", "Home / X - Brave", False, None)
        driver2 = ProfileDriver(hwnd=101)
        backend2 = Mock()
        backend2.decide.side_effect = [
            P.parse_ril("«click!285,333»"),
            P.parse_ril("«click!800,200»"),
            P.parse_ril("«done»"),
        ]
        actuator2 = DesktopActuator(
            driver=driver2,
            quick_frame_fn=lambda **kw: _sample_frame(phash="ffffffffffffffff", delta_pct=25.0),
            light_state_fn=lambda hwnd: state_val[0],
            settle_timeout_s=0.03,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        res2 = CuaRunner(self._make_perception(), actuator2, backend2, max_steps=8, streaming_dispatch=False).run(
            "Open Paul Mert's profile and follow him"
        )
        self.assertEqual((res2.status, res2.steps), ("done", 3))
        self.assertEqual(len(driver2.calls), 2)

    def test_dual_frame_verifier_stops_unchanged_title_tab_and_reuses_frame_when_incomplete(self):
        # 1. Tab switch where browser title stays unchanged ("Home / X - Brave"):
        #    verify_done returns True -> stops at Step 1 with zero extra clicks!
        class VerifyingBackend:
            supports_completion_verifier = True

            def __init__(self, actions, verdicts):
                self._actions = list(actions)
                self._verdicts = list(verdicts)
                self.decide_calls = 0
                self.verify_calls = 0

            def warm(self, stop): pass
            def cancel_inflight(self): pass
            def close(self): pass

            def decide(self, obs, stop, on_action=None):
                self.decide_calls += 1
                acts = P.parse_ril(self._actions.pop(0))
                if on_action:
                    for a in acts:
                        on_action(a)
                return acts

            def verify_done(self, obs_before, obs_after, action, delta, stop):
                self.verify_calls += 1
                return self._verdicts.pop(0)

        driver = FakeDriver()
        perc = self._make_perception()
        capture_count = [0]
        orig_cap = perc.capture

        def counted_capture(*a, **kw):
            capture_count[0] += 1
            return orig_cap(*a, **kw)

        perc.capture = counted_capture
        backend = VerifyingBackend(["«click!548,129»", "«click!513,129»"], [True])
        actuator = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: _sample_frame(phash="ffffffffffffffff", delta_pct=30.0),
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        res = CuaRunner(perc, actuator, backend, max_steps=6).run("on the Twitter page, go to the Business tab")
        self.assertEqual((res.status, res.steps), ("done", 1))
        self.assertEqual(len(driver.calls), 1)
        self.assertEqual(backend.verify_calls, 1)

        # 2. Multi-step search: Step 1 click search skips verify_done (no type yet),
        #    Step 2 type skips verify_done, Step 3 Enter triggers verify_done -> True -> done!
        driver2 = FakeDriver()
        perc2 = self._make_perception()
        cap2 = [0]
        orig_cap2 = perc2.capture
        perc2.capture = lambda *a, **kw: (cap2.__setitem__(0, cap2[0] + 1), orig_cap2(*a, **kw))[1]
        backend2 = VerifyingBackend(
            ["«click!462,129»", '«type!"The Weeknd"»', "«key!return»", "«click!638,129»"],
            [True],
        )
        res2 = CuaRunner(perc2, actuator, backend2, max_steps=8).run("Search for The Weeknd")
        self.assertEqual((res2.status, res2.steps), ("done", 3))
        self.assertEqual(backend2.verify_calls, 1)
        self.assertEqual(backend2.decide_calls, 3)

        # 3. When verify_done returns False, the captured post-action frame is REUSED as Step 2's obs!
        driver3 = FakeDriver()
        perc3 = self._make_perception()
        cap3 = [0]
        orig_cap3 = perc3.capture
        perc3.capture = lambda *a, **kw: (cap3.__setitem__(0, cap3[0] + 1), orig_cap3(*a, **kw))[1]
        backend3 = VerifyingBackend(["«click!200,200»", "«click!600,600»"], [False, True])
        res3 = CuaRunner(perc3, actuator, backend3, max_steps=6).run("Open Settings")
        self.assertEqual((res3.status, res3.steps), ("done", 2))
        # Step 1 initial capture + Step 1 post-action capture (reused for Step 2!) + Step 2 post-action capture = 3 (not 4!)
        self.assertEqual(cap3[0], 3)

    def test_multi_spot_wandering_loop_stops_before_third_repeat(self):
        # Mirrors real live-log Turn #9 wandering across multiple spots:
        # Step 1 (285,333) -> Step 2 (98,210) -> Step 3 (285,580) -> Step 4 (285,333 revisit #1)
        # -> Step 5 (285,515 intervening click must NOT reset spot_nudged!) -> Step 6 (285,580 revisit #2 -> STOP!)
        frames = [_sample_frame(phash=f"{i * 0x1234:016x}", delta_pct=25.0) for i in range(1, 15)]
        idx = [0]

        def probe(**kw):
            idx[0] += 1
            return frames[min(idx[0], len(frames) - 1)]

        backend = Mock()
        backend.decide.side_effect = [
            P.parse_ril("«click!285,333»"),
            P.parse_ril("«click!98,210»"),
            P.parse_ril("«click!285,580»"),
            P.parse_ril("«click!285,333»"),
            P.parse_ril("«click!285,515»"),
            P.parse_ril("«click!285,580»"),
            P.parse_ril("«click!285,333»"),
        ]
        res = CuaRunner(
            self._make_perception(frames_cycle=frames),
            DesktopActuator(driver=FakeDriver(), quick_frame_fn=probe, settle_timeout_s=0.02, settle_poll_s=0.01, cursor_hide_settle_s=0.0),
            backend,
            max_steps=10,
            streaming_dispatch=False,
        ).run("open the profile of Paul Mert")
        self.assertEqual(res.status, "stuck")
        self.assertLessEqual(res.steps, 6)

    def test_streaming_ask_cancels_inflight_and_preserves_question_on_tail_error(self):
        static_frame = _sample_frame(phash="aaaa000000000000", delta_pct=0.0)
        backend = Mock()
        actions_seen = []

        def decide_with_ask_and_tail_error(obs, stop, on_action=None):
            ask_act = P.parse_ril('«ask!"Which account?"»')[0]
            follow_act = P.parse_ril("«click!100,100»")[0]
            on_action(ask_act)
            on_action(follow_act)
            raise RuntimeError("tail stream aborted")

        backend.decide.side_effect = decide_with_ask_and_tail_error
        res = CuaRunner(
            self._make_perception(frames_cycle=[static_frame]),
            DesktopActuator(driver=FakeDriver(), cursor_hide_settle_s=0.0),
            backend,
            max_steps=3,
            streaming_dispatch=True,
            on_step=lambda s, obs, rec: actions_seen.append((rec.action.op, rec.status)),
        ).run("Sign in")
        self.assertEqual(res.status, "ask")
        self.assertEqual(res.message, "Which account?")
        backend.cancel_inflight.assert_called_once()
        # Follow-up click after ask must NOT execute.
        self.assertEqual(actions_seen, [("ask", "ask")])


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
