"""Offline unit tests for app/windows_focus.py, Mouse bind_mode, and DesktopActuator PostActionDelta."""
from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import cua_protocol as P
from app import desktop_actuator as da
from app import windows_focus as wf
from app import windows_mouse as wm


class SendInputTests(unittest.TestCase):
    def test_pointer_and_focus_batches_use_same_signature(self):
        batches = []

        def capture(count, events, size):
            wm.user.SendInput.argtypes[1].from_param(events)
            batches.append([(event.kind, event.data.key.key, event.data.key.flags)
                            for event in events])
            return count

        with patch.object(wm, "send", side_effect=capture):
            wm.emit(wm.Input())
            wf._tap_alt()
        self.assertEqual(batches, [[(0, 0, 0)], [(1, wf.VK_MENU, 0), (1, wf.VK_MENU, 2)]])

    def test_mouse_batch_after_focus_import(self):
        # Fresh interpreters reproduce both startup orders. Zero events and
        # zero cbSize exercise ctypes argument conversion without moving the mouse.
        for modules in ("windows_mouse, windows_focus", "windows_focus, windows_mouse"):
            with self.subTest(modules=modules):
                result = subprocess.run(
                    [sys.executable, "-c",
                     f"from app import {modules}\n"
                     "windows_mouse.send(0, (windows_mouse.Input * 1)(), 0)"],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


def _encode_png_as_jpeg_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_frame(
    img: Image.Image | None = None,
    *,
    rect=(0, 0, 640, 360),
    phash="0000000000000000",
    delta_pct=0.0,
) -> P.ScreenFrame:
    return P.ScreenFrame(
        jpeg_b64=_encode_png_as_jpeg_b64(img) if img is not None else "AA==",
        width=img.width if img is not None else 640,
        height=img.height if img is not None else 360,
        monitor_rect=rect,
        dpi_scale=1.0,
        ts=1.0,
        phash=phash,
        delta_pct=delta_pct,
    )


def _make_obs(frame: P.ScreenFrame, *, hwnd=101, title="App", exe="app.exe", nodes=()) -> P.AgentObservation:
    return P.AgentObservation(
        turn_id="t-1",
        epoch=1,
        step=1,
        max_steps=10,
        goal="Test action",
        app_exe=exe,
        window_title=title,
        cursor_norm=(500, 500),
        frame=frame,
        nodes=tuple(nodes),
        hwnd=hwnd,
    )


class _FakeDriver:
    def __init__(self, hwnd=101):
        self.hwnd = hwnd
        self.calls = []

    def foreground_hwnd(self):
        return self.hwnd

    def click(self, px, py, *, button, clicks, hwnd, stop, tolerance):
        self.calls.append(("click", px, py, button, clicks, hwnd))

    def move(self, px, py, *, hwnd, stop, tolerance):
        self.calls.append(("move", px, py, hwnd))

    def drag(self, x1, y1, x2, y2, *, hwnd, stop, tolerance):
        self.calls.append(("drag", x1, y1, x2, y2, hwnd))

    def scroll(self, px, py, wheel_delta, *, hwnd, stop, tolerance):
        self.calls.append(("scroll", px, py, wheel_delta, hwnd))

    def hscroll(self, px, py, wheel_delta, *, hwnd, stop, tolerance):
        self.calls.append(("hscroll", px, py, wheel_delta, hwnd))

    def type_text(self, text, *, hwnd, stop, tolerance):
        self.calls.append(("type_text", text, hwnd))

    def press_keys(self, vks, *, hwnd, stop, tolerance):
        self.calls.append(("press_keys", vks, hwnd))

    def open_app(self, app_name, *, stop):
        self.calls.append(("open_app", app_name))
        return app_name

    def open_url(self, url, *, stop):
        self.calls.append(("open_url", url))


class SafeIdentityTests(unittest.TestCase):
    def test_empty_title_shell_windows_succeed(self):
        for cls in ("WorkerW", "Progman", "Shell_TrayWnd", "Windows.UI.Core.CoreWindow"):
            with self.subTest(cls=cls):
                def fill_pid(hwnd, ptr):
                    ptr._obj.value = 555
                    return 1

                def fill_rect(hwnd, ptr):
                    r = ptr._obj
                    r.left, r.top, r.right, r.bottom = 0, 0, 1920, 1080
                    return 1

                with patch.object(wf, "is_window", return_value=True), \
                     patch.object(wf, "get_window_thread_pid", side_effect=fill_pid), \
                     patch.object(wf, "get_window_rect", side_effect=fill_rect), \
                     patch.object(wf, "get_window_text", return_value=0), \
                     patch.object(wf, "_read_class_name", return_value=cls):
                    pid, title, rect, out_cls = wf.safe_identity(1234)
                    self.assertEqual((pid, title, rect, out_cls), (555, "", (0, 0, 1920, 1080), cls))
                    self.assertTrue(wf.is_shell_window(1234, out_cls))

    def test_destroyed_hwnd_raises(self):
        with patch.object(wf, "is_window", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "disappeared"):
                wf.safe_identity(9999)
        with self.assertRaisesRegex(RuntimeError, "disappeared"):
            wf.safe_identity(0)

    def test_mouse_identity_allows_shell_empty_title_or_flag(self):
        def fill_pid(hwnd, ptr):
            ptr._obj.value = 444
            return 1

        def fill_rect(hwnd, ptr):
            r = ptr._obj
            r.left, r.top, r.right, r.bottom = 0, 0, 100, 100
            return 1

        def fill_cls(name):
            def _fn(hwnd, buf, size):
                buf.value = name
                return len(name)
            return _fn

        with patch.object(wm, "process", side_effect=fill_pid), \
             patch.object(wm, "rectangle", side_effect=fill_rect), \
             patch.object(wm, "title", return_value=0), \
             patch.object(wm, "class_name", side_effect=fill_cls("Shell_TrayWnd")):
            self.assertEqual(wm.identity(7), (444, "", (0, 0, 100, 100)))

        with patch.object(wm, "process", side_effect=fill_pid), \
             patch.object(wm, "rectangle", side_effect=fill_rect), \
             patch.object(wm, "title", return_value=0), \
             patch.object(wm, "class_name", side_effect=fill_cls("CustomEmptyClass")):
            with self.assertRaisesRegex(RuntimeError, "disappeared"):
                wm.identity(7)
            self.assertEqual(wm.identity(7, allow_empty_title=True), (444, "", (0, 0, 100, 100)))


class FocusWindowTests(unittest.TestCase):
    def _mock_pid(self, pid_val, tid_val=200):
        def _fn(hwnd, ptr):
            if ptr is not None:
                ptr._obj.value = pid_val
            return tid_val
        return _fn

    def test_refuses_self_pid_and_invalid_hwnd(self):
        stop = threading.Event()
        with patch.object(wf, "is_window", return_value=False):
            self.assertFalse(wf.focus_window(12, stop))
        with patch.object(wf, "is_window", return_value=True), \
             patch.object(wf, "get_window_thread_pid", side_effect=self._mock_pid(os.getpid())):
            self.assertFalse(wf.focus_window(12, stop))

    def test_restores_iconic_and_uses_attach_thread_input_fallback(self):
        stop = threading.Event()
        iconic_state = [True]
        fore = [99]
        attach_calls = []

        def fake_show(hwnd, cmd):
            if cmd == wf.SW_RESTORE:
                iconic_state[0] = False
            return True

        def fake_attach(a, b, flag):
            attach_calls.append((a, b, flag))
            return True

        sfg_calls = [0]

        def fake_sfg(hwnd):
            sfg_calls[0] += 1
            if sfg_calls[0] >= 2:  # Succeeds inside AttachThreadInput block
                fore[0] = hwnd
                return True
            return False

        with patch.object(wf, "is_window", return_value=True), \
             patch.object(wf, "get_window_thread_pid", side_effect=self._mock_pid(777, tid_val=202)), \
             patch.object(wf, "is_iconic", side_effect=lambda h: iconic_state[0]), \
             patch.object(wf, "show_window", side_effect=fake_show) as show, \
             patch.object(wf, "get_foreground", side_effect=lambda: fore[0]), \
             patch.object(wf, "set_foreground", side_effect=fake_sfg), \
             patch.object(wf, "get_current_thread_id", return_value=101), \
             patch.object(wf, "attach_thread_input", side_effect=fake_attach), \
             patch.object(wf, "bring_to_top", return_value=True) as bring, \
             patch.object(wf, "set_active", return_value=12) as set_act:
            self.assertTrue(wf.focus_window(12, stop, timeout_s=0.2))
            show.assert_called_once_with(12, wf.SW_RESTORE)
            bring.assert_called_once_with(12)
            set_act.assert_called_once_with(12)
            # Every True attach must have a matching False detach.
            self.assertIn((101, 202, True), attach_calls)
            self.assertIn((101, 202, False), attach_calls)

    def test_alt_tap_fallback_when_attach_fails(self):
        stop = threading.Event()
        fore = [99]
        alt_tapped = [False]

        def fake_tap():
            alt_tapped[0] = True

        def fake_sfg(hwnd):
            if alt_tapped[0]:
                fore[0] = hwnd
                return True
            return False

        with patch.object(wf, "is_window", return_value=True), \
             patch.object(wf, "get_window_thread_pid", side_effect=self._mock_pid(777, tid_val=202)), \
             patch.object(wf, "is_iconic", return_value=False), \
             patch.object(wf, "get_foreground", side_effect=lambda: fore[0]), \
             patch.object(wf, "set_foreground", side_effect=fake_sfg), \
             patch.object(wf, "get_current_thread_id", return_value=101), \
             patch.object(wf, "attach_thread_input", return_value=True), \
             patch.object(wf, "bring_to_top", return_value=True), \
             patch.object(wf, "set_active", return_value=12), \
             patch.object(wf, "allow_set_foreground", return_value=True) as allow_fg, \
             patch.object(wf, "_tap_alt", side_effect=fake_tap) as tap:
            self.assertTrue(wf.focus_window(12, stop, timeout_s=0.2))
            allow_fg.assert_called_once_with(wf.ASFW_ANY)
            tap.assert_called_once()


class FocusOrLaunchTests(unittest.TestCase):
    def test_focuses_existing_minimized_window_without_launching(self):
        stop = threading.Event()
        existing = wf.WindowSummary(hwnd=55, exe="systemsettings.exe", title="Settings", state="minimized")
        with patch.object(wf, "find_app_windows", return_value=[existing]), \
             patch.object(wf, "focus_window", return_value=True) as focus, \
             patch("app.windows_focus.os.startfile") as startfile:
            hwnd, resolved, launched = wf.focus_or_launch_app("Settings", stop)
            self.assertEqual((hwnd, resolved, launched), (55, "Settings", False))
            focus.assert_called_once_with(55, stop)
            startfile.assert_not_called()

    def test_launches_when_not_running_and_focuses_new_window(self):
        stop = threading.Event()
        new_win = wf.WindowSummary(hwnd=88, exe="notepad.exe", title="Untitled - Notepad", state="visible")
        with patch.object(wf, "find_app_windows", side_effect=[[], [new_win]]), \
             patch("app.windows_direct.app_id", return_value=("Notepad", "Microsoft.Notepad")), \
             patch("app.windows_focus.os.startfile") as startfile, \
             patch.object(wf, "get_foreground", return_value=0), \
             patch.object(wf, "focus_window", return_value=True) as focus:
            hwnd, resolved, launched = wf.focus_or_launch_app("Notepad", stop, launch_timeout_s=0.5)
            self.assertEqual((hwnd, resolved, launched), (88, "Notepad", True))
            startfile.assert_called_once_with("shell:AppsFolder\\Microsoft.Notepad")
            focus.assert_called_once_with(88, stop)

    def test_find_app_windows_excludes_browser_tabs_and_ranks_by_tier(self):
        brave_settings = wf.WindowSummary(hwnd=1, exe="brave.exe", title="Settings - Brave", state="focused")
        brave_yt = wf.WindowSummary(hwnd=2, exe="brave.exe", title="YouTube - Brave", state="visible")
        win_settings = wf.WindowSummary(hwnd=3, exe="applicationframehost.exe", title="Settings", state="minimized")
        win_paint = wf.WindowSummary(hwnd=4, exe="mspaint.exe", title="Untitled - Paint", state="minimized")
        brave_paint = wf.WindowSummary(hwnd=5, exe="brave.exe", title="MS Paint tutorial - Brave", state="focused")

        with patch.object(
            wf,
            "list_top_windows",
            return_value=(brave_settings, brave_yt, win_settings, win_paint, brave_paint),
        ):
            # Known non-browser apps exclude browser tabs completely.
            self.assertEqual(wf.find_app_windows("Settings"), [win_settings])
            self.assertEqual(wf.find_app_windows("Paint"), [win_paint])
            # Tier 2 word-boundary match ("YouTube - Brave") excluded when max_tier=1 (used by WM_CLOSE).
            self.assertEqual(wf.find_app_windows("YouTube", max_tier=1), [])
            self.assertEqual(wf.find_app_windows("YouTube", max_tier=2), [brave_yt])

    def test_capture_target_returns_none_on_foreground_shell_window(self):
        from app import windows_observer as wo

        with patch.object(wo, "foreground", return_value=77), \
             patch.object(wo, "is_visible", return_value=True), \
             patch.object(wo, "is_minimized", return_value=False), \
             patch.object(wo, "is_shell_window", return_value=True), \
             patch.object(wo, "identity", return_value=(500, "", (0, 0, 1920, 40))):
            self.assertIsNone(wo.capture_target())


class MouseBindModeTests(unittest.TestCase):
    def test_operator_window_cannot_receive_pointer_input(self):
        import os
        def own_window(hwnd, pid):
            pid._obj.value = os.getpid()
            return 1
        with patch.object(wm, "identity", return_value=(100, "", (0, 0, 1920, 1080))), \
             patch.object(wm, "is_window", return_value=True), patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", return_value=(10, 10)), patch.object(wm, "at_point", return_value=8), \
             patch.object(wm, "process", side_effect=own_window):
            mouse = wm.Mouse(7, threading.Event(), time.monotonic()+5, bind_mode="cua_pointer")
            with self.assertRaisesRegex(RuntimeError, "operator"):
                mouse.check((10, 10))

    def test_cua_pointer_allows_background_and_desktop_click(self):
        stop = threading.Event()
        with patch.object(wm, "identity", return_value=(100, "", (0, 0, 1920, 1080))), \
             patch.object(wm, "foreground", return_value=999), \
             patch.object(wm, "is_window", return_value=True), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", return_value=(10, 10)):
            m = wm.Mouse(7, stop, time.monotonic() + 5, cursor_tolerance_px=5, bind_mode="cua_pointer")
            # Different foreground & occluded target do not abort cua_pointer.
            m.check(target=(50, 50))

        with patch.object(wm, "identity", return_value=(100, "", (0, 0, 1920, 1080))), \
             patch.object(wm, "is_window", return_value=False), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", return_value=(10, 10)):
            with self.assertRaisesRegex(RuntimeError, "disappeared"):
                wm.Mouse(7, stop, time.monotonic() + 5, bind_mode="cua_pointer")

    def test_cua_keyboard_allows_title_and_rect_change_but_blocks_pid_change(self):
        stop = threading.Event()
        ids = iter([
            (123, "Doc 1", (0, 0, 800, 600)),             # __init__ bound
            (123, "Doc 1", (0, 0, 800, 600)),             # __init__ check()
            (123, "Doc 1 - Edited", (0, 0, 1920, 1080)),  # fullscreen + title mutation
            (999, "Other App", (0, 0, 1920, 1080)),       # different pid -> must abort
        ])
        with patch.object(wm, "identity", side_effect=lambda h, **kw: next(ids)), \
             patch.object(wm, "foreground", return_value=7), \
             patch.object(wm, "pressed", return_value=0), \
             patch.object(wm, "cursor", return_value=(10, 10)):
            m = wm.Mouse(7, stop, time.monotonic() + 5, bind_mode="cua_keyboard")
            m.check()
            with self.assertRaisesRegex(RuntimeError, "active window changed"):
                m.check()


class ActuatorDeltaAndCursorTests(unittest.TestCase):
    def test_cursor_hidden_before_settle_probe(self):
        events = []
        driver = _FakeDriver(hwnd=101)
        frame = _make_frame(phash="0000000000000000", delta_pct=0.0)

        def probe(**kw):
            events.append("probe")
            return frame

        actuator = da.DesktopActuator(
            driver=driver,
            pointer_callback=lambda kind, data: events.append(kind),
            quick_frame_fn=probe,
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        obs = _make_obs(frame)
        actuator.execute(P.AgentAction("click", x=500, y=500), obs, threading.Event())
        self.assertLess(events.index("hide"), events.index("probe"))

    def test_one_bit_phash_and_small_noise_are_unchanged(self):
        driver = _FakeDriver(hwnd=101)
        before = _make_frame(phash="0000000000000000", delta_pct=0.0)
        # 1-bit flip and 0.6% global delta -> MUST be unchanged.
        after = _make_frame(phash="0000000000000001", delta_pct=0.6)
        actuator = da.DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: after,
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        receipt = actuator.execute(P.AgentAction("click", x=500, y=500), _make_obs(before), threading.Event())
        self.assertEqual(receipt.status, "unchanged")
        self.assertIn("NO_CHANGE", receipt.detail)

    def test_structural_and_roi_changes_report_changed(self):
        driver = _FakeDriver(hwnd=101)
        # 1. Structural title change with 0% pixel delta -> changed.
        states = iter([
            (101, "settings.exe", "Home", False, ("text", "Home", 1, 0)),
            (101, "settings.exe", "Bluetooth", False, ("text", "BT", 2, 0)),
        ])
        still = _make_frame(phash="0000000000000000", delta_pct=0.0)
        actuator = da.DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: still,
            light_state_fn=lambda hwnd: next(states),
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        r_struct = actuator.execute(P.AgentAction("click", x=200, y=200), _make_obs(still), threading.Event())
        self.assertEqual(r_struct.status, "changed")
        self.assertIn("title->", r_struct.detail)

        # 2. Local ROI change (>=4.5%) with 2-bit phash flip while global <1.2% -> changed.
        img_before = Image.new("RGB", (640, 360), (20, 20, 20))
        img_after = img_before.copy()
        draw = ImageDraw.Draw(img_after)
        # Draw bright box inside ROI around (320, 180) but outside the 28x28 cursor center.
        draw.rectangle((345, 160, 390, 210), fill=(250, 250, 250))
        f_before = _make_frame(img_before, phash="0000000000000000")
        f_after = _make_frame(img_after, phash="0000000000000003")  # Hamming == 2
        actuator_roi = da.DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: f_after,
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        r_roi = actuator_roi.execute(P.AgentAction("click", x=500, y=500), _make_obs(f_before), threading.Event())
        self.assertEqual(r_roi.status, "changed")
        self.assertGreaterEqual(actuator_roi.last_delta.roi_delta_pct, 4.5)

        # Backward-compat _verify_settle wrapper agrees with ROI-only delta.changed.
        rep_delta, rep_struct = actuator_roi._verify_settle(
            _make_obs(f_before),
            101,
            threading.Event(),
            click_px=(320, 180),
        )
        self.assertFalse(rep_struct)
        self.assertGreaterEqual(rep_delta, actuator_roi.pixel_change_threshold)

    def test_verify_settle_delta_detects_zero_to_nonzero_hwnd(self):
        driver = _FakeDriver(hwnd=42000)
        still = _make_frame(phash="0000000000000000", delta_pct=0.0)
        actuator = da.DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: still,
            settle_timeout_s=0.05,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        delta = actuator.verify_settle_delta(_make_obs(still, hwnd=0), 0, threading.Event())
        self.assertTrue(delta.changed)
        self.assertTrue(delta.hwnd_changed)

    def test_open_returns_unchanged_when_nothing_changes(self):
        driver = _FakeDriver(hwnd=101)
        still = _make_frame(phash="0000000000000000", delta_pct=0.0)
        actuator = da.DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: still,
            open_settle_timeout_s=0.05,
            settle_poll_s=0.01,
        )
        receipt = actuator.execute(P.AgentAction("open", text="Notepad"), _make_obs(still), threading.Event())
        self.assertEqual(receipt.status, "unchanged")

    def test_pyautogui_vk_aliases(self):
        self.assertEqual(da.resolve_vk_chord("winleft+d"), (0x5B, ord("D")))
        self.assertEqual(da.resolve_vk_chord("super+pgdn"), (0x5B, 0x22))
        self.assertEqual(da.resolve_vk_chord("meta+c"), (0x5B, ord("C")))
        self.assertEqual(da.resolve_vk_chord("win"), (0x5B,))
        self.assertEqual(da.resolve_vk_chord("ctrl"), (0x11,))
        self.assertEqual(da.resolve_vk_chord("pgup"), (0x21,))
        self.assertEqual(da.resolve_vk_chord("esc"), (0x1B,))
        self.assertEqual(da.resolve_vk_chord("del"), (0x2E,))
        self.assertEqual(da.resolve_vk_chord("return"), (0x0D,))
        self.assertEqual(da.resolve_vk_chord("ctrl+-"), (0x11, 0xBD))
        self.assertEqual(da.resolve_vk_chord("["), (0xDB,))

    def test_middle_triple_hscroll_float_coords_and_virtual_clamp(self):
        driver = _FakeDriver(hwnd=101)
        actuator = da.DesktopActuator(driver=driver, cursor_hide_settle_s=0.0)
        obs = _make_obs(_make_frame(rect=(0, 0, 1001, 501)))
        stop = threading.Event()

        act_mid = SimpleNamespace(op="middle", target_id=None, x=0, y=0, fx=0.25, fy=0.5, text="", keys="", dy=None, ms=None)
        actuator.execute(act_mid, obs, stop, verify_settle=False)
        self.assertEqual(driver.calls[-1], ("click", 250, 250, "middle", 1, 101))

        act_tri = SimpleNamespace(op="triple", target_id=None, x=500, y=500, text="", keys="", dy=None, ms=None)
        actuator.execute(act_tri, obs, stop, verify_settle=False)
        self.assertEqual(driver.calls[-1], ("click", 500, 250, "left", 3, 101))

        act_hs = SimpleNamespace(op="hscroll", target_id=None, x=500, y=500, dy=-2, text="", keys="", ms=None)
        actuator.execute(act_hs, obs, stop, verify_settle=False)
        self.assertEqual(driver.calls[-1], ("hscroll", 500, 250, -240, 101))

        with patch.object(wm, "metric", side_effect=lambda idx: 0 if idx in (76, 77) else (0 if idx == 78 else 1080)):
            self.assertEqual(wm._virtual_desktop_coords((-500, 9999)), (0, 65535))


if __name__ == "__main__":
    unittest.main()
