"""Unit tests for VisionProfile, smart_resize, dynamic GBNF, state-aware observation, and thread-local capture."""
from __future__ import annotations

import base64
import io
import threading
import types
import unittest
from unittest.mock import patch

from PIL import Image

import cua_protocol as P
from app.desktop_perception import (
    BoundedUiaScanner,
    DESKFORGE_CPU_VIT_PROFILE,
    DESKFORGE_VISION_PROFILE,
    LOCAL_9B_VISION_PROFILE,
    MISTRAL_VISION_PROFILE,
    ScreenCapturer,
    smart_resize,
)


def _rgb(w: int, h: int, color=(120, 160, 200)) -> Image.Image:
    return Image.new("RGB", (w, h), color)


class VisionProfileAndSmartResizeTests(unittest.TestCase):
    def test_smart_resize_across_resolutions_and_profiles(self):
        cases = [
            (1920, 1080),
            (2560, 1440),
            (2560, 1600),
            (3440, 1440),
            (3840, 2160),
            (1366, 768),
        ]
        profiles = (
            DESKFORGE_VISION_PROFILE,
            DESKFORGE_CPU_VIT_PROFILE,
            LOCAL_9B_VISION_PROFILE,
            MISTRAL_VISION_PROFILE,
        )
        for prof in profiles:
            for sw, sh in cases:
                with self.subTest(profile=prof.name, src=(sw, sh)):
                    w, h = prof.target_size_for(sw, sh)
                    self.assertEqual(w % prof.factor, 0)
                    self.assertEqual(h % prof.factor, 0)
                    self.assertGreaterEqual(w * h, prof.min_pixels)
                    self.assertLessEqual(w * h, prof.max_pixels)
                    if prof.max_edge is not None:
                        self.assertLessEqual(max(w, h), prof.max_edge)
                    ar_err = abs((w / h) - (sw / sh)) / (sw / sh)
                    self.assertLessEqual(ar_err, 0.025)

    def test_exact_16_9_targets(self):
        self.assertEqual(DESKFORGE_VISION_PROFILE.target_size_for(1920, 1080), (1536, 864))
        self.assertEqual(DESKFORGE_CPU_VIT_PROFILE.target_size_for(1920, 1080), (1024, 576))
        self.assertEqual(LOCAL_9B_VISION_PROFILE.target_size_for(1920, 1080), (1024, 576))
        self.assertEqual(MISTRAL_VISION_PROFILE.target_size_for(1920, 1080), (1288, 728))
        self.assertEqual(DESKFORGE_VISION_PROFILE.estimate_tokens(1536, 864), 1296)
        self.assertEqual(MISTRAL_VISION_PROFILE.estimate_tokens(1288, 728), 1196)
        # Degenerate dims handled safely
        w, h = smart_resize(0, 0, factor=32, min_pixels=204_800, max_pixels=589_824)
        self.assertEqual((w % 32, h % 32), (0, 0))

    def test_smart_resize_never_upscales_mid_size_native_monitors(self):
        for sw, sh in ((1280, 720), (1366, 768), (1023, 607)):
            for prof in (DESKFORGE_VISION_PROFILE, MISTRAL_VISION_PROFILE):
                with self.subTest(profile=prof.name, src=(sw, sh)):
                    w, h = prof.target_size_for(sw, sh)
                    self.assertLessEqual(w, sw)
                    self.assertLessEqual(h, sh)
                    self.assertEqual(w % prof.factor, 0)
                    self.assertEqual(h % prof.factor, 0)
                    self.assertGreaterEqual(w * h, prof.min_pixels)
                    self.assertLessEqual(w * h, prof.max_pixels)


class ProtocolStateAndGbnfTests(unittest.TestCase):
    def test_norm_float_to_screen_precision_and_multimonitor(self):
        frame = P.ScreenFrame(
            jpeg_b64="AA==",
            width=1536,
            height=864,
            monitor_rect=(0, 0, 1920, 1080),
        )
        self.assertEqual(P.norm_float_to_screen(0.0, 0.0, frame), (0, 0))
        self.assertEqual(P.norm_float_to_screen(1.0, 1.0, frame), (1919, 1079))
        self.assertEqual(P.norm_float_to_screen(0.2500, 0.7000, frame), (480, 755))
        # Clamp out-of-range floats
        self.assertEqual(P.norm_float_to_screen(-0.5, 1.5, frame), (0, 1079))
        # Negative-origin secondary monitor
        neg_frame = P.ScreenFrame(
            jpeg_b64="AA==",
            width=1536,
            height=864,
            monitor_rect=(-1920, 100, 0, 1180),
        )
        self.assertEqual(P.norm_float_to_screen(0.0, 0.0, neg_frame), (-1920, 100))
        self.assertEqual(P.norm_float_to_screen(1.0, 1.0, neg_frame), (-1, 1179))

    def test_new_ops_parse_and_format_roundtrip(self):
        for sample in (
            "«middle!@2»",
            "«middle!400,300»",
            "«triple!@1»",
            "«triple!200,800»",
            "«hscroll!500,500,-4»",
            "«hscroll!100,200,6»",
        ):
            with self.subTest(sample=sample):
                acts = P.parse_ril(sample)
                self.assertEqual(P.format_ril(acts), sample)

    def test_build_ril_gbnf_restricts_node_ids(self):
        g_empty = P.build_ril_gbnf([])
        self.assertIn("target ::= coord", g_empty)
        self.assertNotIn("node-id ::=", g_empty)
        self.assertNotIn("pos-int ::=", g_empty)

        g_nodes = P.build_ril_gbnf([3, 1, 12, 1000, 1, 0, -2])
        self.assertIn("target ::= node-id | coord", g_nodes)
        self.assertIn('node-id ::= "@12" | "@1" | "@3"', g_nodes)
        self.assertNotIn('"@1000"', g_nodes)
        self.assertNotIn('"@4"', g_nodes)
        self.assertNotIn('"@0"', g_nodes)
        self.assertIn("root ::=", g_nodes)
        for g in (P.RIL_GBNF, g_empty, g_nodes):
            self.assertIn('"middle"', g)
            self.assertIn('"triple"', g)
            self.assertIn('"hscroll!"', g)

    def test_format_observation_text_renders_state_memory_and_recovery(self):
        obs = P.AgentObservation(
            turn_id="t-1",
            epoch=1,
            step=2,
            max_steps=10,
            goal="Open Bluetooth settings",
            app_exe="SystemSettings.exe",
            window_title="Settings",
            cursor_norm=(120, 240),
            nodes=(
                P.UiNode(1, "tab", "Bluetooth & devices", (20, 200, 220, 260), ("selected",)),
                P.UiNode(2, "field", "Search", (300, 40, 600, 80), ("focused", "editable"), value="blue"),
                P.UiNode(3, "field", "PIN", (300, 100, 600, 140), ("password",), value="secret123"),
            ),
            history=(
                P.StepSummary(
                    1,
                    "«click!@1»",
                    "unchanged",
                    target_label='tab "Bluetooth & devices"',
                    delta_note="already selected, px=0.1%",
                ),
            ),
            delta_pct=0.0,
            window_state="maximized",
            open_windows=("SystemSettings.exe (focused)", "brave.exe (visible)"),
            focused_control='field "Search"',
            last_delta="NO_CHANGE (px=0.1%)",
            recovery_hint="Tab is already selected; emit «done» if satisfied.",
            memory_hints=("Settings opens faster via ms-settings:",),
        )
        text = P.format_observation_text(obs, include_ui=True)
        self.assertIn("State: maximized", text)
        self.assertIn("Focused: field 'Search'", text)
        self.assertIn("Windows: SystemSettings.exe (focused), brave.exe (visible)", text)
        self.assertIn("Mem:\n- Settings opens faster via ms-settings:", text)
        self.assertIn("Last: NO_CHANGE (px=0.1%)", text)
        self.assertIn("Recovery: Tab is already selected; emit «done» if satisfied.", text)
        self.assertIn('@1 tab "Bluetooth & devices" [120,230] (selected)', text)
        self.assertIn('@2 field "Search" [450,60] (focused, val="blue")', text)
        self.assertIn('@3 field "PIN" [450,120] (password)', text)
        self.assertNotIn("secret123", text)
        self.assertIn('1: «click!@1» (tab \'Bluetooth & devices\') -> unchanged (already selected, px=0.1%)', text)


class CaptureAndUiaEnrichmentTests(unittest.TestCase):
    def test_lanczos_jpeg_444_and_png_encoding(self):
        cap = ScreenCapturer(profile=DESKFORGE_VISION_PROFILE, grab_fn=lambda r: _rgb(1920, 1080))
        frame = cap.capture(rect=(0, 0, 1920, 1080), dpi_scale=1.0)
        cap.close()
        self.assertEqual((frame.width, frame.height), (1536, 864))
        self.assertEqual(frame.mime_type, "image/jpeg")
        self.assertEqual(frame.src_size, (1920, 1080))
        img = Image.open(io.BytesIO(base64.b64decode(frame.jpeg_b64)))
        self.assertEqual(img.format, "JPEG")
        self.assertEqual(img.size, (1536, 864))

        cap_png = ScreenCapturer(profile=MISTRAL_VISION_PROFILE, image_format="png", grab_fn=lambda r: _rgb(1920, 1080))
        f_png = cap_png.capture(rect=(0, 0, 1920, 1080), dpi_scale=1.0)
        cap_png.close()
        self.assertEqual(f_png.mime_type, "image/png")
        img_png = Image.open(io.BytesIO(base64.b64decode(f_png.jpeg_b64)))
        self.assertEqual(img_png.format, "PNG")
        self.assertEqual(img_png.size, (1288, 728))

    def test_thread_local_mss_creates_one_instance_per_thread_and_closes_all(self):
        created = []
        closed = []
        lock = threading.Lock()

        class FakeShot:
            size = (64, 64)
            bgra = b"\x00\x00\x00\xff" * (64 * 64)

        class FakeMss:
            def __init__(self, tid):
                self.tid = tid

            def grab(self, region):
                return FakeShot()

            def close(self):
                with lock:
                    closed.append(self.tid)

        fake_mod = types.SimpleNamespace(
            mss=lambda: (
                lambda inst: (lock.acquire(), created.append(inst), lock.release(), inst)[3]
            )(FakeMss(threading.get_ident()))
        )

        with patch.dict("sys.modules", {"mss": fake_mod}):
            cap = ScreenCapturer(profile=DESKFORGE_CPU_VIT_PROFILE)
            errs = []

            def worker():
                try:
                    cap._grab_raw((0, 0, 64, 64))
                    cap._grab_raw((0, 0, 64, 64))
                except Exception as exc:
                    errs.append(exc)

            t1 = threading.Thread(target=worker)
            t2 = threading.Thread(target=worker)
            t1.start()
            t2.start()
            t1.join(3)
            t2.join(3)
            cap.close()

        self.assertEqual(errs, [])
        self.assertEqual(len(created), 2)
        self.assertNotEqual(created[0].tid, created[1].tid)
        self.assertEqual(sorted(closed), sorted(c.tid for c in created))

    def test_own_pid_fallback_resets_stale_class_name(self):
        import os
        from app.desktop_perception import DesktopPerception
        seen_cls = []

        def fake_safe_identity(hwnd):
            if hwnd == 10:
                return os.getpid(), "AakashDive", (0, 0, 500, 500), "TkTopLevel"
            raise RuntimeError("not found")

        def fake_is_shell(hwnd, cls_name=""):
            seen_cls.append((hwnd, cls_name))
            return False

        fake_focus = types.SimpleNamespace(
            safe_identity=fake_safe_identity,
            is_shell_window=fake_is_shell,
            list_top_windows=lambda **k: (),
        )
        cap = ScreenCapturer(profile=DESKFORGE_CPU_VIT_PROFILE, grab_fn=lambda r: _rgb(64, 64))
        scanner = BoundedUiaScanner(scan_fn=lambda *a: ())
        perc = DesktopPerception(capturer=cap, scanner=scanner)
        with patch.dict("sys.modules", {"app.windows_focus": fake_focus}), \
             patch("app.windows_mouse.foreground", return_value=10), \
             patch("app.windows_mouse.cursor", return_value=(100, 100)), \
             patch("app.windows_observer.capture_target", return_value=(20, (9999, "Notepad"))), \
             patch("app.windows_observer.executable", return_value="notepad.exe"), \
             patch("app.windows_observer.WindowObserver"):
            info = perc._read_window_info()
        perc.close()
        self.assertEqual(info[0], 20)
        self.assertEqual(info[1], "notepad.exe")
        self.assertIn((20, ""), seen_cls)
        self.assertNotIn((20, "TkTopLevel"), seen_cls)

    def test_uia_scanner_reads_selection_toggle_expand_and_value_patterns(self):
        def ctrl(ctype, name, box, *, focused=False, is_pwd=False, selected=False, toggle=None, expand=None, value=None, children=()):
            br = types.SimpleNamespace(left=box[0], top=box[1], right=box[2], bottom=box[3])
            return types.SimpleNamespace(
                ControlTypeName=ctype,
                Name=name,
                IsOffscreen=False,
                IsPassword=is_pwd,
                IsEnabled=True,
                HasKeyboardFocus=focused,
                BoundingRectangle=br,
                GetChildren=lambda: children,
                GetSelectionItemPattern=lambda: types.SimpleNamespace(IsSelected=selected),
                GetTogglePattern=lambda: types.SimpleNamespace(ToggleState=toggle) if toggle is not None else None,
                GetExpandCollapsePattern=lambda: types.SimpleNamespace(ExpandCollapseState=expand) if expand is not None else None,
                GetValuePattern=lambda: types.SimpleNamespace(Value=value) if value is not None else None,
            )

        root = ctrl("WindowControl", "App", (0, 0, 1920, 1080), children=(
            ctrl("TabItemControl", "Display", (20, 40, 180, 80), selected=True),
            ctrl("CheckBoxControl", "Dark mode", (20, 100, 180, 140), toggle=1),
            ctrl("ButtonControl", "More", (20, 160, 180, 200), expand=0),
            ctrl("DocumentControl", "Application", (100, 20, 800, 700), children=(
                ctrl("EditControl", "Search", (300, 40, 700, 80), focused=True, value="x" * 60),
            )),
            ctrl("EditControl", "Password", (300, 100, 700, 140), is_pwd=True, value="hunter2"),
        ))
        scanner = BoundedUiaScanner(scan_fn=lambda *a: ())
        nodes = scanner._scan_uia(types.SimpleNamespace(ControlFromHandle=lambda h: root), 1, (0, 0, 1920, 1080), 10, 0.25)
        by_name = {n.name: n for n in nodes}
        self.assertIn("selected", by_name["Display"].states)
        self.assertIn("checked", by_name["Dark mode"].states)
        self.assertIn("collapsed", by_name["More"].states)
        self.assertIn("focused", by_name["Search"].states)
        self.assertEqual(len(by_name["Search"].value), 32)
        pwd = [n for n in nodes if "password" in n.states][0]
        self.assertEqual(pwd.value, "")
        self.assertNotIn("hunter2", repr(nodes))


if __name__ == "__main__":
    unittest.main()
