import threading
import unittest
from unittest.mock import Mock
from app.desktop_perception import DesktopPerception, ScreenCapturer, DESKFORGE_VISION_PROFILE
from PIL import Image


def perception(profile=None):
    rect = (0, 0, 1920, 1080)
    scanner = Mock(budget_s=0.1)
    scanner.scan.return_value = ()
    p = DesktopPerception(
        profile=profile,
        capturer=ScreenCapturer(profile=profile, grab_fn=lambda r: Image.new('RGB', r[2:], 'white')),
        scanner=scanner,
        window_info_fn=lambda: (1, 'test.exe', 'Test', rect, (0, 0), ''),
    )
    p._read_window_context = lambda *_: ('normal', ())
    return p


class InferenceTests(unittest.TestCase):
    def test_routine_click_reduces_local_visual_tokens(self):
        p = perception(DESKFORGE_VISION_PROFILE)
        obs = p.capture('Click Settings', include_ui=False, adaptive_quality=True)
        self.assertLessEqual(p.profile.estimate_tokens(obs.frame.width, obs.frame.height), 900)

    def test_adaptive_scan_overlaps_grab(self):
        p = perception()
        grabbed = threading.Event()
        original = p.capturer._grab_fn
        p.capturer._grab_fn = lambda rect: grabbed.set() or original(rect)
        observed = []
        def scan(*_):
            observed.append(grabbed.wait(0.2))
            return ()
        p.scanner.scan.side_effect = scan
        p.capture('Click Settings', adaptive_quality=True)
        self.assertEqual(observed, [True])

    def test_retry_and_form_keep_full_size(self):
        from app.desktop_perception import MISTRAL_VISION_PROFILE
        for profile in (DESKFORGE_VISION_PROFILE, MISTRAL_VISION_PROFILE):
            p = perception(profile)
            for goal, marker in (("Click Settings", (123, 120)), ("Fill this form", None)):
                obs = p.capture(goal, include_ui=False, adaptive_quality=True, retry_marker_norm=marker)
                self.assertEqual((obs.frame.width, obs.frame.height), profile.target_size_for(1920, 1080))

    def test_exact_click_skips_inference_and_keeps_actuator_checks(self):
        from app.cua_loop import CuaRunner, _direct_click
        from cua_protocol import UiNode, StepReceipt
        p = perception(DESKFORGE_VISION_PROFILE)
        btn = UiNode(1, "button", "Settings", (10, 20, 90, 40))
        p.scanner.scan.return_value = (btn,)
        policy = Mock()
        actuator = Mock(last_delta=None)
        actuator.execute.side_effect = lambda a, *args, **kw: StepReceipt(a, "changed")
        runner = CuaRunner(p, actuator, policy, adaptive_quality=True)
        self.assertEqual(runner.run("Click Settings", include_ui=False).status, "done")
        policy.decide.assert_not_called()
        self.assertEqual(actuator.execute.call_args.args[0].target_id, 1)
        p.scanner.scan.return_value = (btn, btn)
        self.assertIsNone(_direct_click(p.capture("Click Settings")))
        p.scanner.scan.return_value = (UiNode(2, "button", "Submit", btn.box),)
        self.assertIsNone(_direct_click(p.capture("Click Submit")))

    def test_invoke_timeout_never_replays_click(self):
        from app.desktop_actuator import DesktopActuator
        from cua_protocol import AgentAction, UiNode
        p = perception()
        p.scanner.scan.return_value = (UiNode(1, "button", "Save", (10, 20, 90, 40)),)
        driver = Mock()
        driver.foreground_hwnd.return_value = 1
        act = DesktopActuator(driver=driver, uia_invoke_fn=lambda *_: (False, "UIA invoke timed out"))
        result = act.execute(AgentAction("click", target_id=1), p.capture("Click Save"), threading.Event())
        self.assertEqual(result.status, "blocked")
        driver.click.assert_not_called()

    def test_changed_focus_aborts_form_input(self):
        from cua_protocol import UiNode
        p = perception()
        p.scanner.scan.return_value = (UiNode(1, "field", "Email", (1, 2, 30, 40), ("focused",)),)
        obs = p.capture("Fill email")
        self.assertTrue(p.form_target_current(obs, None))
        p.scanner.scan.return_value = (UiNode(2, "field", "Name", (1, 2, 30, 40), ("focused",)),)
        self.assertFalse(p.form_target_current(obs, None))
