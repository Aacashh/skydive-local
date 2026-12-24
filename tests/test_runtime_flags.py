"""Tests for runtime_flags.py and the backward-compatible flag threading.

No host input, no network, no OS effects: the listen() threading test patches
microphone and capture; the Verifier tests stub _observe and never __enter__.
"""
import inspect
import threading
import unittest
from unittest.mock import Mock, patch

from app.runtime_flags import Flags, RANKER_MODES


class FlagDefaultsTests(unittest.TestCase):
    def test_defaults_are_current_compatible(self):
        flags = Flags.default()
        self.assertEqual(flags.ranker_mode, "off")
        self.assertEqual(flags.endpoint_frames, 16)      # matches listen's current silence=16
        self.assertEqual(flags.vision_fallback, False)   # off
        self.assertEqual(Flags(), flags)                 # dataclass defaults agree

    def test_ranker_modes_are_exactly_the_proposed_set(self):
        self.assertEqual(RANKER_MODES, ("off", "shadow", "fixture"))

    def test_flags_are_frozen(self):
        flags = Flags.default()
        with self.assertRaises(Exception):
            flags.ranker_mode = "shadow"


class FlagValidationTests(unittest.TestCase):
    def test_rejects_invalid_ranker_mode(self):
        for bad in ("live", "", "OFF", None, 1, ["off"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Flags(ranker_mode=bad)

    def test_rejects_non_positive_or_non_int_endpoint_frames(self):
        for bad in (0, -1, -16, 1.5, "16", None, True, False):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Flags(endpoint_frames=bad)

    def test_rejects_non_bool_vision_fallback(self):
        for bad in (0, 1, "false", "true", None, [], 0.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Flags(vision_fallback=bad)

    def test_accepts_all_valid_combinations(self):
        for mode in RANKER_MODES:
            flags = Flags(ranker_mode=mode, endpoint_frames=8, vision_fallback=True)
            self.assertEqual(flags.ranker_mode, mode)
            self.assertEqual(flags.endpoint_frames, 8)
            self.assertTrue(flags.vision_fallback)


class FlagPersistenceTests(unittest.TestCase):
    def test_to_dict_from_dict_round_trip(self):
        for flags in (Flags.default(),
                      Flags(ranker_mode="shadow", endpoint_frames=12, vision_fallback=True),
                      Flags(ranker_mode="fixture", endpoint_frames=24)):
            self.assertEqual(Flags.from_dict(flags.to_dict()), flags)

    def test_to_dict_is_json_safe(self):
        import json
        payload = json.loads(json.dumps(Flags.default().to_dict()))
        self.assertEqual(payload, {"ranker_mode": "off", "endpoint_frames": 16,
                                   "vision_fallback": False})

    def test_from_dict_missing_keys_fall_back_to_defaults(self):
        self.assertEqual(Flags.from_dict({}), Flags.default())
        self.assertEqual(Flags.from_dict({"ranker_mode": "shadow"}),
                         Flags(ranker_mode="shadow"))

    def test_from_dict_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            Flags.from_dict({"ranker_mode": "off", "ranker_mode_typo": "shadow"})

    def test_from_dict_rejects_invalid_values_and_non_mappings(self):
        with self.assertRaises(ValueError):
            Flags.from_dict({"endpoint_frames": 0})
        with self.assertRaises(ValueError):
            Flags.from_dict({"ranker_mode": "live"})
        with self.assertRaises(ValueError):
            Flags.from_dict(["off", 16, False])

    def test_replaced_revalidates(self):
        flags = Flags.default().replaced(ranker_mode="shadow")
        self.assertEqual(flags.ranker_mode, "shadow")
        self.assertEqual(flags.endpoint_frames, 16)
        with self.assertRaises(ValueError):
            Flags.default().replaced(endpoint_frames=0)


class _FakeBlocks:
    """Stand-in for the microphone block stream; capture is patched out."""

    def __init__(self):
        self.closed = False

    def __iter__(self):
        return iter(())

    def close(self):
        self.closed = True


class ListenEndpointFramesTests(unittest.TestCase):
    """endpoint_frames is threaded into listen() with default 16 = current behavior."""

    def _run_listen(self, **kwargs):
        from app import local_voice
        engine = Mock()
        engine.device = "CPU"
        engine.session = Mock()
        stop = threading.Event()
        captured = {}

        def fake_capture(blocks, detect, target, status, stop_flag, silence=24):
            captured["silence"] = silence
            stop.set()          # end the listen loop after one capture call
            return None

        blocks = _FakeBlocks()
        with patch("app.local_voice.microphone", return_value=blocks), \
                patch("app.local_voice.capture", side_effect=fake_capture):
            local_voice.listen(engine, stop, lambda: None, lambda *a: None, **kwargs)
        self.assertTrue(blocks.closed)
        return captured

    def test_signature_default_is_16_and_capture_default_untouched(self):
        from app import local_voice
        self.assertEqual(inspect.signature(local_voice.listen)
                         .parameters["endpoint_frames"].default, 16)
        # capture's own default stays 24; listen has always passed 16 explicitly.
        self.assertEqual(inspect.signature(local_voice.capture)
                         .parameters["silence"].default, 24)

    def test_default_passes_16_to_capture(self):
        self.assertEqual(self._run_listen()["silence"], 16)

    def test_explicit_value_is_passed_through(self):
        self.assertEqual(self._run_listen(endpoint_frames=8)["silence"], 8)
        self.assertEqual(self._run_listen(endpoint_frames=24)["silence"], 24)

    def test_invalid_values_raise_before_any_capture(self):
        from app import local_voice
        engine = Mock()
        engine.device = "CPU"
        engine.session = Mock()
        for bad in (0, -3, 1.5, "16", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                local_voice.listen(engine, threading.Event(), lambda: None,
                                   lambda *a: None, endpoint_frames=bad)


class VisionFallbackFlagTests(unittest.TestCase):
    """vision_fallback gates the proposed fallback recapture; default off = current."""

    def _verifier(self, flag, answers):
        import windows_vision
        verifier = windows_vision.Verifier(threading.Event(), vision_fallback=flag)
        calls = []

        def fake_observe(target, choices, mouse, use_cache=True):
            calls.append(use_cache)
            return answers[min(len(calls) - 1, len(answers) - 1)]

        verifier._observe = fake_observe   # stub the screenshot/model path entirely
        return verifier, calls

    def test_signature_default_off_and_attribute(self):
        import windows_vision
        self.assertEqual(inspect.signature(windows_vision.Verifier.__init__)
                         .parameters["vision_fallback"].default, False)
        self.assertFalse(windows_vision.Verifier(threading.Event()).vision_fallback)
        self.assertTrue(windows_vision.Verifier(threading.Event(),
                                                vision_fallback=True).vision_fallback)
        # Existing positional call style (desktop_operator) still works.
        self.assertFalse(windows_vision.Verifier(threading.Event(), None).vision_fallback)

    def test_default_off_preserves_current_single_read_then_refuse(self):
        verifier, calls = self._verifier(False, [("9", 3)])
        with self.assertRaises(RuntimeError):
            verifier.verify("Save", [("Save", (0, 0, 10, 10))] * 4, Mock())
        self.assertEqual(calls, [True])   # exactly one read, as before the flag existed

    def test_flag_on_recaptures_once_bypassing_cache_then_refuses(self):
        verifier, calls = self._verifier(True, [("9", 3), ("9", 3)])
        with self.assertRaises(RuntimeError):
            verifier.verify("Save", [("Save", (0, 0, 10, 10))] * 4, Mock())
        self.assertEqual(calls, [True, False])   # second read bypasses the cache

    def test_flag_on_fallback_agreement_passes(self):
        verifier, calls = self._verifier(True, [("9", 3), ("3", 3)])
        mouse = Mock()
        verifier.verify("Save", [("Save", (0, 0, 10, 10))] * 4, mouse)
        self.assertEqual(calls, [True, False])
        mouse.check.assert_called()

    def test_flag_on_agreement_on_first_read_does_not_recapture(self):
        verifier, calls = self._verifier(True, [("3", 3)])
        verifier.verify("Save", [("Save", (0, 0, 10, 10))] * 4, Mock())
        self.assertEqual(calls, [True])


if __name__ == "__main__":
    unittest.main()
