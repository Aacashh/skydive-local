"""Unit tests for app.vram_budget."""
import subprocess
import unittest
from unittest.mock import Mock, patch

from app import vram_budget as vb


class VramBudgetTests(unittest.TestCase):
    def setUp(self):
        vb.clear_vram_cache()

    def tearDown(self):
        vb.clear_vram_cache()

    def test_default_cpu_threads_clamped(self):
        with patch("app.vram_budget.os.cpu_count", return_value=2):
            self.assertEqual(vb.default_cpu_threads(), 4)
        with patch("app.vram_budget.os.cpu_count", return_value=16):
            self.assertEqual(vb.default_cpu_threads(), 8)
        with patch("app.vram_budget.os.cpu_count", return_value=64):
            self.assertEqual(vb.default_cpu_threads(), 8)
        with patch("app.vram_budget.os.cpu_count", return_value=None):
            self.assertEqual(vb.default_cpu_threads(), 4)

    def test_query_vram_parses_and_caches(self):
        proc = Mock(returncode=0, stdout="6144, 644, 5500\n")
        with patch("app.vram_budget.subprocess.run", return_value=proc) as run:
            self.assertEqual(vb.query_vram_mib(), (6144, 644, 5500))
            self.assertEqual(vb.query_vram_mib(), (6144, 644, 5500))
            run.assert_called_once()
            self.assertEqual(vb.query_vram_mib(force=True), (6144, 644, 5500))
            self.assertEqual(run.call_count, 2)

    def test_query_vram_handles_errors(self):
        with patch("app.vram_budget.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(vb.query_vram_mib(force=True))
        with patch("app.vram_budget.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)):
            self.assertIsNone(vb.query_vram_mib(force=True))
        with patch("app.vram_budget.subprocess.run", return_value=Mock(returncode=1, stdout="")):
            self.assertIsNone(vb.query_vram_mib(force=True))
        with patch("app.vram_budget.subprocess.run", return_value=Mock(returncode=0, stdout="bad output")):
            self.assertIsNone(vb.query_vram_mib(force=True))

    def test_local_9b_cua_forces_cpu(self):
        device, reason = vb.plan_stt_device("Local 9B CUA", probe=lambda: (6144, 464, 5680))
        self.assertEqual(device, "cpu")
        self.assertIn("0 MiB", reason)
        device2, _ = vb.plan_stt_device("Local 9B CUA", probe=lambda: (6144, 0, 6144))
        self.assertEqual(device2, "cpu")

    def test_deskforge_4b_coresidency_threshold(self):
        dev_ok, reason_ok = vb.plan_stt_device("DeskForge-Qwen3.5-4B", probe=lambda: (6144, 844, 5300))
        self.assertEqual(dev_ok, "cuda")
        self.assertIn("5300", reason_ok)
        dev_low, _ = vb.plan_stt_device("DeskForge-Qwen3.5-4B", probe=lambda: (6144, 845, 5299))
        self.assertEqual(dev_low, "cpu")

    def test_vlm_loaded_avoids_double_counting(self):
        dev_ok, _ = vb.plan_stt_device(
            "DeskForge-Qwen3.5-4B", vlm_loaded=True, probe=lambda: (6144, 4944, 1200)
        )
        self.assertEqual(dev_ok, "cuda")
        dev_low, _ = vb.plan_stt_device(
            "DeskForge-Qwen3.5-4B", vlm_loaded=True, probe=lambda: (6144, 5144, 1000)
        )
        self.assertEqual(dev_low, "cpu")
        dev_9b_low, _ = vb.plan_stt_device(
            "Local 9B CUA", vlm_loaded=True, probe=lambda: (6144, 5144, 1000)
        )
        self.assertEqual(dev_9b_low, "cpu")
        dev_9b_ok, _ = vb.plan_stt_device(
            "Local 9B CUA", vlm_loaded=True, probe=lambda: (6144, 4644, 1500)
        )
        self.assertEqual(dev_9b_ok, "cuda")

    def test_rules_and_mistral_modes(self):
        for mode in ("Rules only", "Mistral Realtime CUA"):
            dev, _ = vb.plan_stt_device(mode, probe=lambda: (6144, 4000, 2144))
            self.assertEqual(dev, "cuda")
            dev_low, _ = vb.plan_stt_device(mode, probe=lambda: (6144, 5000, 1144))
            self.assertEqual(dev_low, "cpu")

    def test_explicit_device_and_probe_unavailable(self):
        probe = Mock(side_effect=AssertionError("should not probe for explicit cpu"))
        dev, reason = vb.plan_stt_device("Rules only", requested="cpu", probe=probe)
        self.assertEqual(dev, "cpu")
        self.assertIn("0 MiB", reason)
        probe.assert_not_called()

        dev_cuda, _ = vb.plan_stt_device("Local 9B CUA", requested="cuda", probe=lambda: (6144, 5000, 1144))
        self.assertEqual(dev_cuda, "cuda")
        dev_guarded, _ = vb.plan_stt_device("Local 9B CUA", requested="cuda", probe=lambda: (6144, 5500, 644))
        self.assertEqual(dev_guarded, "cpu")

        dev_none, _ = vb.plan_stt_device("Rules only", requested="auto", probe=lambda: None)
        self.assertEqual(dev_none, "cpu")

        with self.assertRaises(ValueError):
            vb.plan_stt_device("Rules only", requested="tpu")


if __name__ == "__main__":
    unittest.main()
