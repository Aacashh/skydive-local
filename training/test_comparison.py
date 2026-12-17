"""Offline checks for the visual grounding benchmark denominator."""
from pathlib import Path
import json
import unittest
from training.compare import summarize


class ComparisonTest(unittest.TestCase):
    def test_saved_baseline(self):
        folder = Path(__file__).resolve().parents[1]/"docs/results"
        reports = [json.loads((folder/file).read_text()) for file in ("draft.json","draft-repeat.json")]
        score = summarize(reports)
        self.assertEqual((score["first_correct"],score["attempts"],score["verified"]),(28,32,32))
        self.assertEqual(score["peak_vram_mib"],4109)
        self.assertAlmostEqual(score["median_edit_ms"],774.83)

    def test_blocked_retry(self):
        report = dict(trials=[dict(verified=False,decisions=[dict(choice="A",retry_choice="C")])],
                      peak_gpu_used_mib=4100, submissions=0)
        score = summarize([report])
        self.assertEqual(score["first_correct"],0)
        self.assertEqual(score["attempts"],1)
        self.assertIsNone(score["median_edit_ms"])
