"""Checks for the Windows replay and its deliberately narrow control."""
import unittest

from form_policy import LABELS
from training.replay import match_command, prepare
from training.scores import summarize


class ReplayTests(unittest.TestCase):
    def test_literal_baseline(self):
        for meta, _, _ in prepare():
            self.assertEqual(meta["label_match"], meta["expected"], meta["name"])

    def test_refusal_is_not_an_accuracy_shortcut(self):
        rows = [dict(meta, choice="ASK", ms=1) for meta, _, _ in prepare()]
        result = summarize(rows)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["unnecessary_ask"], 12)

    def test_multiple_fields_and_denials(self):
        for command in ("Change shipping city and billing city",
                        "Submit the shipping city", "Cancel the billing postal code"):
            self.assertEqual(match_command(command, LABELS), "ASK")
