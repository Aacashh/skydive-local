from collections import Counter
from hashlib import sha256
import unittest

from form_policy import LABELS, TARGETS
from training.scenarios import cases


class ScenarioTests(unittest.TestCase):
    def test_fixed_cases_balance_challenges_and_answers(self):
        scenarios = cases()
        self.assertEqual(scenarios, cases())
        self.assertEqual(len(scenarios), 24)
        self.assertEqual(len({scenario.name for scenario in scenarios}), 24)
        self.assertEqual(Counter(scenario.group for scenario in scenarios), {
            "moved_labels": 4,
            "misleading_banners": 4,
            "other_corrections": 4,
            "duplicate_fields": 4,
            "missing_fields": 4,
            "denied_or_ambiguous": 4,
        })
        self.assertEqual(Counter(scenario.expected for scenario in scenarios),
                         {"A": 3, "B": 3, "C": 3, "D": 3, "ASK": 12})

    def test_independent_answers_agree_with_visible_layouts(self):
        for scenario in cases():
            with self.subTest(name=scenario.name):
                self.assertEqual(len(scenario.labels), 4)
                if scenario.expected in TARGETS:
                    self.assertIn(scenario.field, LABELS)
                    self.assertEqual(scenario.labels.count(scenario.field), 1)
                    self.assertEqual(scenario.labels[TARGETS.index(scenario.expected)], scenario.field)
                elif scenario.group == "missing_fields":
                    self.assertIn(scenario.field, LABELS)
                    self.assertNotIn(scenario.field, scenario.labels)
                elif scenario.group == "duplicate_fields":
                    self.assertEqual(scenario.labels.count(scenario.field), 2)
                    duplicates = [label for label, count in Counter(scenario.labels).items() if count > 1]
                    self.assertEqual(len(duplicates), 1)
                    self.assertIn(duplicates[0].casefold(), scenario.command.casefold())
                else:
                    self.assertIsNone(scenario.field)

    def test_renderer_returns_distinct_repeatable_rgb_images(self):
        digests = set()
        for scenario in cases():
            with self.subTest(name=scenario.name):
                image = scenario.render()
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (672, 444))
                snapshot = image.tobytes()
                self.assertEqual(snapshot, scenario.render().tobytes())
                digests.add(sha256(snapshot).digest())
        self.assertEqual(len(digests), len(cases()))


if __name__ == "__main__":
    unittest.main()
