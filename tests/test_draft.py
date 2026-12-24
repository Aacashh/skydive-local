import random
import unittest
from itertools import permutations

from app.draft import Draft, START
from form_policy import STEPS, TARGETS
from training.scenarios import cases, VALUES


class DraftTests(unittest.TestCase):
    def test_phase_two(self):
        values = iter("York 02139 Hull 30303 15222 Leeds 53703 Derby Bath 43215 37919 Exeter".split())
        for case in cases():
            rows = tuple((key, VALUES[key]) for key in case.labels)
            draft = Draft(rows)
            with self.subTest(case=case.name):
                if case.expected == "ASK":
                    self.assertRaises(ValueError, draft.preview, case.command)
                    self.assertIsNone(draft.pending)
                else:
                    p = draft.preview(case.command)
                    self.assertEqual(rows, draft.rows)
                    draft.confirm(p)
                    expected = list(rows)
                    expected[TARGETS.index(case.expected)] = (case.field, next(values))
                    self.assertEqual(draft.rows, tuple(expected))
                    self.assertRaises(PermissionError, draft.confirm, p)

    def test_all_orders(self):
        for rows in permutations(START):
            draft = Draft(rows)
            for step in STEPS:
                p = draft.preview(step.words)
                draft.confirm(p)
                self.assertEqual(dict(draft.rows)[step.field], step.value)
            self.assertEqual(dict(draft.rows), dict(zip(dict(START), ("Paris", "Bristol", "75001", "48226"))))

    def test_unsupported(self):
        for text in ("set shipping city to York and submit", "set shipping city to cancel",
                     "correct shipping city from Leeds to York", "set billing postal code to 1234",
                     "set shipping city to York. Submit", "stop", "submit", "", "cancel"):
            draft = Draft()
            p = draft.preview(STEPS[0].words)
            self.assertRaises(ValueError, draft.preview, text)
            self.assertRaises(PermissionError, draft.confirm, p)
            self.assertEqual(draft.rows, START)

    def test_faults(self):
        rng = random.Random(171226)
        for _ in range(1000):
            now = 0
            rows = tuple(rng.sample(START, 4))
            draft = Draft(rows, lambda: now)
            p = draft.preview(rng.choice(STEPS).words)
            fault = rng.randrange(5)
            if fault == 0:
                draft.stop()
                self.assertRaises(PermissionError, draft.preview, STEPS[0].words)
            elif fault == 1:
                draft.cancel()
            elif fault == 2:
                draft.preview(STEPS[0].words)
            elif fault == 3:
                now = rng.uniform(10, 100)
            else:
                rows = draft.rows = rows[::-1]
            self.assertRaises(PermissionError, draft.confirm, p)
            self.assertEqual(draft.rows, rows)
