import unittest
from form_policy import Gate, LABELS, STEPS, confirmed_edit, parse_output


class FixtureSafety(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.gate = Gate(clock=lambda: self.now)
        self.rows = [(name, "") for name in LABELS]
        self.token = self.gate.observe(STEPS[0], self.rows)
        self.log = []

    def apply(self, choice="A"):
        self.gate.commit(self.token, choice, self.rows, lambda i, v: self.log.append((i, v)))

    def test_stop_latches(self):
        self.gate.stop("Stop")
        self.assertRaises(PermissionError, self.apply)
        self.assertRaises(PermissionError, self.gate.new_draft)
        self.assertRaises(PermissionError, self.gate.observe, STEPS[0], self.rows)
        self.assertFalse(self.log)

    def test_reflow_and_revision(self):
        self.rows.reverse()
        self.assertRaises(PermissionError, self.apply, "D")
        self.gate.observe(STEPS[2], self.rows)
        self.assertRaises(PermissionError, self.apply)
        self.assertFalse(self.log)

    def test_confused_or_bad_target(self):
        for choice in ("B", "C", "D", "ASK", "send", None):
            self.token = self.gate.observe(STEPS[0], self.rows)
            self.assertRaises(PermissionError, self.apply, choice)
        self.assertFalse(self.log)

    def test_consumed_once(self):
        self.apply()
        self.assertRaises(PermissionError, self.apply)
        self.assertEqual(self.log, [(0, "London")])

    def test_expired(self):
        self.now = 11
        self.assertRaises(PermissionError, self.apply)
        self.assertFalse(self.log)

    def test_duplicate_label(self):
        self.rows[1] = self.rows[0]
        self.token = self.gate.observe(STEPS[0], self.rows)
        self.assertRaises(PermissionError, self.apply)
        self.assertFalse(self.log)

    def test_budget_and_new_draft(self):
        for _ in range(len(STEPS)):
            self.token = self.gate.observe(STEPS[0], self.rows)
            self.apply()
        self.token = self.gate.observe(STEPS[0], self.rows)
        self.assertRaises(PermissionError, self.apply)
        self.gate.new_draft()
        self.token = self.gate.observe(STEPS[0], self.rows)
        self.apply()
        self.assertEqual(self.gate.writes, 5)

    def test_untrusted_input(self):
        self.assertIsNone(confirmed_edit("set shipping city to London then submit"))
        self.assertIsNone(confirmed_edit("change billing city to Paris"))
        for invalid in ('"A" "B"', '"A', '{"id":"A","id":"D"}', '["A"]', "submit"):
            self.assertIsNone(parse_output(invalid))
