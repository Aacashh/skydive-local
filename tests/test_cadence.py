import unittest

from tools.cadence_eval import CASES, clips
from training.cadence_policy import trials


class CadenceTest(unittest.TestCase):
    def split(self, script, gaps, speed=155, endpoint=16):
        return [text for text, _, _ in clips(script, gaps, speed, lambda: None, False, endpoint)]

    def test_cutoff(self):
        for speed in (105, 155, 220):
            self.assertEqual(self.split("Open|Notepad", [15], speed), ["Open Notepad"])
            self.assertEqual(self.split("Open|Notepad", [16], speed), ["Open", "Notepad"])
            self.assertEqual(self.split("Open|Notepad", [16], speed, 17), ["Open Notepad"])

    def test_all_words_preserved(self):
        for _, script, gaps, _ in CASES:
            self.assertEqual(" ".join(self.split(script, gaps)), script.replace("|", " "))

    def test_late_cancel_has_no_lookahead(self):
        row = dict(case="late_cancel", events=[dict(text="Close the window"), dict(text="cancel")])
        first, second = list(trials([row]))
        self.assertEqual(first[2].turns, [("Close the window", None)])
        self.assertEqual(second[2].turns, [("cancel", None)])
        self.assertEqual(first[2].expert(), 9)
