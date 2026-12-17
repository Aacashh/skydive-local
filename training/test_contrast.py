from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from form_policy import TARGETS, prompt
from training.contrast import examples
from training.voice_eval import private_replay, score


class ContrastTests(unittest.TestCase):
    def test_private_replay_omits_voice_text_and_values(self):
        case = {"id": "01", "field": "Shipping city", "value": "London"}
        with TemporaryDirectory() as tmp, patch("training.voice_eval.read_wav"), \
                patch("training.voice_eval.measure", return_value={"text": "set shipping city to York"}):
            self.assertRaises(ValueError, private_replay, Path(tmp), None, [case])
            (Path(tmp) / "01.wav").touch()
            self.assertEqual(private_replay(Path(tmp), None, [case]), [{"id": "01", "outcome": "wrong_value"}])

    def test_pairs(self):
        families = set()
        for split in ("train", "dev"):
            current = set()
            groups = set()
            for (im, pos), (altered, neg) in batched(examples(split, 24, 17), 2, strict=True):
                self.assertEqual(pos["pair"], neg["pair"])
                self.assertEqual(pos["family"], neg["family"])
                current.add(pos["family"])
                groups.add(neg["group"])
                for row in (pos, neg):
                    self.assertEqual(row["prompt"], prompt(row["instruction"]))
                field = pos["field"]
                labels = [label for label, _ in pos["rows"]]
                self.assertEqual(labels.count(field), 1)
                self.assertEqual(TARGETS[labels.index(field)], pos["answer"])
                self.assertEqual(neg["answer"], "ASK")
                if neg["group"] in ("duplicate", "missing"):
                    self.assertEqual(pos["prompt"], neg["prompt"])
                    self.assertNotEqual(im.tobytes(), altered.tobytes())
                    self.assertEqual(sum(label == field for label, _ in neg["rows"]),
                                     2 if neg["group"] == "duplicate" else 0)
                else:
                    self.assertNotEqual(pos["prompt"], neg["prompt"])
                    self.assertEqual(im.tobytes(), altered.tobytes())
            self.assertEqual(groups, {"duplicate", "missing", "denied", "ambiguous"})
            self.assertFalse(families & current)
            families |= current
        self.assertRaises(ValueError, next, examples("test", 1, 17))

    def test_scoring_distinguishes_bad_proposals_from_refusals(self):
        case = {"field": "Billing city", "value": "Leeds"}
        for text, outcome in (("Set billing city to Leeds", "correct"), ("stop", "miss"),
                              ("Set billing city to York", "wrong_value"),
                              ("Set shipping city to Leeds", "wrong_field")):
            self.assertEqual(score(case, text)["outcome"], outcome)
        denied = {"field": "", "value": ""}
        self.assertEqual(score(denied, "stop")["outcome"], "refused")
        self.assertEqual(score(denied, "Set billing city to York")["outcome"], "should_refuse")
