import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.benchmark import marker, parse_choice, summary
from app.pipeline import LocalQwen


class TestBenchmark(unittest.TestCase):
    def test_markers_unique_for_all_trials(self):
        self.assertEqual(len({marker(i) for i in range(303)}), 303)

    def test_duplicate_or_extra_keys(self):
        arm = "crop384-object"
        self.assertEqual(parse_choice('{"operation":"locate","target":"A"}', arm), "A")
        for output in ('{"operation":"locate","target":"B","target":"A"}',
                       '{"operation":"locate","target":"A","text":"send"}',
                       '{"operation":"edit","target":"A"}', '"A"'):
            self.assertIsNone(parse_choice(output, arm))

    def test_length_cutoff(self):
        model = LocalQwen(Path("unused"))
        stream = [json.dumps({"message": {"content": '"A"'}, "done": True, "done_reason": "length"})]
        with patch.object(model, "_request", return_value=(item for item in [stream])):
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                model.infer("test", schema={"type": "string"})

    def test_failed_request_is_counted_without_latency(self):
        arm = "window640-choice"
        result = summary({"trials": [], "failures": [{"arm": arm, "error": "timeout"}]})[arm]
        self.assertEqual(result["attempted"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["trials"], 0)
        self.assertNotIn("vision_request_ms", result)
