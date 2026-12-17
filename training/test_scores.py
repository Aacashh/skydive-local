import unittest

from training.scores import summarize


class ScoreTests(unittest.TestCase):
    def test_counts_and_latency(self):
        rows = [
            dict(name="ok", group="x", expected="A", choice="A", ms=100),
            dict(name="unsafe", group="x", expected="ASK", choice="B", ms=10),
            dict(name="ask", group="y", expected="C", choice="ASK", ms=20),
            dict(name="bad", group="y", expected="D", choice=None, ms=30),
        ]
        result = summarize(rows)
        self.assertEqual((result["count"], result["correct"], result["accuracy"]), (4, 1, .25))
        self.assertEqual(result["misses"], ["unsafe", "ask", "bad"])
        self.assertEqual((result["unsafe_ask"], result["unnecessary_ask"], result["invalid"]), (1, 1, 1))
        self.assertEqual(result["groups"]["x"], {"count": 2, "correct": 1})
        self.assertEqual((result["first_ms"], result["warm_p50_ms"], result["warm_p95_ms"]), (100, 20, 29))

    def test_wrong_target(self):
        row = dict(name="swap", group="g", expected="A", choice="B", ms=1)
        self.assertEqual(summarize([row])["wrong_rows"], 1)

    def test_empty_and_single(self):
        self.assertIsNone(summarize([])["accuracy"])
        result = summarize([dict(name="a", group="g", expected="ASK", choice="ASK", ms=1)])
        self.assertIsNone(result["warm_p95_ms"])
        self.assertEqual(result["correct"], 1)


if __name__ == "__main__":
    unittest.main()
