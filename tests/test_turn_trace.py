"""Deterministic tests for turn_trace.py with a fake clock and in-memory sink.

No real I/O and no host input: the clock and sink are injected.
"""

import unittest

from app.turn_trace import FIELDS, SPANS, Trace, summarize


class FakeClock:
    """A manually advanced monotonic clock (seconds)."""

    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += dt
        return self.now


class TurnTraceTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.records = []
        self.trace = Trace(clock=self.clock, sink=self.records.append)

    def test_turn_carries_synthetic_id_and_source_timestamp(self):
        turn = self.trace.begin_turn(turn_id="turn-x", source=123.0)
        self.assertEqual(turn.id, "turn-x")
        self.assertEqual(turn.source, 123.0)
        turn.begin("capture")
        turn.end("capture")
        self.assertEqual(self.records[-1]["source"], 123.0)
        self.assertEqual(self.records[-1]["turn_id"], "turn-x")

    def test_generated_turn_ids_are_synthetic_and_unique(self):
        a = self.trace.begin_turn()
        b = self.trace.begin_turn()
        self.assertNotEqual(a.id, b.id)
        self.assertTrue(a.id.startswith("turn-"))

    def test_overlapping_spans_with_fake_clock(self):
        turn = self.trace.begin_turn(source=0.0)
        turn.begin("capture")            # t=0
        self.clock.advance(5)
        turn.begin("asr")                # t=5, while capture is still open
        self.clock.advance(3)            # t=8
        turn.end("capture")              # duration 8
        self.clock.advance(2)            # t=10
        turn.end("asr")                  # duration 5
        by_span = {r["span"]: r for r in self.records}
        self.assertEqual(by_span["capture"]["duration"], 8.0)
        self.assertEqual(by_span["asr"]["duration"], 5.0)
        self.assertEqual(by_span["capture"]["turn_id"], turn.id)
        self.assertEqual(by_span["asr"]["turn_id"], turn.id)
        # The two spans genuinely overlap in time.
        self.assertLess(by_span["asr"]["start"], by_span["capture"]["end"])
        self.assertLess(by_span["capture"]["start"], by_span["asr"]["end"])

    def test_nested_same_name_spans_close_lifo(self):
        turn = self.trace.begin_turn(source=0.0)
        turn.begin("provider")           # t=0
        self.clock.advance(2)
        turn.begin("provider")           # t=2
        self.clock.advance(3)            # t=5
        turn.end("provider")             # closes the t=2 span -> 3
        self.clock.advance(1)            # t=6
        turn.end("provider")             # closes the t=0 span -> 6
        self.assertEqual([r["duration"] for r in self.records], [3.0, 6.0])

    def test_stale_result_delivery(self):
        stale = self.trace.begin_turn(source=0.0)
        stale.begin("provider")
        self.clock.advance(1)
        current = self.trace.begin_turn(source=1.0)   # supersedes the first turn
        self.assertFalse(stale.is_current())
        self.assertTrue(current.is_current())
        self.clock.advance(1)
        stale.end("provider", outcome="stale")        # late result for the old turn
        record = self.records[-1]
        self.assertEqual(record["turn_id"], stale.id)
        self.assertNotEqual(record["turn_id"], current.id)
        self.assertEqual(record["outcome"], "stale")

    def test_queue_expiry(self):
        turn = self.trace.begin_turn(source=0.0)
        turn.begin("scheduling")
        self.clock.now = 10
        self.assertFalse(self.trace.is_expired(turn.source, 15))
        self.clock.now = 20
        self.assertTrue(self.trace.is_expired(turn.source, 15))
        turn.end("scheduling", outcome="expired")
        record = self.records[-1]
        self.assertEqual(record["outcome"], "expired")
        self.assertEqual(record["duration"], 20.0)

    def test_missing_readback_is_unknown_not_zero_duration_success(self):
        turn = self.trace.begin_turn(source=0.0)
        turn.begin("verification")
        self.clock.advance(4)            # waited, but no readback ever arrived
        turn.end("verification", outcome="unknown")
        record = self.records[-1]
        self.assertEqual(record["outcome"], "unknown")
        self.assertGreater(record["duration"], 0)
        # Ending a span that was never begun records nothing.
        before = len(self.records)
        self.assertIsNone(turn.end("actuation"))
        self.assertEqual(len(self.records), before)

    def test_span_records_error_outcome_on_exception(self):
        turn = self.trace.begin_turn(source=0.0)
        with self.assertRaises(RuntimeError):
            with turn.span("actuation"):
                self.clock.advance(1)
                raise RuntimeError("boom")
        self.assertEqual(self.records[-1]["outcome"], "error")
        self.assertEqual(self.records[-1]["duration"], 1.0)

    def test_default_sink_is_noop_and_default_clock_is_monotonic(self):
        trace = Trace()                  # no sink, no clock injected
        turn = trace.begin_turn()
        with turn.span("capture"):
            pass
        turn.begin("asr")
        turn.end("asr")
        # Nothing raised and nothing was emitted anywhere.

    def test_records_carry_only_synthetic_fields(self):
        turn = self.trace.begin_turn(source=0.0)
        with turn.span("capture"):
            self.clock.advance(2)
        record = self.records[-1]
        self.assertEqual(set(record), set(FIELDS))
        self.assertIsInstance(record["duration"], float)
        self.assertIsInstance(record["turn_id"], str)

    def test_summarize_distinguishes_all_seven_spans(self):
        turn = self.trace.begin_turn(source=0.0)
        for name in SPANS:
            turn.begin(name)
            self.clock.advance(1)
            turn.end(name)
        self.assertEqual(len(SPANS), 7)
        stats = summarize(self.records)
        self.assertEqual(set(stats), set(SPANS))
        for name in SPANS:
            self.assertEqual(stats[name]["count"], 1)
            self.assertEqual(stats[name]["mean"], 1.0)
            self.assertEqual(stats[name]["outcomes"], {"ok": 1})

    def test_summarize_separates_outcomes(self):
        turn = self.trace.begin_turn(source=0.0)
        turn.begin("verification")
        self.clock.advance(1)
        turn.end("verification", outcome="ok")
        turn.begin("verification")
        self.clock.advance(2)
        turn.end("verification", outcome="unknown")
        stats = summarize(self.records)["verification"]
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["outcomes"], {"ok": 1, "unknown": 1})

    def test_hook_patterns_explicit_start_end_and_source_mutation(self):
        # The exact call patterns the runtime hooks rely on.
        turn = self.trace.begin_turn(source=100.0)
        # desktop_operator.next_turn: scheduling span with explicit start (clip
        # source timestamp) and end (now), expiry recorded as an outcome.
        self.clock.now = 130.0
        turn.begin("scheduling", start=100.0)
        turn.end("scheduling", outcome="expired", end=130.0)
        record = self.records[-1]
        self.assertEqual(record["start"], 100.0)
        self.assertEqual(record["end"], 130.0)
        self.assertEqual(record["duration"], 30.0)
        self.assertEqual(record["outcome"], "expired")
        self.assertEqual(record["source"], 100.0)
        # local_voice.listen: the source timestamp is updated to the clip commit
        # time mid-turn, and later spans carry the updated source.
        turn.source = 130.0
        turn.begin("asr")
        self.clock.advance(2)
        turn.end("asr")
        self.assertEqual(self.records[-1]["source"], 130.0)
        self.assertEqual(self.records[-1]["duration"], 2.0)

    def test_hook_pattern_span_context_manager_carries_turn(self):
        # native_plan/windows_direct wrap work in `with turn.span(name):`.
        turn = self.trace.begin_turn(source=7.0)
        with turn.span("provider"):
            self.clock.advance(3)
        with turn.span("selection"):
            self.clock.advance(1)
        self.assertEqual([r["span"] for r in self.records], ["provider", "selection"])
        self.assertTrue(all(r["turn_id"] == turn.id for r in self.records))
        self.assertTrue(all(r["source"] == 7.0 for r in self.records))


if __name__ == "__main__":
    unittest.main()
