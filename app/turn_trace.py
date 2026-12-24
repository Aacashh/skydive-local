"""Synthetic turn/span tracing with an injected clock and a no-op sink.

Implements the "instrumentation before optimization" span model from
docs/strategy/05-inference.md.  Only synthetic IDs, durations and counts are
recorded — never raw audio, text, document values, titles, tokens, screenshots
or credentials.  The clock and sink are injected so tests run deterministically
with a fake clock and an in-memory sink; the default sink discards every event
(no I/O), and the default clock is time.monotonic.
"""

from contextlib import contextmanager
import itertools
import time

# Named spans of the proposed turn lifecycle.  A single report over these
# distinguishes capture, ASR, provider, scheduling, selection, actuation and
# verification.
SPANS = ("capture", "asr", "provider", "scheduling", "selection",
         "actuation", "verification")

# A span record carries only this synthetic field set.
FIELDS = ("turn_id", "span", "source", "start", "end", "duration", "outcome")


def _noop_sink(event):
    """Default sink: discard every span event (no I/O)."""
    return None


class Turn:
    """One turn, carrying a synthetic turn ID and a source timestamp."""

    def __init__(self, trace, turn_id, source):
        self.trace = trace
        self.id = turn_id
        self.source = source

    def is_current(self):
        """True while this is the trace's latest turn; a superseded turn is stale."""
        return self.trace.current is self

    def begin(self, name, start=None):
        """Open a named span (default start is the injected clock's now)."""
        self.trace._begin(self.id, name, self.trace.clock() if start is None else start)
        return self

    def end(self, name, outcome="ok", end=None):
        """Close a named span and emit its record (default end is now).

        `outcome` records how the span resolved ("ok", "error", "stale",
        "expired", "unknown", ...); unknown/blocked are recorded as outcomes,
        never as zero-duration successes.  Returns the record, or None when no
        matching begin is open (e.g. a readback that never had a dispatch).
        """
        return self.trace._end(self.id, name, self.source,
                               self.trace.clock() if end is None else end, outcome)

    @contextmanager
    def span(self, name, outcome="ok"):
        """Context manager: begin `name`, end it on exit ("error" if it raises)."""
        self.begin(name)
        try:
            yield self
        except Exception:
            self.end(name, outcome="error")
            raise
        else:
            self.end(name, outcome=outcome)


class Trace:
    """Records turn spans against an injected clock, emitting records to a sink."""

    def __init__(self, clock=None, sink=None, id_factory=None):
        self.clock = clock or time.monotonic
        self.sink = sink if sink is not None else _noop_sink
        self._ids = id_factory or itertools.count(1)
        self._open = {}
        self.current = None

    def new_turn_id(self):
        """A synthetic, monotonically increasing turn identifier."""
        return "turn-%d" % next(self._ids)

    def begin_turn(self, turn_id=None, source=None):
        """Begin a turn; returns a Turn carrying the ID and source timestamp."""
        turn = Turn(self, turn_id or self.new_turn_id(),
                    self.clock() if source is None else source)
        self.current = turn
        return turn

    def is_expired(self, source, ttl):
        """True when the age of `source` exceeds `ttl` seconds (queue expiry)."""
        return (self.clock() - source) > ttl

    def _begin(self, turn_id, name, start):
        # A stack per (turn, span) so overlapping same-name spans nest (LIFO).
        self._open.setdefault((turn_id, name), []).append(start)

    def _end(self, turn_id, name, source, end, outcome):
        stack = self._open.get((turn_id, name))
        if not stack:
            return None  # end without a matching begin: nothing to record
        start = stack.pop()
        if not stack:
            del self._open[turn_id, name]
        record = {"turn_id": turn_id, "span": name, "source": source,
                  "start": start, "end": end, "duration": end - start,
                  "outcome": outcome}
        self.sink(record)
        return record


def summarize(records):
    """Aggregate span records into per-span counts/durations (synthetic only).

    Yields the single report that distinguishes capture, ASR, provider,
    scheduling, selection, actuation and verification.
    """
    stats = {}
    for r in records:
        s = stats.setdefault(r["span"], {"count": 0, "total": 0.0, "outcomes": {}})
        s["count"] += 1
        s["total"] += r["duration"]
        s["outcomes"][r["outcome"]] = s["outcomes"].get(r["outcome"], 0) + 1
    for s in stats.values():
        s["mean"] = s["total"] / s["count"] if s["count"] else 0.0
    return stats
