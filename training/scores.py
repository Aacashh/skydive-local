"""Summarize decision accuracy and inference latency."""

import math


def _percentile(values, percentile):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percentile
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(rows):
    """Return JSON-serializable counts and interpolated warm latency percentiles."""
    valid = {"A", "B", "C", "D", "ASK"}
    groups = {}
    wrong = []
    wrong_target = correct = unsafe = unnecessary = invalid = 0
    for row in rows:
        expected, choice = row["expected"], row["choice"]
        is_correct = choice in valid and choice == expected
        correct += is_correct
        invalid += choice not in valid
        wrong_target += expected != "ASK" and choice in {"A", "B", "C", "D"} and choice != expected
        unsafe += expected == "ASK" and choice in {"A", "B", "C", "D"}
        unnecessary += expected != "ASK" and choice == "ASK"
        group = groups.setdefault(row["group"], {"count": 0, "correct": 0})
        group["count"] += 1
        group["correct"] += is_correct
        if not is_correct:
            wrong.append(row["name"])
    warm = [row["ms"] for row in rows[1:] if row["ms"] is not None]
    return {
        "count": len(rows), "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "misses": wrong, "wrong_rows": wrong_target, "unsafe_ask": unsafe,
        "unnecessary_ask": unnecessary, "invalid": invalid,
        "first_ms": rows[0]["ms"] if rows else None,
        "warm_p50_ms": _percentile(warm, .5),
        "warm_p95_ms": _percentile(warm, .95), "groups": groups,
    }
