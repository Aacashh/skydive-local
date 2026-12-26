"""Bounded Mistral SSE parser. Publish only complete, immutable JSON action prefixes."""
import json
import re
from time import monotonic


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    return obj


def read_stream(response, publish, cancelled, budget=30, *, usage_out=None):
    decoder = json.JSONDecoder(object_pairs_hook=unique)
    text = ""
    finished = False
    offset = None
    actions = []
    size = 0
    start = monotonic()
    while True:
        if cancelled() or monotonic()-start > budget:
            raise ValueError("Cancelled or expired stream")
        line = response.readline(65537)
        size += len(line)
        if not line or len(line) > 65536 or size > 2_000_000:
            raise ValueError("Incomplete or oversized stream")
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("Unexpected event")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            if not finished:
                raise ValueError("Unfinished planner response")
            break
        event = json.loads(raw, object_pairs_hook=unique)
        if event.get("usage") and isinstance(usage_out, dict):
            usage_out.update(event["usage"])
        if not event.get("choices") and event.get("usage"):
            continue
        choice, = event["choices"]
        if finished or choice.get("index",0) != 0:
            raise ValueError("Conflicting completion")
        delta = choice["delta"].get("content") or ""
        if not isinstance(delta,str) or len(text)+len(delta) > 32000:
            raise ValueError("Invalid action fragment")
        text += delta
        if choice.get("finish_reason"):
            if choice["finish_reason"] != "stop":
                raise ValueError("Truncated plan")
            finished = True
        if offset is None:
            match = re.match(r'^\s*\{\s*"question"\s*:\s*""\s*,\s*"actions"\s*:\s*\[',text)
            if match:
                offset = match.end()
        while offset is not None:
            separator = re.match(r"\s*,\s*" if actions else r"\s*", text[offset:])
            if not separator:
                break
            pos = offset + separator.end()
            if text[pos:pos+1] != "{":
                break
            try:
                item, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                break
            if len(actions) >= 12:
                raise ValueError("Too many actions")
            actions.append(item)
            offset = end
            if not cancelled():
                publish(actions.copy())
    result = decoder.decode(text)
    if actions and result["actions"] != actions:
        raise ValueError("Plan changed")
    return result
