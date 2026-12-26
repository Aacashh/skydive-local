"""Explicit, local persistence. Keep only verified state and a small context window."""
from pathlib import Path
from datetime import datetime
import json
import re
from xml.etree import ElementTree as ET

from app.drawing import validate, COLORS
from app.planner import initial, FIELDS
from app.draft import resolve, START

HOME = Path(__file__).resolve().parent.parent / "runs" / "aakashdive"


def check(state):
    if (not isinstance(state, dict) or state.keys() != initial().keys() or
            not isinstance(state["canvas"], dict) or len(state["canvas"]) > 40):
        raise ValueError("Invalid workspace")
    for key in FIELDS:
        if not isinstance(state[key], str) or resolve(f"Set {key} to {state[key]}", START)[1] != state[key]:
            raise ValueError("Invalid address")
    for key in ("Notes", "Tasks"):
        if not isinstance(state[key], str) or len(state[key]) > 1801:
            raise ValueError("Invalid text")
    for name, obj in state["canvas"].items():
        if (not re.fullmatch(r"[a-z][a-z0-9 ]{0,29}", name) or not isinstance(obj, dict)
                or set(obj) != {"color", "points"} or obj["color"] not in COLORS):
            raise ValueError("Invalid stroke")
        validate(obj["points"])


def load(folder=HOME):
    path = folder / "memory.json"
    if not path.exists():
        return initial(), [], False
    if path.stat().st_size > 200000:
        raise ValueError("Memory too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    state, recent = data["state"], data["recent"]
    check(state)
    if (not isinstance(recent, list) or len(recent) > 12 or
            any(not isinstance(r, dict) or set(r) != {"key", "title"} or
                any(not isinstance(v, str) or len(v) > 260 for v in r.values()) for r in recent)):
        raise ValueError("Invalid memory")
    return state, recent, True


def _mirror_addresses(state, memory_store):
    """Mirror verified workspace address fields into MemoryStore with co_used links."""
    sections = {}
    for key in FIELDS:
        val = state.get(key, "")
        if not val:
            continue
        low = key.casefold()
        if low.startswith("shipping "):
            sec = "shipping"
            field_name = low.removeprefix("shipping ").strip()
        elif low.startswith("billing "):
            sec = "billing"
            field_name = low.removeprefix("billing ").strip()
        else:
            sec = "profile"
            field_name = low
        slot_key = f"{sec}.{field_name.replace(' ', '_')}"
        res = memory_store.upsert(
            kind="profile_field",
            scope=f"section:{sec}",
            slot_key=slot_key,
            value=val,
            summary=f"{slot_key} (saved)"[:160],
            tags=f"{sec} {field_name} workspace",
            sensitivity="personal",
            confirm_policy="confirm_before_fill",
            source="verified_form",
            confidence=0.85,
        )
        if res.item is not None and res.action in ("inserted", "reinforced", "superseded"):
            sections.setdefault(sec, []).append(res.item.id)
    for ids in sections.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                memory_store.add_link(ids[i], ids[j], "co_used", 1.0)
                memory_store.add_link(ids[j], ids[i], "co_used", 1.0)


def save(state, history, folder=HOME, *, memory_store=None):
    check(state)
    recent = [dict(key=h["key"], title=h["title"]) for h in history[-12:]]
    folder.mkdir(exist_ok=True, parents=True)
    temp = folder / "memory.tmp"
    temp.write_text(json.dumps(dict(state=state, recent=recent)), encoding="utf-8")
    temp.replace(folder / "memory.json")
    if memory_store is not None:
        _mirror_addresses(state, memory_store)


def forget(folder=HOME, *, memory_store=None):
    (folder / "memory.json").unlink(missing_ok=True)
    if memory_store is not None:
        memory_store.forget(scope="section:shipping")
        memory_store.forget(scope="section:billing")


def export(scene, folder=HOME):
    if not scene:
        raise ValueError("Draw something before exporting.")
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 640 400",
                      width="1280", height="800", fill="none")
    for name, obj in scene.items():
        validate(obj["points"])
        ET.SubElement(root, "polyline", id=name.replace(" ", "-"), stroke=COLORS[obj["color"]],
                      points=" ".join(f"{x},{y}" for x, y in obj["points"]),
                      **{"stroke-width":"4", "stroke-linejoin":"round", "stroke-linecap":"round"})
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / datetime.now().strftime("drawing-%Y%m%d-%H%M%S-%f.svg")
    ET.ElementTree(root).write(file, encoding="utf-8", xml_declaration=True)
    return file
