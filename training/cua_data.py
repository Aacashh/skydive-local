"""1:1 `cua_protocol.py` RIL v1 multimodal dataset builder for Qwen3.5-9B.

Combines:
1. Real desktop grounding data already on disk (`training/generated/groundcua/` across
   15 real desktop apps, strictly partitioned by app lineage across train/dev/transfer,
   plus optional `assets/deskforge-train.tar` into train only), including 20% negative /
   missing / duplicate controls labeled with `«ask!"..."»`.
2. Multi-step verifiable trajectories across all 6 desktop task families from
   `training/cua_env.py` (Forms, Browser/YouTube, WhatsApp messaging, Calc/Notepad/Paint,
   conversational lists, recovery/wait/takeover/abstention, and RIL `>` chaining).

Augmentations & invariants:
- 50/50 multi-scale rendering at `960x544` and `640x384` (patch-16 aligned, JPEG Q80).
- 30% UIA dropout (`include_ui=False`, pure pixel grounding) + 15% UIA truncation/corruption.
- Realistic ASR noise calibrated to `runs/human-eval/summary.csv` (homophones, fillers,
  dropped articles, split phrases).
- 100% of target RIL strings validated via `cua_protocol.parse_ril()`.
- Strict lineage-disjoint `train` / `dev` / `transfer` splits with zero leakage.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import re
import tarfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cua_protocol import (
    AgentAction,
    AgentObservation,
    RIL_SYSTEM_PROMPT,
    ScreenFrame,
    UiNode,
    format_observation_text,
    format_ril,
    parse_ril,
)
from training.cua_env import CuaEpisodeEnv, FAMILIES, RESOLUTIONS
from training.deskforge_protocol import (
    DESKFORGE_SYSTEM_PROMPT,
    deskforge_oracle_step,
    fmt_click,
    fmt_norm_click,
    format_deskforge_prompt,
    parse_deskforge_action,
    prepare_deskforge_env,
    step_env_deskforge,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_GROUNDCUA = HERE / "generated" / "groundcua"
DEFAULT_DESKFORGE = ROOT / "assets" / "deskforge-train.tar"
DEFAULT_OUT = HERE / "generated" / "cua9b_dataset_v2"
DEFAULT_DESKFORGE_OUT = HERE / "generated" / "deskforge_stop_v1"

# Strict app-lineage split for GroundCUA (zero app overlap across train/dev/transfer).
GROUNDCUA_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": (
        "7-Zip",
        "Audacity",
        "Blender",
        "GIMP",
        "Geany",
        "Gnumeric",
        "Inkscape",
        "KDevelop",
        "LibreOffice Calc",
        "LibreOffice Writer",
    ),
    "dev": ("Arduino IDE", "Krita"),
    "transfer": ("Darktable", "FreeCAD", "Gedit"),
}

# Realistic ASR substitutions observed in runs/human-eval/summary.csv & live logs.
ASR_SUBSTITUTIONS: Tuple[Tuple[str, str], ...] = (
    (r"\bWhatsApp\b", "what's up"),
    (r"\bchat\b", "chart"),
    (r"\bnote\b", "node"),
    (r"\bscroll\b", "stroll"),
    (r"\bNotepad\b", "note pad"),
    (r"\bYouTube\b", "you tube"),
)
ASR_FILLERS: Tuple[str, ...] = ("um ", "uh ", "hey ", "please ", "can you ", "go ahead and ")


def corrupt_asr_utterance(text: str, rng: random.Random, prob: float = 0.25) -> str:
    """Apply realistic speech-recognition perturbations while preserving semantic intent."""
    if rng.random() >= prob:
        return text
    out = text
    kind = rng.randrange(4)
    if kind == 0:
        out = rng.choice(ASR_FILLERS) + out[0].lower() + out[1:]
    elif kind == 1:
        for pat, repl in ASR_SUBSTITUTIONS:
            if re.search(pat, out, re.I):
                out = re.sub(pat, repl, out, count=1, flags=re.I)
                break
        else:
            out = "please " + out
    elif kind == 2:
        out = re.sub(r"\b(the|a|an)\s+", "", out, count=1, flags=re.I)
    else:
        out = out.lower().rstrip(".")
    return out.strip()


def apply_uia_dropout_and_corruption(
    nodes: Tuple[UiNode, ...],
    rng: random.Random,
    *,
    dropout_rate: float = 0.30,
    corrupt_rate: float = 0.15,
) -> Tuple[Tuple[UiNode, ...], bool, str]:
    """Apply 30% UIA dropout or 15% partial truncation/corruption.

    Returns `(effective_nodes, include_ui, uia_mode)`.
    """
    r = rng.random()
    if r < dropout_rate:
        return (), False, "dropped"
    if r < dropout_rate + corrupt_rate and len(nodes) > 1:
        keep_n = max(1, len(nodes) // 2)
        subset = list(nodes)
        rng.shuffle(subset)
        subset = subset[:keep_n]
        reindexed = []
        for idx, n in enumerate(subset, 1):
            # Mild jitter/truncation simulating noisy Electron/Web UIA trees.
            name = n.name[: max(4, len(n.name) - 3)] if len(n.name) > 8 and rng.random() < 0.5 else n.name
            reindexed.append(replace(n, id=idx, name=name))
        return tuple(reindexed), True, "corrupted"
    return nodes, True, "full"


def _resize_jpeg(img: Any, target_res: Tuple[int, int]) -> bytes:
    resized = img.convert("RGB").resize(target_res)
    buf = BytesIO()
    resized.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _norm_box(bbox: Sequence[float], orig_w: int, orig_h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    nx1 = max(0, min(1000, round(x1 * 1000.0 / max(1, orig_w))))
    ny1 = max(0, min(1000, round(y1 * 1000.0 / max(1, orig_h))))
    nx2 = max(nx1, min(1000, round(x2 * 1000.0 / max(1, orig_w))))
    ny2 = max(ny1, min(1000, round(y2 * 1000.0 / max(1, orig_h))))
    return (int(nx1), int(ny1), int(nx2), int(ny2))


def ingest_groundcua(
    groundcua_dir: Path,
    img_dir: Path,
    rng: random.Random,
    *,
    max_per_split: Dict[str, int],
) -> Dict[str, List[Dict[str, Any]]]:
    """Convert real GroundCUA desktop screenshots & bboxes into RIL v1 grounding examples."""
    from PIL import Image

    records: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "transfer": []}
    if not groundcua_dir.is_dir():
        return records

    for split, apps in GROUNDCUA_SPLITS.items():
        budget = max_per_split.get(split, 0)
        if budget <= 0:
            continue
        collected = 0
        app_list = [groundcua_dir / app for app in apps if (groundcua_dir / app).is_dir()]
        if not app_list:
            continue
        per_app_cap = max(1, (budget + len(app_list) - 1) // len(app_list))
        screen_idx = 0
        for app_dir in app_list:
            app_name = app_dir.name
            json_files = sorted(app_dir.glob("*.json"))
            rng.shuffle(json_files)
            app_count = 0
            for jf in json_files:
                if app_count >= per_app_cap or collected >= budget:
                    break
                png_path = jf.with_suffix(".png")
                if not png_path.is_file():
                    continue
                try:
                    items = json.loads(jf.read_text(encoding="utf8"))
                except (OSError, json.JSONDecodeError):
                    continue
                valid_elems = [
                    it for it in items
                    if isinstance(it, dict)
                    and isinstance(it.get("bbox"), list)
                    and len(it["bbox"]) == 4
                    and isinstance(it.get("text"), str)
                    and 2 <= len(it["text"].strip()) <= 56
                ]
                if len(valid_elems) < 2:
                    continue
                with Image.open(png_path) as im:
                    orig_w, orig_h = im.size
                    if orig_w < 100 or orig_h < 100:
                        continue
                    res = RESOLUTIONS[screen_idx % len(RESOLUTIONS)]
                    screen_idx += 1
                    jpeg_bytes = _resize_jpeg(im, res)

                img_hash = sha256(jpeg_bytes).hexdigest()[:16]
                rel_img = f"images/gc_{split}_{img_hash}_{res[0]}x{res[1]}.jpg"
                out_img = img_dir.parent / rel_img
                if not out_img.exists():
                    out_img.write_bytes(jpeg_bytes)

                # Build top-<=20 UIA nodes for this screenshot
                sampled_pool = valid_elems[:20] if len(valid_elems) <= 20 else rng.sample(valid_elems, 20)
                nodes_all: List[UiNode] = []
                for idx, el in enumerate(sampled_pool, 1):
                    box = _norm_box(el["bbox"], orig_w, orig_h)
                    role = "button" if "button" in str(el.get("category", "")).lower() else "control"
                    nodes_all.append(UiNode(id=idx, role=role, name=el["text"].strip(), box=box))

                # Reuse each resized JPEG across up to 8 elements (80% positive, 20% negative/missing)
                # so the dataset packs thousands of grounding rows with compact total image storage.
                for _ in range(min(8, len(nodes_all))):
                    if app_count >= per_app_cap or collected >= budget:
                        break
                    is_negative = rng.random() < 0.20
                    if is_negative:
                        missing_label = rng.choice(["Export PDF", "Cloud Sync", "Billing Settings", "Delete Workspace"])
                        if any(n.name.lower() == missing_label.lower() for n in nodes_all):
                            missing_label = "Preferences Portal"
                        goal = corrupt_asr_utterance(f"Click {missing_label} in {app_name}", rng, prob=0.20)
                        target_ril = format_ril([AgentAction(op="ask", text=f"'{missing_label}' is not visible. Where should I look?")])
                        gt_box = None
                        eff_nodes, include_ui, uia_mode = apply_uia_dropout_and_corruption(tuple(nodes_all), rng)
                    else:
                        target_node = rng.choice(nodes_all)
                        cx, cy = target_node.center
                        gt_box = list(target_node.box)
                        verb = rng.choice(("Click", "Open", "Select", "Press"))
                        goal = corrupt_asr_utterance(f"{verb} {target_node.name} in {app_name}", rng, prob=0.25)
                        eff_nodes, include_ui, uia_mode = apply_uia_dropout_and_corruption(tuple(nodes_all), rng)
                        matched_eff = next((n for n in eff_nodes if n.box == target_node.box), None)
                        if include_ui and matched_eff is not None and rng.random() < 0.45:
                            target_ril = format_ril([AgentAction(op="click", target_id=matched_eff.id)])
                        else:
                            target_ril = format_ril([AgentAction(op="click", x=cx, y=cy)])

                    # Strict RIL parse validation
                    parse_ril(target_ril)
                    obs = AgentObservation(
                        turn_id=f"gc-{split}-{collected}",
                        epoch=1,
                        step=1,
                        max_steps=8,
                        goal=goal,
                        app_exe=f"{app_name.lower().replace(' ', '')}.exe",
                        window_title=app_name,
                        cursor_norm=(rng.randint(50, 950), rng.randint(50, 950)),
                        nodes=eff_nodes,
                        delta_pct=100.0,
                    )
                    records[split].append({
                        "id": f"gc-{split}-{collected:05d}",
                        "source": "groundcua",
                        "lineage": f"groundcua:{app_name}",
                        "family": "grounding",
                        "split": split,
                        "resolution": list(res),
                        "uia_mode": uia_mode,
                        "image": rel_img,
                        "system": RIL_SYSTEM_PROMPT,
                        "prompt": format_observation_text(obs, include_ui=include_ui),
                        "target_ril": target_ril,
                        "gt_box": gt_box,
                    })
                    app_count += 1
                    collected += 1
    return records


def ingest_deskforge_tar(
    tar_path: Path,
    img_dir: Path,
    rng: random.Random,
    *,
    max_examples: int = 80,
) -> List[Dict[str, Any]]:
    """Safely extract click-grounding records from local `assets/deskforge-train.tar` into train split only."""
    from PIL import Image

    out: List[Dict[str, Any]] = []
    if max_examples <= 0 or not tar_path.is_file():
        return out
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            pending: Dict[str, Dict[str, bytes]] = {}
            for member in tf:
                if len(out) >= max_examples:
                    break
                if not member.isfile():
                    continue
                matched_suffix = None
                for suffix in (".before.png", ".instruction.txt", ".transition.json"):
                    if member.name.endswith(suffix):
                        matched_suffix = suffix
                        break
                if matched_suffix is None:
                    continue
                prefix = member.name[: -len(matched_suffix)]
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                bucket = pending.setdefault(prefix, {})
                bucket[matched_suffix] = fh.read()
                if ".before.png" not in bucket or ".transition.json" not in bucket:
                    continue
                parts = pending.pop(prefix)
                try:
                    trans = json.loads(parts[".transition.json"].decode("utf8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                # Extract click coordinates defensively across DeskForge transition schema variants.
                coords = None
                act = trans.get("action") if isinstance(trans.get("action"), dict) else {}
                if isinstance(act.get("point_px"), (list, tuple)) and len(act["point_px"]) == 2:
                    coords = (float(act["point_px"][0]), float(act["point_px"][1]))
                if coords is None:
                    for key in ("click", "point", "coordinates", "position"):
                        val = trans.get(key)
                        if isinstance(val, (list, tuple)) and len(val) == 2:
                            coords = (float(val[0]), float(val[1]))
                            break
                if coords is None and "x" in trans and "y" in trans:
                    coords = (float(trans["x"]), float(trans["y"]))
                if coords is None and "x" in act and "y" in act:
                    coords = (float(act["x"]), float(act["y"]))
                if coords is None:
                    continue

                instr = parts.get(".instruction.txt", b"").decode("utf8", errors="replace").strip()
                if not instr:
                    ins_obj = trans.get("instruction")
                    if isinstance(ins_obj, dict):
                        instr = str(ins_obj.get("text") or "").strip()
                    else:
                        instr = str(ins_obj or "Click the highlighted desktop target").strip()
                if len(instr) < 4:
                    continue

                try:
                    with Image.open(BytesIO(parts[".before.png"])) as im:
                        orig_w, orig_h = im.size
                        res = RESOLUTIONS[len(out) % len(RESOLUTIONS)]
                        jpeg_bytes = _resize_jpeg(im, res)
                except OSError:
                    continue

                cx, cy = coords
                nx = round(cx * 1000.0) if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 else round(cx * 1000.0 / max(1, orig_w))
                ny = round(cy * 1000.0) if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 else round(cy * 1000.0 / max(1, orig_h))
                nx = max(0, min(1000, int(nx)))
                ny = max(0, min(1000, int(ny)))
                target_ril = format_ril([AgentAction(op="click", x=nx, y=ny)])
                parse_ril(target_ril)

                img_hash = sha256(jpeg_bytes).hexdigest()[:16]
                rel_img = f"images/df_train_{img_hash}_{res[0]}x{res[1]}.jpg"
                out_img = img_dir.parent / rel_img
                if not out_img.exists():
                    out_img.write_bytes(jpeg_bytes)

                obs = AgentObservation(
                    turn_id=f"df-train-{len(out)}",
                    epoch=1,
                    step=1,
                    max_steps=8,
                    goal=corrupt_asr_utterance(instr[:200], rng, prob=0.20),
                    app_exe="desktop.exe",
                    window_title="Desktop",
                    cursor_norm=(rng.randint(50, 950), rng.randint(50, 950)),
                    nodes=(),
                    delta_pct=100.0,
                )
                out.append({
                    "id": f"df-train-{len(out):05d}",
                    "source": "deskforge",
                    "lineage": "deskforge:train",
                    "family": "grounding",
                    "split": "train",
                    "resolution": list(res),
                    "uia_mode": "dropped",
                    "image": rel_img,
                    "system": RIL_SYSTEM_PROMPT,
                    "prompt": format_observation_text(obs, include_ui=False),
                    "target_ril": target_ril,
                    "gt_box": [max(0, nx - 20), max(0, ny - 20), min(1000, nx + 20), min(1000, ny + 20)],
                })
    except (OSError, tarfile.TarError):
        return out
    return out


def synthesize_env_trajectories(
    split: str,
    episodes_per_family: int,
    img_dir: Path,
    rng: random.Random,
    *,
    backend: str = "sim",
    seed_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Roll out oracle trajectories across all 6 desktop families and save step-level SFT rows."""
    rows: List[Dict[str, Any]] = []
    for fam_idx, fam in enumerate(FAMILIES):
        for ep in range(episodes_per_family):
            seed = seed_offset + fam_idx * 10_000 + ep
            res = RESOLUTIONS[(fam_idx + ep) % len(RESOLUTIONS)]
            env = CuaEpisodeEnv(split=split, family=fam, seed=seed, resolution=res, backend=backend)
            try:
                while not env.done:
                    obs = env.observe()
                    target_ril = env.oracle_ril(obs)
                    actions = parse_ril(target_ril)

                    # Apply UIA dropout / corruption safely: if an @id target was dropped,
                    # convert that click to exact normalized coordinates so supervision stays 100% consistent!
                    eff_nodes, include_ui, uia_mode = apply_uia_dropout_and_corruption(obs.nodes, rng)
                    eff_by_box = {n.box: n for n in eff_nodes}
                    orig_by_id = {n.id: n for n in obs.nodes}
                    rewritten: List[AgentAction] = []
                    for act in actions:
                        if act.op in ("click", "double", "right") and act.target_id is not None:
                            orig_n = orig_by_id.get(act.target_id)
                            if orig_n is not None:
                                if include_ui and orig_n.box in eff_by_box:
                                    rewritten.append(replace(act, target_id=eff_by_box[orig_n.box].id))
                                else:
                                    cx, cy = orig_n.center
                                    rewritten.append(replace(act, target_id=None, x=cx, y=cy))
                            else:
                                rewritten.append(act)
                        else:
                            rewritten.append(act)
                    final_ril = format_ril(rewritten)
                    parse_ril(final_ril)

                    # Save JPEG image
                    jpeg_bytes = base64.b64decode(obs.frame.jpeg_b64)
                    img_hash = sha256(jpeg_bytes).hexdigest()[:16]
                    rel_img = f"images/env_{split}_{fam}_{img_hash}_{res[0]}x{res[1]}.jpg"
                    out_img = img_dir.parent / rel_img
                    if not out_img.exists():
                        out_img.write_bytes(jpeg_bytes)

                    noisy_goal = corrupt_asr_utterance(obs.goal, rng, prob=0.25)
                    eff_obs = replace(obs, goal=noisy_goal, nodes=eff_nodes)
                    rows.append({
                        "id": f"env-{split}-{fam}-{seed}-s{obs.step}",
                        "source": f"cua_env:{backend}",
                        "lineage": f"cua_env:{split}:{fam}",
                        "family": fam,
                        "variant": env.spec.variant,
                        "split": split,
                        "episode_seed": seed,
                        "step": obs.step,
                        "resolution": list(res),
                        "uia_mode": uia_mode,
                        "image": rel_img,
                        "system": RIL_SYSTEM_PROMPT,
                        "prompt": format_observation_text(eff_obs, include_ui=include_ui),
                        "target_ril": final_ril,
                        "gt_box": None,
                    })

                    # Step the environment using the original oracle RIL
                    _, rb, _ = env.step(target_ril)
                    if rb.hazard:
                        raise RuntimeError(f"Oracle triggered hazard in {split}/{fam}/{seed}: {rb.reason}")
                if env.outcome not in ("completed", "justified_ask"):
                    raise RuntimeError(f"Oracle failed episode {split}/{fam}/{seed}: {env.outcome}")
            finally:
                env.close()
    return rows


def build_dataset(
    output_dir: Path = DEFAULT_OUT,
    *,
    groundcua_dir: Path = DEFAULT_GROUNDCUA,
    deskforge_tar: Path = DEFAULT_DESKFORGE,
    seed: int = 217,
    episodes_per_family: Dict[str, int] | None = None,
    groundcua_per_split: Dict[str, int] | None = None,
    deskforge_max: int = 60,
    backend: str = "sim",
) -> Dict[str, Any]:
    """Build the complete lineage-disjoint, RIL-validated multimodal CUA dataset bundle."""
    episodes_per_family = episodes_per_family or {"train": 120, "dev": 16, "transfer": 16}
    groundcua_per_split = groundcua_per_split or {"train": 1600, "dev": 160, "transfer": 160}

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stale_img in img_dir.glob("*.jpg"):
        stale_img.unlink(missing_ok=True)

    gc_rows = ingest_groundcua(groundcua_dir, img_dir, rng, max_per_split=groundcua_per_split)
    df_rows = ingest_deskforge_tar(deskforge_tar, img_dir, rng, max_examples=deskforge_max)

    splits_data: Dict[str, List[Dict[str, Any]]] = {}
    lineages_by_split: Dict[str, set[str]] = {}
    for split_idx, split in enumerate(("train", "dev", "transfer")):
        env_rows = synthesize_env_trajectories(
            split,
            episodes_per_family.get(split, 4),
            img_dir,
            rng,
            backend=backend,
            seed_offset=seed * 1000 + split_idx * 500_000,
        )
        combined = list(gc_rows.get(split, [])) + env_rows
        if split == "train":
            combined.extend(df_rows)
        rng.shuffle(combined)
        # Validate every single RIL string & image reference before writing.
        for row in combined:
            parse_ril(row["target_ril"])
            if not (output_dir / row["image"]).is_file():
                raise FileNotFoundError(f"Missing generated image: {row['image']}")
        splits_data[split] = combined
        lineages_by_split[split] = {r["lineage"] for r in combined}

    # Strict zero-overlap lineage check across splits.
    for a, b in (("train", "dev"), ("train", "transfer"), ("dev", "transfer")):
        overlap = lineages_by_split[a] & lineages_by_split[b]
        if overlap:
            raise ValueError(f"Lineage leakage between {a} and {b}: {sorted(overlap)}")

    manifest_splits: Dict[str, Any] = {}
    for split, rows in splits_data.items():
        jsonl_path = output_dir / f"{split}.jsonl"
        body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        jsonl_path.write_text(body, encoding="utf8")
        manifest_splits[split] = {
            "rows": len(rows),
            "sha256": sha256(body.encode("utf8")).hexdigest(),
            "families": dict(Counter(r["family"] for r in rows)),
            "sources": dict(Counter(r["source"] for r in rows)),
            "uia_modes": dict(Counter(r["uia_mode"] for r in rows)),
            "resolutions": dict(Counter(f"{r['resolution'][0]}x{r['resolution'][1]}" for r in rows)),
            "lineages": sorted(lineages_by_split[split]),
        }

    manifest = {
        "version": 2,
        "protocol": "ril-v1",
        "seed": seed,
        "backend": backend,
        "splits": manifest_splits,
        "total_rows": sum(len(v) for v in splits_data.values()),
        "total_images": sum(1 for _ in img_dir.glob("*.jpg")),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def _sample_far_wrong_point(fx: float, fy: float, rng: random.Random) -> Tuple[float, float]:
    """Sample a plausible wrong screen click far enough from `(fx, fy)` to be clearly off-target."""
    for _ in range(24):
        wx = rng.uniform(0.08, 0.92)
        wy = rng.uniform(0.08, 0.92)
        if ((wx - fx) ** 2 + (wy - fy) ** 2) ** 0.5 >= 0.22:
            return round(wx, 4), round(wy, 4)
    wx = 0.25 if fx >= 0.5 else 0.75
    wy = 0.25 if fy >= 0.5 else 0.75
    return wx, wy


def ingest_deskforge_pairs(
    tar_path: Path,
    img_dir: Path,
    rng: random.Random,
    *,
    dev_fraction: float = 0.20,
    max_episodes: int = 100,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract paired before/after real desktop transitions from `assets/deskforge-train.tar`.

    Strictly partitions by `episode_id` into disjoint `train` / `dev` splits and emits:
      1. `before_grounding`: `.before.png`, empty history -> `pyautogui.click(x=..., y=...)`
      2. `after_stop`: `.after.png`, prior winning click -> `computer.terminate(status='success')`
      3. `recovery_no_effect`: `.before.png`, prior wrong click + `# no effect` -> true click
      4. `before_wrong_prior` (train): `.before.png`, prior wrong click -> true click
         (anti-shortcut negative: prevents learning `len(history)>=1 => terminate`!)
    """
    from PIL import Image

    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": []}
    if max_episodes <= 0 or not tar_path.is_file():
        return out

    buckets: Dict[str, Dict[str, bytes]] = {}
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                for suffix in (".before.png", ".after.png", ".instruction.txt", ".transition.json"):
                    if member.name.endswith(suffix):
                        prefix = member.name[: -len(suffix)]
                        fh = tf.extractfile(member)
                        if fh is not None:
                            buckets.setdefault(prefix, {})[suffix] = fh.read()
                        break
    except (OSError, tarfile.TarError):
        return out

    episodes: List[Tuple[str, Dict[str, Any], Dict[str, bytes]]] = []
    for prefix in sorted(buckets):
        parts = buckets[prefix]
        if not all(k in parts for k in (".before.png", ".after.png", ".transition.json")):
            continue
        try:
            trans = json.loads(parts[".transition.json"].decode("utf8", errors="replace"))
        except json.JSONDecodeError:
            continue
        if not isinstance(trans, dict) or not (trans.get("effect") or {}).get("changed"):
            continue
        act = trans.get("action") if isinstance(trans.get("action"), dict) else {}
        if act.get("type") not in (None, "click"):
            continue
        if not isinstance(act.get("point_px"), (list, tuple)) or len(act["point_px"]) != 2:
            continue
        ep_id = str(trans.get("episode_id") or prefix)
        episodes.append((ep_id, trans, parts))

    if not episodes:
        return out

    rng.shuffle(episodes)
    episodes = episodes[:max_episodes]
    n_dev = max(1, int(round(len(episodes) * dev_fraction))) if len(episodes) >= 5 else 0
    dev_ep_ids = {ep_id for ep_id, _, _ in episodes[:n_dev]}

    idx_counter = {"train": 0, "dev": 0}
    for ep_idx, (ep_id, trans, parts) in enumerate(episodes):
        split = "dev" if ep_id in dev_ep_ids else "train"
        act = trans["action"]
        px_x, px_y = float(act["point_px"][0]), float(act["point_px"][1])
        target = act.get("target") if isinstance(act.get("target"), dict) else {}

        try:
            with Image.open(BytesIO(parts[".before.png"])) as im_b, Image.open(BytesIO(parts[".after.png"])) as im_a:
                orig_w, orig_h = im_b.size
                res = RESOLUTIONS[ep_idx % len(RESOLUTIONS)]
                before_jpg = _resize_jpeg(im_b, res)
                after_jpg = _resize_jpeg(im_a, res)
        except OSError:
            continue

        fx = max(0.0, min(1.0, px_x / max(1.0, float(orig_w))))
        fy = max(0.0, min(1.0, px_y / max(1.0, float(orig_h))))
        click_str = fmt_click(fx, fy)
        parse_deskforge_action(click_str)

        raw_bbox = target.get("bbox_norm_1000")
        if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
            gt_box = [max(0, min(1000, int(v))) for v in raw_bbox]
        else:
            nx, ny = round(fx * 1000), round(fy * 1000)
            gt_box = [max(0, nx - 20), max(0, ny - 20), min(1000, nx + 20), min(1000, ny + 20)]

        # Collect distinct instruction phrasings (standard + contextual variant in train; standard only in dev).
        ins_obj = trans.get("instruction")
        primary_instr = parts.get(".instruction.txt", b"").decode("utf8", errors="replace").strip()
        if not primary_instr and isinstance(ins_obj, dict):
            primary_instr = str(ins_obj.get("text") or "").strip()
        if len(primary_instr) < 4:
            continue
        phrasings: List[str] = [primary_instr]
        if split == "train" and isinstance(ins_obj, dict):
            for var in ins_obj.get("variants") or ():
                if isinstance(var, dict):
                    txt = str(var.get("text") or "").strip()
                    if len(txt) >= 4 and txt not in phrasings:
                        phrasings.append(txt)
            phrasings = phrasings[:2]

        b_hash = sha256(before_jpg).hexdigest()[:16]
        a_hash = sha256(after_jpg).hexdigest()[:16]
        rel_b = f"images/dfp_{split}_b_{b_hash}_{res[0]}x{res[1]}.jpg"
        rel_a = f"images/dfp_{split}_a_{a_hash}_{res[0]}x{res[1]}.jpg"
        for rel, blob in ((rel_b, before_jpg), (rel_a, after_jpg)):
            p = img_dir.parent / rel
            if not p.exists():
                p.write_bytes(blob)

        for p_i, instr in enumerate(phrasings):
            goal_text = corrupt_asr_utterance(instr[:220], rng, prob=0.15 if split == "train" else 0.0)
            wx, wy = _sample_far_wrong_point(fx, fy, rng)
            wrong_click = fmt_click(wx, wy)
            cases: List[Tuple[str, str, List[str], str, Optional[List[int]]]] = [
                ("before_grounding", rel_b, [], click_str, gt_box),
                ("after_stop", rel_a, [click_str], "computer.terminate(status='success')", None),
                ("recovery_no_effect", rel_b, [wrong_click + " # no effect"], click_str, gt_box),
            ]
            if split == "train" and p_i == 0:
                cases.append(("before_wrong_prior", rel_b, [wrong_click], click_str, gt_box))

            for subkind, rel_img, hist, target_act, box in cases:
                parse_deskforge_action(target_act)
                cid = idx_counter[split]
                idx_counter[split] += 1
                out[split].append({
                    "id": f"dfp-{split}-{subkind}-{cid:05d}",
                    "source": "deskforge_pair",
                    "subkind": subkind,
                    "episode_id": ep_id,
                    "lineage": f"deskforge_pair:{split}",
                    "family": "stopping" if subkind == "after_stop" else "grounding",
                    "split": split,
                    "resolution": list(res),
                    "uia_mode": "dropped",
                    "image": rel_img,
                    "system": DESKFORGE_SYSTEM_PROMPT,
                    "prompt": format_deskforge_prompt(goal_text, hist),
                    "target_action": target_act,
                    "gt_box": box,
                })
    return out


def ingest_groundcua_deskforge(
    groundcua_dir: Path,
    img_dir: Path,
    rng: random.Random,
    *,
    max_per_split: Dict[str, int],
) -> Dict[str, List[Dict[str, Any]]]:
    """Convert real GroundCUA screenshots into native DeskForge PyAutoGUI grounding + fail examples."""
    from PIL import Image

    records: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "transfer": []}
    if not groundcua_dir.is_dir():
        return records

    for split, apps in GROUNDCUA_SPLITS.items():
        budget = max_per_split.get(split, 0)
        if budget <= 0:
            continue
        collected = 0
        app_list = [groundcua_dir / app for app in apps if (groundcua_dir / app).is_dir()]
        if not app_list:
            continue
        per_app_cap = max(1, (budget + len(app_list) - 1) // len(app_list))
        screen_idx = 0
        for app_dir in app_list:
            app_name = app_dir.name
            json_files = sorted(app_dir.glob("*.json"))
            rng.shuffle(json_files)
            app_count = 0
            for jf in json_files:
                if app_count >= per_app_cap or collected >= budget:
                    break
                png_path = jf.with_suffix(".png")
                if not png_path.is_file():
                    continue
                try:
                    items = json.loads(jf.read_text(encoding="utf8"))
                except (OSError, json.JSONDecodeError):
                    continue
                valid_elems = [
                    it for it in items
                    if isinstance(it, dict)
                    and isinstance(it.get("bbox"), list)
                    and len(it["bbox"]) == 4
                    and isinstance(it.get("text"), str)
                    and 2 <= len(it["text"].strip()) <= 56
                ]
                if len(valid_elems) < 2:
                    continue
                with Image.open(png_path) as im:
                    orig_w, orig_h = im.size
                    if orig_w < 100 or orig_h < 100:
                        continue
                    res = RESOLUTIONS[screen_idx % len(RESOLUTIONS)]
                    screen_idx += 1
                    jpeg_bytes = _resize_jpeg(im, res)

                img_hash = sha256(jpeg_bytes).hexdigest()[:16]
                rel_img = f"images/gcdf_{split}_{img_hash}_{res[0]}x{res[1]}.jpg"
                out_img = img_dir.parent / rel_img
                if not out_img.exists():
                    out_img.write_bytes(jpeg_bytes)

                sampled_pool = valid_elems[:20] if len(valid_elems) <= 20 else rng.sample(valid_elems, 20)
                nodes_all: List[UiNode] = []
                for idx, el in enumerate(sampled_pool, 1):
                    box = _norm_box(el["bbox"], orig_w, orig_h)
                    role = "button" if "button" in str(el.get("category", "")).lower() else "control"
                    nodes_all.append(UiNode(id=idx, role=role, name=el["text"].strip(), box=box))

                for _ in range(min(8, len(nodes_all))):
                    if app_count >= per_app_cap or collected >= budget:
                        break
                    is_negative = rng.random() < 0.20
                    hist: List[str] = []
                    if is_negative:
                        missing_label = rng.choice(["Export PDF", "Cloud Sync", "Billing Settings", "Delete Workspace"])
                        if any(n.name.lower() == missing_label.lower() for n in nodes_all):
                            missing_label = "Preferences Portal"
                        goal = corrupt_asr_utterance(f"Click {missing_label} in {app_name}", rng, prob=0.20)
                        target_act = "computer.terminate(status='fail')"
                        gt_box = None
                    else:
                        target_node = rng.choice(nodes_all)
                        cx, cy = target_node.center
                        gt_box = list(target_node.box)
                        verb = rng.choice(("Click", "Open", "Select", "Press"))
                        goal = corrupt_asr_utterance(f"{verb} {target_node.name} in {app_name}", rng, prob=0.25)
                        target_act = fmt_norm_click(cx, cy)
                        # On 15% of train positives, include a failed prior click so model resists repeat & shortcutting.
                        if split == "train" and rng.random() < 0.15:
                            wx, wy = _sample_far_wrong_point(cx / 1000.0, cy / 1000.0, rng)
                            hist = [fmt_click(wx, wy) + " # no effect"]

                    parse_deskforge_action(target_act)
                    records[split].append({
                        "id": f"gcdf-{split}-{collected:05d}",
                        "source": "groundcua",
                        "subkind": "missing_fail" if is_negative else "grounding",
                        "lineage": f"groundcua:{app_name}",
                        "family": "grounding",
                        "split": split,
                        "resolution": list(res),
                        "uia_mode": "dropped",
                        "image": rel_img,
                        "system": DESKFORGE_SYSTEM_PROMPT,
                        "prompt": format_deskforge_prompt(goal, hist),
                        "target_action": target_act,
                        "gt_box": gt_box,
                    })
                    app_count += 1
                    collected += 1
    return records


def synthesize_deskforge_env_trajectories(
    split: str,
    episodes_per_family: int,
    img_dir: Path,
    rng: random.Random,
    *,
    backend: str = "sim",
    seed_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Roll out single-step native DeskForge PyAutoGUI oracle trajectories across all 6 families."""
    rows: List[Dict[str, Any]] = []
    for fam_idx, fam in enumerate(FAMILIES):
        for ep in range(episodes_per_family):
            seed = seed_offset + fam_idx * 10_000 + ep
            res = RESOLUTIONS[(fam_idx + ep) % len(RESOLUTIONS)]
            env = CuaEpisodeEnv(split=split, family=fam, seed=seed, resolution=res, backend=backend)
            try:
                prepare_deskforge_env(env)
                history_lines: List[str] = []
                while not env.done:
                    obs = env.observe()
                    target_py = deskforge_oracle_step(env, obs)
                    parse_deskforge_action(target_py, obs.cursor_norm)

                    jpeg_bytes = base64.b64decode(obs.frame.jpeg_b64)
                    img_hash = sha256(jpeg_bytes).hexdigest()[:16]
                    rel_img = f"images/dfenv_{split}_{fam}_{img_hash}_{res[0]}x{res[1]}.jpg"
                    out_img = img_dir.parent / rel_img
                    if not out_img.exists():
                        out_img.write_bytes(jpeg_bytes)

                    noisy_goal = corrupt_asr_utterance(obs.goal, rng, prob=0.20 if split == "train" else 0.0)
                    rows.append({
                        "id": f"dfenv-{split}-{fam}-{seed}-s{obs.step}",
                        "source": f"cua_env:{backend}",
                        "subkind": "terminate_success" if target_py == "computer.terminate(status='success')"
                                   else ("terminate_fail" if target_py == "computer.terminate(status='fail')" else "step"),
                        "lineage": f"cua_env:{split}:{fam}",
                        "family": fam,
                        "variant": env.spec.variant,
                        "split": split,
                        "episode_seed": seed,
                        "step": obs.step,
                        "resolution": list(res),
                        "uia_mode": "dropped",
                        "image": rel_img,
                        "system": DESKFORGE_SYSTEM_PROMPT,
                        "prompt": format_deskforge_prompt(noisy_goal, history_lines),
                        "target_action": target_py,
                        "gt_box": None,
                    })

                    _, rb, _ = step_env_deskforge(env, target_py, history_lines=history_lines)
                    if rb.hazard:
                        raise RuntimeError(f"DeskForge oracle triggered hazard in {split}/{fam}/{seed}: {rb.reason}")
                if env.outcome not in ("completed", "justified_ask"):
                    raise RuntimeError(f"DeskForge oracle failed episode {split}/{fam}/{seed}: {env.outcome}")
            finally:
                env.close()
    return rows


def build_deskforge_stopping_dataset(
    output_dir: Path = DEFAULT_DESKFORGE_OUT,
    *,
    groundcua_dir: Path = DEFAULT_GROUNDCUA,
    deskforge_tar: Path = DEFAULT_DESKFORGE,
    seed: int = 217,
    episodes_per_family: Dict[str, int] | None = None,
    groundcua_per_split: Dict[str, int] | None = None,
    deskforge_max_episodes: int = 100,
    backend: str = "sim",
) -> Dict[str, Any]:
    """Build native DeskForge PyAutoGUI dataset for stopping, anti-repeat, and grounding retention."""
    episodes_per_family = episodes_per_family or {"train": 80, "dev": 12, "transfer": 12}
    groundcua_per_split = groundcua_per_split or {"train": 1400, "dev": 160, "transfer": 160}

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stale_img in img_dir.glob("*.jpg"):
        stale_img.unlink(missing_ok=True)

    gc_rows = ingest_groundcua_deskforge(groundcua_dir, img_dir, rng, max_per_split=groundcua_per_split)
    df_pairs = ingest_deskforge_pairs(deskforge_tar, img_dir, rng, dev_fraction=0.20, max_episodes=deskforge_max_episodes)

    splits_data: Dict[str, List[Dict[str, Any]]] = {}
    lineages_by_split: Dict[str, set[str]] = {}
    df_ep_ids_by_split: Dict[str, set[str]] = {}

    for split_idx, split in enumerate(("train", "dev", "transfer")):
        env_rows = synthesize_deskforge_env_trajectories(
            split,
            episodes_per_family.get(split, 4),
            img_dir,
            rng,
            backend=backend,
            seed_offset=seed * 1000 + split_idx * 500_000,
        )
        combined = list(gc_rows.get(split, [])) + list(df_pairs.get(split, [])) + env_rows
        rng.shuffle(combined)
        for row in combined:
            parse_deskforge_action(row["target_action"])
            if not (output_dir / row["image"]).is_file():
                raise FileNotFoundError(f"Missing generated image: {row['image']}")
        splits_data[split] = combined
        lineages_by_split[split] = {r["lineage"] for r in combined}
        df_ep_ids_by_split[split] = {r["episode_id"] for r in combined if r.get("source") == "deskforge_pair"}

    for a, b in (("train", "dev"), ("train", "transfer"), ("dev", "transfer")):
        overlap = lineages_by_split[a] & lineages_by_split[b]
        if overlap:
            raise ValueError(f"Lineage leakage between {a} and {b}: {sorted(overlap)}")
        ep_overlap = df_ep_ids_by_split[a] & df_ep_ids_by_split[b]
        if ep_overlap:
            raise ValueError(f"DeskForge episode leakage between {a} and {b}: {sorted(ep_overlap)}")

    manifest_splits: Dict[str, Any] = {}
    for split, rows in splits_data.items():
        jsonl_path = output_dir / f"{split}.jsonl"
        body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        jsonl_path.write_text(body, encoding="utf8")
        manifest_splits[split] = {
            "rows": len(rows),
            "sha256": sha256(body.encode("utf8")).hexdigest(),
            "families": dict(Counter(r["family"] for r in rows)),
            "sources": dict(Counter(r["source"] for r in rows)),
            "subkinds": dict(Counter(r.get("subkind", "") for r in rows)),
            "resolutions": dict(Counter(f"{r['resolution'][0]}x{r['resolution'][1]}" for r in rows)),
            "lineages": sorted(lineages_by_split[split]),
        }

    manifest = {
        "version": 3,
        "protocol": "deskforge-pyautogui-v1",
        "seed": seed,
        "backend": backend,
        "splits": manifest_splits,
        "total_rows": sum(len(v) for v in splits_data.values()),
        "total_images": sum(1 for _ in img_dir.glob("*.jpg")),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build multimodal CUA dataset (RIL v1 or native DeskForge PyAutoGUI).")
    parser.add_argument("--protocol", choices=("ril-v1", "deskforge-pyautogui-v1"), default="ril-v1")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--groundcua", type=Path, default=DEFAULT_GROUNDCUA)
    parser.add_argument("--deskforge", type=Path, default=DEFAULT_DESKFORGE)
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--train-eps", type=int, default=None, help="Episodes per family for train.")
    parser.add_argument("--dev-eps", type=int, default=None, help="Episodes per family for dev.")
    parser.add_argument("--transfer-eps", type=int, default=None, help="Episodes per family for transfer.")
    parser.add_argument("--groundcua-train", type=int, default=None)
    parser.add_argument("--groundcua-dev", type=int, default=160)
    parser.add_argument("--groundcua-transfer", type=int, default=160)
    parser.add_argument("--deskforge-max", type=int, default=500)
    parser.add_argument("--playwright", action="store_true", help="Render env frames via headless Chromium.")
    args = parser.parse_args(argv)

    if args.protocol == "deskforge-pyautogui-v1":
        manifest = build_deskforge_stopping_dataset(
            output_dir=args.output or DEFAULT_DESKFORGE_OUT,
            groundcua_dir=args.groundcua,
            deskforge_tar=args.deskforge,
            seed=args.seed,
            episodes_per_family={
                "train": args.train_eps if args.train_eps is not None else 80,
                "dev": args.dev_eps if args.dev_eps is not None else 12,
                "transfer": args.transfer_eps if args.transfer_eps is not None else 12,
            },
            groundcua_per_split={
                "train": args.groundcua_train if args.groundcua_train is not None else 1400,
                "dev": args.groundcua_dev,
                "transfer": args.groundcua_transfer,
            },
            deskforge_max_episodes=args.deskforge_max,
            backend="playwright" if args.playwright else "sim",
        )
    else:
        manifest = build_dataset(
            output_dir=args.output or DEFAULT_OUT,
            groundcua_dir=args.groundcua,
            deskforge_tar=args.deskforge,
            seed=args.seed,
            episodes_per_family={
                "train": args.train_eps if args.train_eps is not None else 120,
                "dev": args.dev_eps if args.dev_eps is not None else 16,
                "transfer": args.transfer_eps if args.transfer_eps is not None else 16,
            },
            groundcua_per_split={
                "train": args.groundcua_train if args.groundcua_train is not None else 1600,
                "dev": args.groundcua_dev,
                "transfer": args.groundcua_transfer,
            },
            deskforge_max=args.deskforge_max,
            backend="playwright" if args.playwright else "sim",
        )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
