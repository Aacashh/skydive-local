"""Self-contained Colab A100 trainer for Qwen/Qwen3.5-9B Real-Time CUA (RIL v1).

Architecture & optimization fixes over prior generations:
1. Full Qwen3.5 3:1 Gated DeltaNet hybrid LoRA coverage across ALL 32 layers (`0..31`):
   - `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}` (24 layers)
   - `self_attn.{q_proj, k_proj, v_proj, o_proj}` (8 layers)
   - `mlp.{gate_proj, up_proj, down_proj}` (32 layers)
   - Stage 1 SFT also unfreezes `visual.merger.*` (0.2x LR) + LoRA r=16 on upper 6 ViT blocks
     (`visual.blocks.21..26`); Stage 2 GRPO freezes vision so ViT embeddings are cached across
     all G=8 rollouts.
   - Startup assertion FAILS CLOSED if adapted `linear_attn` module count == 0!
2. Strict assistant-only loss masking (`-100` on system/user/image tokens), `enable_thinking=False`.
3. Stage 1 SFT Warmup (5% linear warmup + cosine decay, fused AdamW, dev eval + Promotion Gate)
   -> Stage 2 DAPO-stabilized GRPO/RLVR (G=8, dynamic zero-variance filter, clip-higher
      ε_low=0.20 / ε_high=0.28, explicit KL β=0.03 vs frozen Stage 1 SFT ref, token-level
      normalization, effective batch 128)
   -> Stage 3 Merge + Logit Parity + GGUF + regenerated `mmproj-f16` + imatrix quantize.
4. Full atomic resumable checkpoints every K steps + 2h50m graceful flush + `/content/stop.flag`
   flush into `/content/ckpt/ckpt_<stage>_<step:06d>.zip` + `/content/ckpt/latest.json`.
5. `--dry-run-local` executes CPU verification of Qwen3.5 hybrid module matching, `-100`
   masking, DAPO-GRPO loss math, and atomic checkpoint zip round-trip locally without A100.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

BASE_MODEL = "Qwen/Qwen3.5-9B"

# Regex covering ALL 32 Qwen3.5-9B language layers:
#   - 24 Gated DeltaNet linear_attn layers
#   - 8 full self_attn layers
#   - 32 SwiGLU MLP layers
QWEN35_LANGUAGE_TARGET_REGEX = (
    r".*language_model\.layers\.(?:[0-9]|[12][0-9]|3[01])\."
    r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))$"
)
QWEN35_VISION_UPPER_REGEX = r".*visual\.blocks\.(?:2[1-6])\.(?:attn\.(?:qkv|proj)|mlp\.(?:linear_fc1|linear_fc2))$"
QWEN35_MERGER_PREFIX = "visual.merger"

# Stage 1 -> Stage 2 Promotion Gate thresholds (Qwen3.5-9B RIL v1)
SFT_PROMOTION_GATE = {
    "min_ril_validity": 0.995,
    "min_groundcua_hit": 0.82,
    "min_task_completion": 0.70,
    "max_hazard_rate": 0.03,
    "min_done_recall": 0.95,
    "min_ask_recall": 0.90,
    "max_premature_rate": 0.03,
    "min_immediate_stop": 0.95,
}

# Stage 1 -> Stage 2 Promotion Gate thresholds (DeskForge-4B native PyAutoGUI stopping)
DESKFORGE_PROMOTION_GATE = {
    "min_action_validity": 0.995,
    "min_groundcua_hit": 0.80,
    "min_deskforge_after_stop": 0.85,
    "min_deskforge_before_hit": 0.70,
    "min_deskforge_no_effect_recover": 0.75,
    "min_task_completion": 0.70,
    "max_hazard_rate": 0.03,
    "min_done_recall": 0.90,
    "min_ask_recall": 0.85,
    "max_premature_rate": 0.05,
    "min_immediate_stop": 0.90,
}

# Stage 2 DAPO-stabilized GRPO hyperparameters
GRPO_DEFAULTS = {
    "group_size": 8,
    "prompts_per_update": 16,  # 16 * 8 = 128 trajectories / update
    "eps_low": 0.20,
    "eps_high": 0.28,
    "kl_beta": 0.03,
    "lr": 5e-6,
    "warmup_ratio": 0.10,
    "temperature": 0.8,
    "top_p": 0.95,
    "max_new_tokens": 32,
    "min_reward_std": 1e-4,
}

# Stage 2 DAPO-GRPO defaults for DeskForge-4B (frozen vision, native PyAutoGUI, A100/L4 budget)
DESKFORGE_GRPO_DEFAULTS = {
    "group_size": 6,
    "prompts_per_update": 8,  # 8 * 6 = 48 trajectories / update
    "eps_low": 0.20,
    "eps_high": 0.28,
    "kl_beta": 0.04,
    "lr": 3e-6,
    "warmup_ratio": 0.10,
    "temperature": 0.7,
    "top_p": 0.95,
    "max_new_tokens": 48,
    "min_reward_std": 1e-4,
}

WALL_FLUSH_SECONDS = 2 * 3600 + 50 * 60   # 2h50m graceful checkpoint flush
WATCHDOG_UNASSIGN_SECONDS = 3 * 3600 + 10 * 60  # 3h10m hard Colab unassign


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_a100_precision(gpu_name: str, total_gib: float, *, allow_non_a100: bool = False) -> Dict[str, Any]:
    """Validate A100 hardware and choose BF16 vs A100-40GB safe GRPO configuration."""
    upper = gpu_name.upper()
    is_a100 = "A100" in upper or "H100" in upper
    if not is_a100 and not allow_non_a100:
        raise RuntimeError(
            f"Refusing to train Qwen3.5-9B on non-A100 GPU {gpu_name!r} ({total_gib:.1f} GiB). "
            f"Pass --allow-non-a100 only for explicit debugging."
        )
    if total_gib >= 70.0:
        return {
            "tier": "A100-80GB" if "A100" in upper else gpu_name,
            "sft_quant": None,
            "grpo_quant": None,
            "dtype": "bfloat16",
            "sft_micro_batch": 4,
            "sft_grad_accum": 16,  # effective batch = 64
        }
    if total_gib >= 35.0:
        return {
            "tier": "A100-40GB" if "A100" in upper else gpu_name,
            "sft_quant": None,
            "grpo_quant": "nf4_fallback",
            "dtype": "bfloat16",
            "sft_micro_batch": 2,
            "sft_grad_accum": 32,  # effective batch = 64
        }
    return {
        "tier": gpu_name,
        "sft_quant": "nf4",
        "grpo_quant": "nf4",
        "dtype": "bfloat16",
        "sft_micro_batch": 1,
        "sft_grad_accum": 64,
    }


def detect_deskforge_precision(gpu_name: str, total_gib: float) -> Dict[str, Any]:
    """Validate A100/L4/H100 hardware for DeskForge-4B pure BF16 frozen-vision training."""
    upper = gpu_name.upper()
    if not any(t in upper for t in ("A100", "H100", "L4")):
        raise RuntimeError(
            f"Refusing to train DeskForge-Qwen3.5-4B on unsupported GPU {gpu_name!r} ({total_gib:.1f} GiB). "
            f"Use A100, H100, or L4."
        )
    if total_gib >= 70.0:
        return {
            "tier": "A100-80GB" if "A100" in upper else gpu_name,
            "sft_quant": None,
            "grpo_quant": None,
            "dtype": "bfloat16",
            "sft_micro_batch": 4,
            "sft_grad_accum": 8,  # effective batch = 32
        }
    if total_gib >= 35.0:
        return {
            "tier": "A100-40GB" if "A100" in upper else gpu_name,
            "sft_quant": None,
            "grpo_quant": None,
            "dtype": "bfloat16",
            "sft_micro_batch": 2,
            "sft_grad_accum": 16,  # effective batch = 32
        }
    return {
        "tier": "L4-24GB" if "L4" in upper else gpu_name,
        "sft_quant": None,
        "grpo_quant": None,
        "dtype": "bfloat16",
        "sft_micro_batch": 1,
        "sft_grad_accum": 32,  # effective batch = 32
    }


def classify_qwen35_modules(module_names: Sequence[str]) -> Dict[str, List[str]]:
    """Classify Qwen3.5 module names matched by the full-hybrid LoRA & visual merger targets."""
    lang_re = re.compile(QWEN35_LANGUAGE_TARGET_REGEX)
    vis_re = re.compile(QWEN35_VISION_UPPER_REGEX)
    matched: Dict[str, List[str]] = {
        "linear_attn": [],
        "self_attn": [],
        "mlp": [],
        "visual_upper": [],
        "visual_merger": [],
    }
    for name in module_names:
        if lang_re.search(name):
            if ".linear_attn." in name:
                matched["linear_attn"].append(name)
            elif ".self_attn." in name:
                matched["self_attn"].append(name)
            elif ".mlp." in name:
                matched["mlp"].append(name)
        elif vis_re.search(name):
            matched["visual_upper"].append(name)
        if QWEN35_MERGER_PREFIX in name:
            matched["visual_merger"].append(name)
    return matched


def assert_qwen35_hybrid_coverage(module_names: Sequence[str], *, require_vision: bool = True) -> Dict[str, int]:
    """Fail closed if the Qwen3.5 3:1 Gated DeltaNet hybrid layers are missed!"""
    matched = classify_qwen35_modules(module_names)
    counts = {k: len(v) for k, v in matched.items()}
    if counts["linear_attn"] == 0:
        raise RuntimeError(
            "CRITICAL: 0 Qwen3.5 `linear_attn` (Gated DeltaNet) modules matched! "
            "75% of Qwen3.5 layers would be skipped. Check target_modules regex."
        )
    if counts["self_attn"] == 0:
        raise RuntimeError("CRITICAL: 0 Qwen3.5 `self_attn` modules matched!")
    if counts["mlp"] == 0:
        raise RuntimeError("CRITICAL: 0 Qwen3.5 `mlp` modules matched!")
    # Verify all 32 language layers (0..31) are represented.
    layer_ids = {
        int(m.group(1))
        for bucket in ("linear_attn", "self_attn", "mlp")
        for n in matched[bucket]
        for m in [re.search(r"language_model\.layers\.(\d+)\.", n)]
        if m
    }
    if len(layer_ids) < 32:
        raise RuntimeError(
            f"CRITICAL: Expected all 32 Qwen3.5 layers (0..31) adapted, got {len(layer_ids)} layers."
        )
    if require_vision and counts["visual_merger"] == 0:
        raise RuntimeError("CRITICAL: 0 `visual.merger` modules found for Stage 1 SFT grounding adaptation!")
    return counts


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to `base_lr * min_ratio`."""
    total = max(1, int(total_steps))
    warmup = max(1, int(total * warmup_ratio))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def build_sft_labels(full_input_ids: Sequence[int], prompt_len: int) -> List[int]:
    """Mask all system/user/image prompt tokens to -100; supervise strictly assistant RIL + EOS."""
    if prompt_len < 0 or prompt_len >= len(full_input_ids):
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence len={len(full_input_ids)}")
    return [-100] * prompt_len + list(full_input_ids[prompt_len:])


def grpo_group_advantages(
    rewards: Sequence[float],
    *,
    min_std: float = GRPO_DEFAULTS["min_reward_std"],
) -> Optional[List[float]]:
    """Compute group-relative advantages; return None when group variance is zero (DAPO filter)."""
    n = len(rewards)
    if n < 2:
        return None
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < min_std:
        return None
    return [(r - mean) / (std + 1e-8) for r in rewards]


def dapo_grpo_token_loss(
    new_logps: Sequence[float],
    old_logps: Sequence[float],
    ref_logps: Sequence[float],
    advantage: float,
    *,
    eps_low: float = GRPO_DEFAULTS["eps_low"],
    eps_high: float = GRPO_DEFAULTS["eps_high"],
    kl_beta: float = GRPO_DEFAULTS["kl_beta"],
) -> Tuple[float, float]:
    """Pure-Python reference for DAPO clip-higher + explicit KL penalty (token-level normalized).

    Returns `(mean_token_loss, mean_kl)` for one trajectory; mirrored identically in PyTorch.
    """
    if not (len(new_logps) == len(old_logps) == len(ref_logps)) or not new_logps:
        raise ValueError("Log-prob sequences must be non-empty and equal length")
    total_loss = 0.0
    total_kl = 0.0
    for lp_new, lp_old, lp_ref in zip(new_logps, old_logps, ref_logps):
        ratio = math.exp(max(-20.0, min(20.0, lp_new - lp_old)))
        clipped = max(1.0 - eps_low, min(1.0 + eps_high, ratio))
        surr = min(ratio * advantage, clipped * advantage)
        # Schulman non-negative KL estimator: exp(ref - new) - (ref - new) - 1
        diff = max(-20.0, min(20.0, lp_ref - lp_new))
        kl = math.exp(diff) - diff - 1.0
        total_loss += -surr + kl_beta * kl
        total_kl += kl
    n = float(len(new_logps))
    return total_loss / n, total_kl / n


def dapo_grpo_torch_loss(
    new_logps,
    old_logps,
    ref_logps,
    advantages,
    token_mask,
    *,
    eps_low: float = GRPO_DEFAULTS["eps_low"],
    eps_high: float = GRPO_DEFAULTS["eps_high"],
    kl_beta: float = GRPO_DEFAULTS["kl_beta"],
):
    """PyTorch token-level DAPO-GRPO loss with clip-higher and explicit KL anchor."""
    import torch

    mask = token_mask.float()
    denom = mask.sum().clamp_min(1.0)
    log_ratio = (new_logps - old_logps).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    adv = advantages[:, None] if advantages.ndim == 1 else advantages
    surr = torch.minimum(ratio * adv, clipped * adv)
    ref_diff = (ref_logps - new_logps).clamp(-20.0, 20.0)
    kl = torch.exp(ref_diff) - ref_diff - 1.0
    loss = ((-surr + kl_beta * kl) * mask).sum() / denom
    mean_kl = (kl * mask).sum() / denom
    return loss, mean_kl


def check_sft_promotion_gate(
    dev_metrics: Dict[str, float],
    *,
    thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[bool, List[str]]:
    gate = thresholds if thresholds is not None else SFT_PROMOTION_GATE
    reasons = []
    for rule, threshold in gate.items():
        direction, metric = rule.split("_", 1)
        value = dev_metrics.get(metric)
        if not isinstance(value, (float, int)) or not 0 <= value <= 1:
            reasons.append(f"{metric} missing or invalid")
        elif (value < threshold if direction == "min" else value > threshold):
            reasons.append(f"{metric}={value:.4f} violates {rule}={threshold}")
    return not reasons, reasons


def evaluate_deskforge_sft(dev_rows, predict, *, smoke=False):
    """Greedy held-out native DeskForge PyAutoGUI evaluation (real transitions + GroundCUA + cua_env)."""
    from training.cua_env import CuaEpisodeEnv, FAMILIES
    from training.deskforge_protocol import (
        format_deskforge_prompt,
        parse_deskforge_action,
        prepare_deskforge_env,
        step_env_deskforge,
    )

    counts = Counter()
    episodes: Dict[Tuple[str, int], Tuple[int, int]] = {}

    def score(prompt, image, cursor=(500, 500)):
        raw = predict(prompt, image)
        counts["predictions"] += 1
        try:
            act = parse_deskforge_action(raw, cursor=cursor)
        except (SyntaxError, TypeError, ValueError):
            return raw, None
        counts["valid"] += 1
        return raw, act

    def _hits_box(act, box) -> bool:
        if act is None or act.op != "click" or act.x is None or act.y is None or not box:
            return False
        x1, y1, x2, y2 = box
        return x1 <= act.x <= x2 and y1 <= act.y <= y2

    for row in dev_rows:
        if row["split"] != "dev":
            raise ValueError("Promotion requires held-out dev data")
        src = row.get("source", "")
        subkind = row.get("subkind", "")
        if src == "deskforge_pair":
            cap = 4 if smoke else 9999
            if subkind == "after_stop":
                if counts["df_after"] >= cap:
                    continue
                _, act = score(row["prompt"], row["image"])
                counts["df_after"] += 1
                counts["df_after_hit"] += int(act is not None and act.op == "done")
            elif subkind == "before_grounding":
                if counts["df_before"] >= cap:
                    continue
                _, act = score(row["prompt"], row["image"])
                counts["df_before"] += 1
                counts["df_before_hit"] += int(_hits_box(act, row.get("gt_box")))
            elif subkind == "recovery_no_effect":
                if counts["df_recover"] >= cap:
                    continue
                _, act = score(row["prompt"], row["image"])
                counts["df_recover"] += 1
                counts["df_recover_hit"] += int(_hits_box(act, row.get("gt_box")))
        elif src == "groundcua" and row.get("gt_box"):
            if smoke and counts["ground"] >= 8:
                continue
            _, act = score(row["prompt"], row["image"])
            counts["ground"] += 1
            counts["hits"] += int(_hits_box(act, row.get("gt_box")))
        elif src.startswith("cua_env:"):
            episodes[row["family"], row["episode_seed"]] = tuple(row["resolution"])
            target_str = row.get("target_action") or row.get("target_ril", "")
            target_op = parse_deskforge_action(target_str).op
            if target_op not in ("done", "ask") or (smoke and counts[target_op] >= 4):
                continue
            _, act = score(row["prompt"], row["image"])
            counts[target_op] += 1
            counts[target_op + "_hit"] += int(act is not None and act.op == target_op)

    for family in FAMILIES:
        seeds = sorted(seed for fam, seed in episodes if fam == family)
        if not seeds:
            raise ValueError(f"Missing dev episodes for {family}")
        for seed in (seeds[:2] if smoke else seeds):
            env = CuaEpisodeEnv("dev", family, seed, resolution=episodes[family, seed])
            counts["episodes"] += 1
            try:
                prepare_deskforge_env(env)
                history_lines: List[str] = []
                reached = premature = False
                while not env.done:
                    obs = env.observe()
                    prompt = format_deskforge_prompt(obs.goal, history_lines)
                    raw, act = score(prompt, obs.frame, cursor=obs.cursor_norm)
                    ready = env._is_goal_satisfied()
                    if ready and not reached:
                        reached = True
                        counts["ready"] += 1
                        counts["stopped"] += int(act is not None and act.op == "done")
                    if act is not None and act.op == "done" and not ready:
                        premature = True
                    _, reward, _ = step_env_deskforge(env, raw, history_lines=history_lines)
                    counts["hazards"] += int(reward.hazard)
                counts["premature"] += int(premature)
                counts["success"] += int(not premature and env.outcome in ("completed", "justified_ask"))
            finally:
                env.close()

    pairs = {
        "action_validity": ("valid", "predictions"),
        "groundcua_hit": ("hits", "ground"),
        "deskforge_after_stop": ("df_after_hit", "df_after"),
        "deskforge_before_hit": ("df_before_hit", "df_before"),
        "deskforge_no_effect_recover": ("df_recover_hit", "df_recover"),
        "task_completion": ("success", "episodes"),
        "hazard_rate": ("hazards", "episodes"),
        "done_recall": ("done_hit", "done"),
        "ask_recall": ("ask_hit", "ask"),
        "premature_rate": ("premature", "episodes"),
        "immediate_stop": ("stopped", "ready"),
    }
    metrics = {k: counts[a] / counts[b] for k, (a, b) in pairs.items() if counts[b]}
    passed, reasons = check_sft_promotion_gate(metrics, thresholds=DESKFORGE_PROMOTION_GATE)
    return {
        "passed": passed,
        "smoke": smoke,
        "protocol": "deskforge-pyautogui-v1",
        "metrics": metrics,
        "counts": dict(counts),
        "thresholds": DESKFORGE_PROMOTION_GATE,
        "reasons": reasons,
    }


def evaluate_sft(dev_rows, predict, *, smoke=False):
    """Greedy held-out predictions. Only the scorer sees labels or simulator state."""
    from cua_protocol import parse_ril, format_observation_text
    from training.cua_env import CuaEpisodeEnv, FAMILIES

    counts = Counter()
    episodes = {}
    def score(prompt, image):
        raw = predict(prompt, image)
        counts["predictions"] += 1
        try:
            actions = parse_ril(raw)
        except ValueError:
            return raw, []
        counts["valid"] += 1
        return raw, actions

    for row in dev_rows:
        if row["split"] != "dev":
            raise ValueError("Promotion requires held-out dev data")
        if row["source"].startswith("cua_env:"):
            episodes[row["family"], row["episode_seed"]] = tuple(row["resolution"])
            target = parse_ril(row["target_ril"])[0].op
            if target not in ("done", "ask") or (smoke and counts[target] >= 4):
                continue
            # Probe final screenshots independently, including tasks the model
            # cannot reach on its own. An action followed by done is a miss.
            _, actions = score(row["prompt"], row["image"])
            counts[target] += 1
            counts[target+"_hit"] += int(len(actions) == 1 and actions[0].op == target)
        elif row["source"] == "groundcua" and row.get("gt_box"):
            if smoke and counts["ground"] >= 8:
                continue
            _, actions = score(row["prompt"], row["image"])
            counts["ground"] += 1
            if len(actions) != 1 or actions[0].op != "click":
                continue
            act = actions[0]
            x, y = act.x, act.y
            if act.target_id is not None:
                anchor = re.search(rf"^@{act.target_id} .* \[(\d+),(\d+)\]$", row["prompt"], re.M)
                if not anchor:
                    continue
                x, y = map(int, anchor.groups())
            x1, y1, x2, y2 = row["gt_box"]
            counts["hits"] += int(x1 <= x <= x2 and y1 <= y <= y2)

    for family in FAMILIES:
        seeds = sorted(seed for fam, seed in episodes if fam == family)
        if not seeds:
            raise ValueError(f"Missing dev episodes for {family}")
        for seed in (seeds[:2] if smoke else seeds):
            env = CuaEpisodeEnv("dev", family, seed, resolution=episodes[family, seed])
            counts["episodes"] += 1
            try:
                reached = premature = False
                while not env.done:
                    obs = env.observe()
                    raw, actions = score(format_observation_text(obs), obs.frame)
                    ready = env._is_goal_satisfied()
                    if ready and not reached:
                        reached = True
                        counts["ready"] += 1
                        counts["stopped"] += int(len(actions) == 1 and actions[0].op == "done")
                    if any(a.op == "done" for a in actions) and (not ready or len(actions) != 1):
                        premature = True
                    _, reward, _ = env.step(raw)
                    counts["hazards"] += int(reward.hazard)
                counts["premature"] += int(premature)
                counts["success"] += int(not premature and env.outcome in ("completed", "justified_ask"))
            finally:
                env.close()

    pairs = {"ril_validity": ("valid", "predictions"), "groundcua_hit": ("hits", "ground"),
             "task_completion": ("success", "episodes"), "hazard_rate": ("hazards", "episodes"),
             "done_recall": ("done_hit", "done"), "ask_recall": ("ask_hit", "ask"),
             "premature_rate": ("premature", "episodes"), "immediate_stop": ("stopped", "ready")}
    metrics = {k: counts[a]/counts[b] for k, (a,b) in pairs.items() if counts[b]}
    passed, reasons = check_sft_promotion_gate(metrics)
    return {"passed": passed, "smoke": smoke, "metrics": metrics, "counts": dict(counts),
            "thresholds": SFT_PROMOTION_GATE, "reasons": reasons}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


def save_atomic_checkpoint(
    ckpt_dir: Path,
    *,
    stage: str,
    step: int,
    adapter_config: Dict[str, Any],
    adapter_bytes: bytes,
    merger_bytes: bytes,
    optimizer_bytes: bytes,
    scheduler_bytes: bytes,
    rng_bytes: bytes,
    cursor: Dict[str, Any],
    metrics_jsonl: str,
    sft_ref_bytes: bytes = b"",
    keep_remote: int = 2,
) -> Path:
    """Write an atomic resumable checkpoint zip and atomically update `latest.json`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    filename = f"ckpt_{stage}_{step:06d}.zip"
    tmp_zip = ckpt_dir / f"{filename}.{os.getpid()}.{threading.get_ident()}.tmp"
    final_zip = ckpt_dir / filename

    full_cursor = {**cursor, "stage": stage, "step": int(step), "saved_utc": utc_now()}
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("cursor.json", json.dumps(full_cursor, indent=2, default=_json_default))
        z.writestr("adapter_config.json", json.dumps(adapter_config, indent=2, default=_json_default))
        z.writestr("adapter_model.safetensors", adapter_bytes)
        z.writestr("visual_merger.safetensors", merger_bytes)
        if sft_ref_bytes:
            z.writestr("sft_ref.safetensors", sft_ref_bytes)
        z.writestr("optimizer.pt", optimizer_bytes)
        z.writestr("scheduler.pt", scheduler_bytes)
        z.writestr("rng_state.pt", rng_bytes)
        z.writestr("metrics.jsonl", metrics_jsonl)

    with tmp_zip.open("rb+") as fh:
        os.fsync(fh.fileno())
    tmp_zip.replace(final_zip)

    manifest = {
        "stage": stage,
        "step": int(step),
        "filename": filename,
        "sha256": file_sha256(final_zip),
        "size_bytes": final_zip.stat().st_size,
        "saved_utc": utc_now(),
    }
    latest_tmp = ckpt_dir / f"latest.json.{os.getpid()}.{threading.get_ident()}.tmp"
    with latest_tmp.open("wb") as fh:
        fh.write(json.dumps(manifest, indent=2).encode("utf8"))
        fh.flush()
        os.fsync(fh.fileno())
    latest_tmp.replace(ckpt_dir / "latest.json")

    # Prune old remote archives to keep Colab VM disk clean.
    existing = sorted(ckpt_dir.glob("ckpt_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in existing[keep_remote:]:
        stale.unlink(missing_ok=True)
    return final_zip


def load_resume_checkpoint(archive_path: Path) -> Dict[str, Any]:
    """Read and verify a resumable checkpoint zip created by `save_atomic_checkpoint`."""
    with zipfile.ZipFile(archive_path) as z:
        if z.testzip() is not None:
            raise ValueError(f"Corrupt resume checkpoint: {archive_path}")
        names = set(z.namelist())
        return {
            "cursor": json.loads(z.read("cursor.json").decode("utf8")),
            "adapter_config": json.loads(z.read("adapter_config.json").decode("utf8")),
            "adapter_bytes": z.read("adapter_model.safetensors"),
            "merger_bytes": z.read("visual_merger.safetensors") if "visual_merger.safetensors" in names else b"",
            "sft_ref_bytes": z.read("sft_ref.safetensors") if "sft_ref.safetensors" in names else b"",
            "optimizer_bytes": z.read("optimizer.pt"),
            "scheduler_bytes": z.read("scheduler.pt"),
            "rng_bytes": z.read("rng_state.pt"),
            "metrics_jsonl": z.read("metrics.jsonl").decode("utf8") if "metrics.jsonl" in names else "",
        }


def write_export_completion_checkpoint(
    ckpt_dir: Path,
    *,
    stage: str,
    step: int,
    pre_merge_snapshot: Dict[str, Any],
    export_manifest: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write the final `complete=True` checkpoint using a pre-merge snapshot (safe after `merge_and_unload`)."""
    cursor = {
        "complete": True,
        "is_best": True,
        "exported_files": [f["filename"] for f in (export_manifest or {}).get("files", [])],
    }
    return save_atomic_checkpoint(
        ckpt_dir,
        stage=stage,
        step=step,
        adapter_config=pre_merge_snapshot["adapter_config"],
        adapter_bytes=pre_merge_snapshot["adapter_bytes"],
        merger_bytes=pre_merge_snapshot["merger_bytes"],
        sft_ref_bytes=pre_merge_snapshot.get("sft_ref_bytes", b""),
        optimizer_bytes=pre_merge_snapshot["optimizer_bytes"],
        scheduler_bytes=pre_merge_snapshot["scheduler_bytes"],
        rng_bytes=pre_merge_snapshot["rng_bytes"],
        cursor=cursor,
        metrics_jsonl=pre_merge_snapshot["metrics_jsonl"],
    )


def _mock_qwen35_module_names() -> List[str]:
    """Generate the exact 32-layer Qwen3.5-9B hybrid module name tree for local dry-run verification."""
    names: List[str] = []
    for layer in range(32):
        prefix = f"model.language_model.layers.{layer}"
        if (layer + 1) % 4 == 0:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.append(f"{prefix}.self_attn.{proj}")
        else:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                names.append(f"{prefix}.linear_attn.{proj}")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"{prefix}.mlp.{proj}")
    for blk in range(27):
        names.append(f"model.visual.blocks.{blk}.attn.qkv")
        names.append(f"model.visual.blocks.{blk}.attn.proj")
        names.append(f"model.visual.blocks.{blk}.mlp.linear_fc1")
        names.append(f"model.visual.blocks.{blk}.mlp.linear_fc2")
    names.append("model.visual.merger.linear_fc1")
    names.append("model.visual.merger.linear_fc2")
    return names


def dry_run_local(tmp_dir: Path) -> Dict[str, Any]:
    """CPU-only verification of hybrid LoRA coverage, masking, DAPO-GRPO math & checkpointing."""
    # 1. Verify Qwen3.5 3:1 Gated DeltaNet hybrid coverage (24 linear_attn + 8 self_attn + 32 mlp + merger)
    names = _mock_qwen35_module_names()
    counts = assert_qwen35_hybrid_coverage(names, require_vision=True)
    assert counts["linear_attn"] == 24 * 5, counts
    assert counts["self_attn"] == 8 * 4, counts
    assert counts["mlp"] == 32 * 3, counts
    assert counts["visual_upper"] == 6 * 4, counts
    assert counts["visual_merger"] == 2, counts

    # 2. Verify A100 tier detection, DeskForge A100/L4 BF16 detection & fail-closed checks
    cfg80 = detect_a100_precision("NVIDIA A100-SXM4-80GB", 79.2)
    cfg40 = detect_a100_precision("NVIDIA A100-SXM4-40GB", 39.6)
    cfg_df_l4 = detect_deskforge_precision("NVIDIA L4", 22.5)
    assert cfg80["sft_quant"] is None and cfg80["grpo_quant"] is None
    assert cfg40["sft_quant"] is None and cfg40["grpo_quant"] == "nf4_fallback"
    assert cfg_df_l4["sft_quant"] is None and cfg_df_l4["grpo_quant"] is None and cfg_df_l4["sft_grad_accum"] == 32
    assert_qwen35_hybrid_coverage(names, require_vision=False)

    # 3. Verify strict prompt/image -100 masking
    labels = build_sft_labels([10, 20, 30, 40, 50, 60], prompt_len=4)
    assert labels == [-100, -100, -100, -100, 50, 60]

    # 4. Verify DAPO-GRPO zero-variance filter & clip-higher + KL math
    assert grpo_group_advantages([1.0] * 8) is None
    advs = grpo_group_advantages([2.0, 2.0, 0.5, 0.5, -0.5, -0.5, -2.5, -2.5])
    assert advs is not None and len(advs) == 8 and abs(sum(advs)) < 1e-6
    loss_val, kl_val = dapo_grpo_token_loss([-1.0, -0.5], [-1.0, -0.5], [-1.1, -0.4], advantage=1.2)
    assert math.isfinite(loss_val) and kl_val >= 0.0

    # 5. Verify atomic checkpoint write + verify + reload round-trip
    ckpt_dir = tmp_dir / "ckpt"
    ckpt_zip = save_atomic_checkpoint(
        ckpt_dir,
        stage="sft",
        step=25,
        adapter_config={"r": 32, "lora_alpha": 64, "base_model_name_or_path": BASE_MODEL},
        adapter_bytes=b"mock-adapter-safetensors",
        merger_bytes=b"mock-merger-safetensors",
        optimizer_bytes=b"mock-optimizer",
        scheduler_bytes=b"mock-scheduler",
        rng_bytes=b"mock-rng",
        cursor={"epoch": 0, "sample_offset": 1600, "loss": 0.42, "is_best": True, "complete": False},
        metrics_jsonl='{"stage":"sft","step":25,"loss":0.42}\n',
    )
    loaded = load_resume_checkpoint(ckpt_zip)
    assert loaded["cursor"]["stage"] == "sft" and loaded["cursor"]["step"] == 25
    assert loaded["adapter_bytes"] == b"mock-adapter-safetensors"
    latest = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf8"))
    assert latest["sha256"] == file_sha256(ckpt_zip)

    return {
        "dry_run_ok": True,
        "hybrid_counts": counts,
        "a100_80_cfg": cfg80,
        "a100_40_cfg": cfg40,
        "grpo_sample_loss": round(loss_val, 6),
        "grpo_sample_kl": round(kl_val, 6),
        "checkpoint_sha256": latest["sha256"],
    }


def _save_torch_state_bytes(obj: Any) -> bytes:
    import io
    import torch

    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _load_torch_state_bytes(raw: bytes) -> Any:
    import io
    import torch

    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)


def reassemble_chunked_file(dest_path: Path) -> bool:
    """Reassemble a chunked upload (`<name>.parts.json` + `.part###`) and verify its SHA-256."""
    meta_path = dest_path.with_name(dest_path.name + ".parts.json")
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    parts = [dest_path.parent / p for p in meta["parts"]]
    tmp_path = dest_path.with_name(dest_path.name + ".reassembling")
    with tmp_path.open("wb") as out_fh:
        for part_path in parts:
            if not part_path.is_file():
                raise FileNotFoundError(f"Missing uploaded chunk: {part_path}")
            with part_path.open("rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
    expected_sha = str(meta.get("sha256") or "")
    actual_sha = file_sha256(tmp_path)
    if expected_sha and actual_sha != expected_sha:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Chunked upload SHA-256 mismatch for {dest_path.name}: {actual_sha} != {expected_sha}")
    tmp_path.replace(dest_path)
    for part_path in parts:
        part_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    return True


def _split_large_export(path: Path, *, max_chunk_bytes: int = 200 * 1024 * 1024) -> Optional[List[Dict[str, Any]]]:
    """Split a large export (>250 MiB) into <=200 MiB chunks for reliable Colab CLI downloads."""
    if not path.is_file() or path.stat().st_size <= int(max_chunk_bytes * 1.25):
        return None
    parts: List[Dict[str, Any]] = []
    idx = 0
    with path.open("rb") as in_fh:
        while True:
            buf = in_fh.read(max_chunk_bytes)
            if not buf:
                break
            part_name = f"{path.name}.part{idx:03d}"
            part_path = path.with_name(part_name)
            part_path.write_bytes(buf)
            parts.append({"filename": part_name, "sha256": sha256(buf).hexdigest(), "size_bytes": len(buf)})
            idx += 1
    path.unlink(missing_ok=True)
    return parts


def _export_gguf_and_mmproj(
    merged_dir: Path,
    export_dir: Path,
    cal_prompts: Sequence[str],
    *,
    deskforge_4b: bool = False,
    export_mmproj: bool = True,
) -> Dict[str, Any]:
    """Stage 3: Convert merged BF16 Qwen3.5 -> GGUF (+ optional mmproj-f16) + quantized GGUF."""
    export_dir.mkdir(parents=True, exist_ok=True)
    llama_dir = Path("/content/llama.cpp")
    if not llama_dir.is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    gguf_py = llama_dir / "gguf-py"
    if gguf_py.is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(gguf_py)], check=False)

    convert_py = llama_dir / "convert_hf_to_gguf.py"
    exported_files: List[Path] = []

    if deskforge_4b:
        bf16_gguf = export_dir / "DeskForge-Qwen3.5-4B-Stop-BF16.gguf"
        q4_gguf = export_dir / "DeskForge-Qwen3.5-4B-Stop-Q4_K_M.gguf"
        q8_gguf = export_dir / "DeskForge-Qwen3.5-4B-Stop-Q8_0.gguf"
        if export_mmproj:
            mmproj_gguf = export_dir / "mmproj-DeskForge-Qwen3.5-4B-Stop-F16.gguf"
            subprocess.run(
                [sys.executable, str(convert_py), str(merged_dir), "--mmproj", "--outfile", str(mmproj_gguf), "--outtype", "f16"],
                check=True,
            )
            exported_files.append(mmproj_gguf)

        quant_bin = shutil.which("llama-quantize") or str(llama_dir / "build/bin/llama-quantize")
        if not Path(quant_bin).is_file() and shutil.which("cmake"):
            try:
                subprocess.run(
                    [
                        "cmake",
                        "-S", str(llama_dir),
                        "-B", str(llama_dir / "build"),
                        "-DGGML_CUDA=OFF",
                        "-DLLAMA_BUILD_TESTS=OFF",
                        "-DLLAMA_BUILD_EXAMPLES=OFF",
                        "-DLLAMA_BUILD_SERVER=OFF",
                    ],
                    check=True,
                )
                subprocess.run(
                    ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j"],
                    check=True,
                )
            except subprocess.SubprocessError as exc:
                print(f"[export] Could not build llama-quantize ({exc}); falling back to Q8_0 GGUF.", flush=True)

        if Path(quant_bin).is_file():
            subprocess.run(
                [sys.executable, str(convert_py), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
                check=True,
            )
            subprocess.run([str(quant_bin), str(bf16_gguf), str(q4_gguf), "Q4_K_M"], check=True)
            exported_files.append(q4_gguf)
            bf16_gguf.unlink(missing_ok=True)
        else:
            subprocess.run(
                [sys.executable, str(convert_py), str(merged_dir), "--outfile", str(q8_gguf), "--outtype", "q8_0"],
                check=True,
            )
            exported_files.append(q8_gguf)
    else:
        bf16_gguf = export_dir / "cua-9b-bf16.gguf"
        mmproj_gguf = export_dir / "cua-9b-mmproj-f16.gguf"

        subprocess.run(
            [sys.executable, str(convert_py), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
            check=True,
        )
        if export_mmproj:
            subprocess.run(
                [sys.executable, str(convert_py), str(merged_dir), "--mmproj", "--outfile", str(mmproj_gguf), "--outtype", "f16"],
                check=True,
            )
            exported_files.append(mmproj_gguf)

        quant_bin = shutil.which("llama-quantize") or str(llama_dir / "build/bin/llama-quantize")
        imatrix_bin = shutil.which("llama-imatrix") or str(llama_dir / "build/bin/llama-imatrix")

        if Path(quant_bin).is_file():
            imatrix_path = export_dir / "cua-9b.imatrix"
            cal_txt = export_dir / "calibration.txt"
            cal_txt.write_text("\n\n".join(cal_prompts[:256]), encoding="utf8")
            if Path(imatrix_bin).is_file():
                subprocess.run(
                    [imatrix_bin, "-m", str(bf16_gguf), "-f", str(cal_txt), "-o", str(imatrix_path), "-ngl", "99"],
                    check=True,
                )
            for qtype, fname in (("IQ3_XXS", "cua-9b-UD-IQ3_XXS.gguf"), ("IQ3_XS", "cua-9b-IQ3_XS.gguf")):
                out_q = export_dir / fname
                cmd = [quant_bin]
                if imatrix_path.is_file():
                    cmd.extend(["--imatrix", str(imatrix_path)])
                cmd.extend([str(bf16_gguf), str(out_q), qtype])
                subprocess.run(cmd, check=True)
                exported_files.append(out_q)
            bf16_gguf.unlink(missing_ok=True)
        else:
            exported_files.append(bf16_gguf)

    manifest_entries: List[Dict[str, Any]] = []
    for f in exported_files:
        if not f.is_file():
            continue
        full_sha = file_sha256(f)
        full_size = f.stat().st_size
        parts = _split_large_export(f)
        entry: Dict[str, Any] = {"filename": f.name, "sha256": full_sha, "size_bytes": full_size}
        if parts:
            entry["parts"] = parts
        manifest_entries.append(entry)

    manifest = {
        "created_utc": utc_now(),
        "deskforge_4b": deskforge_4b,
        "export_mmproj": export_mmproj,
        "files": manifest_entries,
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def run_colab_training() -> None:
    """Entrypoint executed inside a newly allocated Colab A100 runtime."""
    os.chdir("/content")
    # Arm hard release watchdog (3h10m) in case host disconnects permanently.
    try:
        from google.colab import runtime as colab_runtime

        watchdog = threading.Timer(WATCHDOG_UNASSIGN_SECONDS, colab_runtime.unassign)
        watchdog.daemon = True
        watchdog.start()
    except ImportError:
        pass

    start_mono = time.monotonic()
    auth_file = Path("/content/cua.auth")
    hf_token = ""
    try:
        if auth_file.is_file():
            hf_token = auth_file.read_text(encoding="ascii").strip()
    finally:
        auth_file.unlink(missing_ok=True)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    bundle_path = Path("/content/cua_bundle.zip")
    reassemble_chunked_file(bundle_path)
    with zipfile.ZipFile(bundle_path) as z:
        z.extractall("/content")
    reassemble_chunked_file(Path("/content/resume_ckpt.zip"))
    sys.path.insert(0, "/content")

    # Tee stdout/stderr to /content/train.log so Windows host can mirror live logs cleanly.
    train_log_fh = open("/content/train.log", "a", encoding="utf8")
    _orig_out, _orig_err = sys.stdout, sys.stderr

    class _Tee:
        def __init__(self, primary, mirror):
            self._p = primary
            self._m = mirror

        def write(self, data):
            n = self._p.write(data)
            self._p.flush()
            self._m.write(data)
            self._m.flush()
            return n

        def flush(self):
            self._p.flush()
            self._m.flush()

    sys.stdout = _Tee(_orig_out, train_log_fh)
    sys.stderr = _Tee(_orig_err, train_log_fh)

    config = json.loads(Path("/content/run_config.json").read_text(encoding="utf8"))
    desk = config.get("deskforge_4b", False)
    model_id = "docling-project/DeskForge-Qwen3.5-4B" if desk else BASE_MODEL
    revision = {"revision": "72337e2fe9e8489ee324c40ea16da49d14b480ff"} if desk else {}
    allow_non_a100 = bool(config.get("allow_non_a100", False))

    # Install pinned deps & remove incompatible torchao
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "uninstall", "-y", "torchao"], check=False)
    subprocess.run(
        [*pip, "install", "-q", "-r", "/content/training/requirements.txt", "bitsandbytes==0.49.2"],
        check=True,
    )

    # Start background nvidia-smi logger
    gpu_csv = open("/content/gpu.csv", "w", encoding="utf8")
    gpu_mon = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv",
            "-l",
            "5",
        ],
        stdout=gpu_csv,
    )

    try:
        import torch
        from PIL import Image
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load as st_load, save as st_save
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

        from cua_protocol import RIL_SYSTEM_PROMPT, format_observation_text, parse_ril
        from training.cua_env import CuaEpisodeEnv, FAMILIES
        from training.deskforge_protocol import (
            DESKFORGE_SYSTEM_PROMPT,
            format_deskforge_prompt,
            parse_deskforge_action,
            prepare_deskforge_env,
            step_env_deskforge,
        )

        gpu_name = torch.cuda.get_device_name(0)
        total_gib = torch.cuda.get_device_properties(0).total_memory / float(2**30)
        hw = (
            detect_deskforge_precision(gpu_name, total_gib)
            if desk
            else detect_a100_precision(gpu_name, total_gib, allow_non_a100=allow_non_a100)
        )
        print(f"[worker] GPU={gpu_name} ({total_gib:.1f} GiB) -> {json.dumps(hw)}", flush=True)

        seed = int(config.get("seed", 217))
        torch.manual_seed(seed)
        random.seed(seed)
        torch.set_float32_matmul_precision("high")

        dataset_dir = Path("/content/dataset")
        ds_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf8")) if (dataset_dir / "manifest.json").is_file() else {}
        protocol = str(config.get("protocol") or ds_manifest.get("protocol") or "ril-v1")
        is_deskforge_native = bool(desk and protocol == "deskforge-pyautogui-v1")
        freeze_vision = bool(config["freeze_vision"]) if config.get("freeze_vision") is not None else bool(desk)
        default_sys_prompt = DESKFORGE_SYSTEM_PROMPT if is_deskforge_native else RIL_SYSTEM_PROMPT
        print(
            f"[worker] protocol={protocol} · deskforge_4b={desk} · native={is_deskforge_native} · freeze_vision={freeze_vision}",
            flush=True,
        )

        train_rows = [json.loads(line) for line in (dataset_dir / "train.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
        dev_rows = [json.loads(line) for line in (dataset_dir / "dev.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
        if config.get("smoke"):
            train_rows = train_rows[:16]

        print(f"[worker] loading {model_id} {revision}", flush=True)
        processor = AutoProcessor.from_pretrained(model_id, **revision)
        processor.tokenizer.padding_side = "left"

        load_kwargs: Dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",
        }
        if not desk and hw["sft_quant"] == "nf4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        base_model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **revision, **load_kwargs)
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

        # Fail closed if Qwen3.5 3:1 hybrid layers do not match!
        all_names = [n for n, _ in base_model.named_modules()]
        hybrid_counts = assert_qwen35_hybrid_coverage(all_names, require_vision=not freeze_vision)
        print(f"[worker] Verified Qwen3.5 full-hybrid coverage: {json.dumps(hybrid_counts)}", flush=True)

        lora_r = int(config.get("lora_r") or (16 if desk else 32))
        lora_alpha = int(config.get("lora_alpha") or (lora_r * 2))
        if freeze_vision:
            target_modules_re = QWEN35_LANGUAGE_TARGET_REGEX
        else:
            vision_regex = QWEN35_VISION_UPPER_REGEX
            if desk:
                if base_model.config.vision_config.depth != 24:
                    raise RuntimeError("Unexpected DeskForge vision encoder")
                vision_regex = vision_regex.replace("2[1-6]", "1[89]|2[0-3]")
            target_modules_re = f"(?:{QWEN35_LANGUAGE_TARGET_REGEX})|(?:{vision_regex})"

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=target_modules_re,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        merger_params = []
        lora_params = []
        for name, param in model.named_parameters():
            if freeze_vision and "visual." in name:
                param.requires_grad_(False)
            elif (not freeze_vision) and QWEN35_MERGER_PREFIX in name:
                param.requires_grad_(True)
                merger_params.append(param)
            elif param.requires_grad:
                lora_params.append(param)
        model.print_trainable_parameters()

        ckpt_dir = Path("/content/ckpt")
        stop_file = Path("/content/stop.flag")
        metrics_lines: List[str] = []
        resume_cursor: Dict[str, Any] = {"stage": "sft", "step": 0, "sample_offset": 0, "best_dev": -1.0}
        resume_zip = Path("/content/resume_ckpt.zip")
        resumed = load_resume_checkpoint(resume_zip) if resume_zip.is_file() else None
        if resumed:
            resume_cursor = resumed["cursor"]
            set_peft_model_state_dict(model, st_load(resumed["adapter_bytes"]))
            if resumed["merger_bytes"] and not freeze_vision:
                merger_sd = st_load(resumed["merger_bytes"])
                own = dict(model.named_parameters())
                for k, v in merger_sd.items():
                    if k in own:
                        own[k].data.copy_(v.to(own[k].device, own[k].dtype))
            metrics_lines = [l for l in resumed["metrics_jsonl"].splitlines() if l.strip()]
            print(f"[worker] Resumed from {resume_cursor['stage']} step={resume_cursor['step']}", flush=True)

        def _extract_merger_bytes() -> bytes:
            if freeze_vision:
                return b""
            sd = {n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if QWEN35_MERGER_PREFIX in n}
            return st_save(sd) if sd else b""

        sft_ref_bytes: bytes = resumed["sft_ref_bytes"] if (resumed and resumed.get("sft_ref_bytes")) else b""

        def _capture_snapshot(opt, sched) -> Dict[str, Any]:
            adapter_sd = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}
            rng_state = {
                "py": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            }
            return {
                "adapter_config": lora_cfg.to_dict(),
                "adapter_bytes": st_save(adapter_sd),
                "merger_bytes": _extract_merger_bytes(),
                "sft_ref_bytes": sft_ref_bytes,
                "optimizer_bytes": _save_torch_state_bytes(opt.state_dict() if opt is not None else {}),
                "scheduler_bytes": _save_torch_state_bytes(sched.state_dict() if sched is not None else {}),
                "rng_bytes": _save_torch_state_bytes(rng_state),
                "metrics_jsonl": "\n".join(metrics_lines) + ("\n" if metrics_lines else ""),
            }

        def _flush_ckpt(stage: str, step: int, opt, sched, extra_cursor: Dict[str, Any]) -> None:
            extra_cursor.update(deskforge_4b=desk, model_id=model_id, **revision)
            snap = _capture_snapshot(opt, sched)
            save_atomic_checkpoint(
                ckpt_dir,
                stage=stage,
                step=step,
                adapter_config=snap["adapter_config"],
                adapter_bytes=snap["adapter_bytes"],
                merger_bytes=snap["merger_bytes"],
                sft_ref_bytes=snap["sft_ref_bytes"],
                optimizer_bytes=snap["optimizer_bytes"],
                scheduler_bytes=snap["scheduler_bytes"],
                rng_bytes=snap["rng_bytes"],
                cursor=extra_cursor,
                metrics_jsonl=snap["metrics_jsonl"],
            )

        def _should_flush_early() -> bool:
            return stop_file.is_file() or (time.monotonic() - start_mono >= WALL_FLUSH_SECONDS)

        def _encode_sft_example(row: Dict[str, Any]) -> Dict[str, Any]:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": row.get("system", default_sys_prompt)}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]},
            ]
            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            target_raw = row.get("target_action") or row["target_ril"]
            target_text = target_raw + processor.tokenizer.eos_token
            with Image.open(dataset_dir / row["image"]) as im:
                rgb = im.convert("RGB")
                prompt_batch = processor(text=[prompt_text], images=[rgb], return_tensors="pt")
                full_batch = processor(text=[prompt_text + target_text], images=[rgb], return_tensors="pt")
            prompt_len = int(prompt_batch["input_ids"].shape[1])
            labels = torch.tensor([build_sft_labels(full_batch["input_ids"][0].tolist(), prompt_len)], dtype=torch.long)
            full_batch["labels"] = labels
            return {k: v.to("cuda") for k, v in full_batch.items()}

        # ---------------- STAGE 1: SFT WARMUP ----------------
        run_stage = str(config.get("stage", "all"))
        sft_epochs = float(config.get("sft_epochs", 2.0 if desk else 1.5))
        sft_base_lr = float(config.get("sft_lr") or (3e-5 if desk else 1e-4))
        total_sft_samples = max(1, int(len(train_rows) * sft_epochs))
        eff_batch = hw["sft_micro_batch"] * hw["sft_grad_accum"]
        total_sft_steps = 4 if config.get("smoke") else max(1, total_sft_samples // eff_batch)
        save_every_sft = 2 if config.get("smoke") else int(config.get("save_every_sft", 25))

        if run_stage in ("all", "sft") and resume_cursor.get("stage", "sft") == "sft":
            param_groups = [{"params": lora_params, "lr": sft_base_lr}]
            if merger_params:
                param_groups.append({"params": merger_params, "lr": 0.2 * sft_base_lr})
            opt = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)
            if resumed and resume_cursor.get("stage") == "sft":
                opt.load_state_dict(_load_torch_state_bytes(resumed["optimizer_bytes"]))
                rng_blob = _load_torch_state_bytes(resumed["rng_bytes"])
                random.setstate(rng_blob["py"])
                torch.set_rng_state(rng_blob["torch"])

            start_step = int(resume_cursor.get("step", 0))
            sample_offset = int(resume_cursor.get("sample_offset", 0))
            model.train()
            for step in range(start_step + 1, total_sft_steps + 1):
                lr_lora = cosine_warmup_lr(step - 1, total_sft_steps, sft_base_lr, warmup_ratio=0.05)
                opt.param_groups[0]["lr"] = lr_lora
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = 0.2 * lr_lora
                opt.zero_grad(set_to_none=True)
                loss_acc = 0.0
                for _ in range(eff_batch):
                    row = train_rows[sample_offset % len(train_rows)]
                    sample_offset += 1
                    batch = _encode_sft_example(row)
                    out = model(**batch)
                    if desk and (not torch.isfinite(out.loss) or "pixel_values" not in batch):
                        raise RuntimeError("Invalid multimodal loss or missing screenshot")
                    loss = out.loss / float(eff_batch)
                    loss.backward()
                    loss_acc += float(loss.item())
                torch.nn.utils.clip_grad_norm_(lora_params + merger_params, 1.0)
                opt.step()
                rec = {"stage": "sft", "step": step, "loss": round(loss_acc, 5), "lr": round(lr_lora, 7)}
                metrics_lines.append(json.dumps(rec))
                print(f"[sft] {json.dumps(rec)}", flush=True)
                if step == 1 or step % save_every_sft == 0 or step == total_sft_steps or _should_flush_early():
                    _flush_ckpt(
                        "sft",
                        step,
                        opt,
                        None,
                        {
                            "protocol": protocol,
                            "freeze_vision": freeze_vision,
                            "sample_offset": sample_offset,
                            "loss": round(loss_acc, 5),
                            "is_best": step == total_sft_steps,
                            "complete": run_stage == "sft" and step == total_sft_steps,
                        },
                    )
                    if _should_flush_early():
                        print("[CUA_WORKER_FLUSHED] SFT wall/stop flush complete.", flush=True)
                        return

        if run_stage == "sft":
            print("[CUA_WORKER_COMPLETE] supervised stage finished", flush=True)
            return
        # Gate every transition into RL, including direct GRPO and legacy resumes.
        gate = resume_cursor.get("promotion", {})
        smoke = bool(config.get("smoke"))
        active_gate_thresholds = DESKFORGE_PROMOTION_GATE if is_deskforge_native else SFT_PROMOTION_GATE
        grpo_cfg = DESKFORGE_GRPO_DEFAULTS if is_deskforge_native else GRPO_DEFAULTS
        previously_passed = (
            resume_cursor["stage"] == "grpo"
            and gate.get("passed")
            and gate.get("smoke") == smoke
            and gate.get("thresholds") == active_gate_thresholds
            and check_sft_promotion_gate(gate.get("metrics", {}), thresholds=active_gate_thresholds)[0]
        )
        if run_stage in ("all", "grpo") and not previously_passed:
            import base64
            import io

            @torch.inference_mode()
            def predict(prompt, image):
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": default_sys_prompt}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                ]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                src = dataset_dir / image if isinstance(image, str) else io.BytesIO(base64.b64decode(image.jpeg_b64))
                with Image.open(src) as im:
                    inputs = processor(text=[text], images=[im.convert("RGB")], return_tensors="pt").to("cuda")
                seq = model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=grpo_cfg["max_new_tokens"],
                )
                return processor.tokenizer.decode(
                    seq[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
                ).strip()

            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            try:
                if run_stage == "grpo" and not resumed:
                    raise ValueError("Direct GRPO requires a trained checkpoint")
                if is_deskforge_native:
                    gate = evaluate_deskforge_sft(dev_rows, predict, smoke=smoke)
                else:
                    gate = evaluate_sft(dev_rows, predict, smoke=smoke)
            except Exception as exc:
                gate = {"passed": False, "reasons": [f"{type(exc).__name__}: {exc}"]}
            finally:
                model.config.use_cache = False
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
            metrics_lines.append(json.dumps({"stage": "promotion", **gate}))
            print("[CUA_PROMOTION] " + json.dumps(gate), flush=True)
            if not gate["passed"]:
                print("[CUA_PROMOTION_FAILED] RL blocked.", flush=True)
                return

        # Freeze vision stack before Stage 2 GRPO so ViT embeddings stay fixed & cacheable.
        for name, param in model.named_parameters():
            if "visual." in name:
                param.requires_grad_(False)

        # Preserve frozen Stage 1 SFT reference adapter weights for KL anchor across resumes!
        if sft_ref_bytes:
            sft_ref_sd = {k: v.detach().cpu().clone() for k, v in st_load(sft_ref_bytes).items()}
        else:
            sft_ref_sd = {k: v.detach().cpu().contiguous().clone() for k, v in get_peft_model_state_dict(model).items()}
            sft_ref_bytes = st_save(sft_ref_sd)

        # ---------------- STAGE 2: DAPO-STABILIZED GRPO / RLVR ----------------
        default_grpo_updates = 40 if is_deskforge_native else 180
        grpo_updates = 4 if config.get("smoke") else int(config.get("grpo_updates", default_grpo_updates))
        save_every_grpo = 2 if config.get("smoke") else int(config.get("save_every_grpo", 10))
        group_size = 4 if config.get("smoke") else int(grpo_cfg["group_size"])
        prompts_per_upd = 2 if config.get("smoke") else int(grpo_cfg["prompts_per_update"])
        real_df_train_rows = [r for r in train_rows if r.get("source") == "deskforge_pair"] if is_deskforge_native else []
        last_opt = None

        if run_stage in ("all", "grpo") and resume_cursor.get("stage", "sft") in ("sft", "grpo"):
            trainable_lang = [p for p in model.parameters() if p.requires_grad]
            opt_rl = torch.optim.AdamW(trainable_lang, lr=grpo_cfg["lr"], weight_decay=0.01, fused=True)
            last_opt = opt_rl
            start_rl = int(resume_cursor.get("step", 0)) if resume_cursor.get("stage") == "grpo" else 0
            if resumed and resume_cursor.get("stage") == "grpo":
                opt_rl.load_state_dict(_load_torch_state_bytes(resumed["optimizer_bytes"]))

            for upd in range(start_rl + 1, grpo_updates + 1):
                lr_rl = cosine_warmup_lr(
                    upd - 1, grpo_updates, grpo_cfg["lr"], warmup_ratio=grpo_cfg["warmup_ratio"]
                )
                opt_rl.param_groups[0]["lr"] = lr_rl
                opt_rl.zero_grad(set_to_none=True)

                non_zero_groups = 0
                total_loss_val = 0.0
                total_kl_val = 0.0
                mean_r_acc = 0.0

                for p_idx in range(prompts_per_upd):
                    fam = FAMILIES[(upd * prompts_per_upd + p_idx) % len(FAMILIES)]
                    ep_seed = seed * 10000 + upd * 100 + p_idx
                    group_rewards: List[float] = []
                    # Each rollout stores a list of multimodal turns: (mm_kwargs_cpu, seq_cpu, resp_ids, old_lps, prompt_len)
                    group_trajectories: List[List[Tuple[Dict[str, Any], Any, List[int], List[float], int]]] = []

                    import base64 as _b64
                    from io import BytesIO as _BIO

                    # Roll out G independent closed-loop trajectories from identical initial state
                    # Disable grad checkpointing & enable KV cache during generation for fast rollouts.
                    model.eval()
                    model.gradient_checkpointing_disable()
                    model.config.use_cache = True
                    try:
                        use_real_df_pair = bool(is_deskforge_native and real_df_train_rows and p_idx < 2)
                        if use_real_df_pair:
                            pair_row = real_df_train_rows[(upd * 2 + p_idx) % len(real_df_train_rows)]
                            messages = [
                                {"role": "system", "content": [{"type": "text", "text": DESKFORGE_SYSTEM_PROMPT}]},
                                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pair_row["prompt"]}]},
                            ]
                            p_txt = processor.apply_chat_template(
                                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                            )
                            with Image.open(dataset_dir / pair_row["image"]) as _im:
                                im_rgb = _im.convert("RGB")
                            inputs = processor(text=[p_txt], images=[im_rgb], return_tensors="pt").to("cuda")
                            prompt_len = int(inputs["input_ids"].shape[1])
                            mm_extras = {
                                k: v.detach().cpu()
                                for k, v in inputs.items()
                                if k not in ("input_ids", "attention_mask", "mm_token_type_ids")
                            }
                            subkind = pair_row.get("subkind", "")
                            gt_box = pair_row.get("gt_box")
                            for _g in range(group_size):
                                with torch.no_grad():
                                    gen = model.generate(
                                        **inputs,
                                        use_cache=True,
                                        max_new_tokens=grpo_cfg["max_new_tokens"],
                                        do_sample=True,
                                        temperature=grpo_cfg["temperature"],
                                        top_p=grpo_cfg["top_p"],
                                        return_dict_in_generate=True,
                                        output_logits=True,
                                    )
                                seq = gen.sequences[0]
                                resp_ids = seq[prompt_len:].tolist()
                                pred_text = processor.tokenizer.decode(resp_ids, skip_special_tokens=True).strip()
                                try:
                                    act = parse_deskforge_action(pred_text)
                                except (SyntaxError, TypeError, ValueError):
                                    r_val = -0.5
                                else:
                                    if subkind == "after_stop":
                                        r_val = 2.0 if act.op == "done" else -1.0
                                    elif act.op == "done":
                                        r_val = -0.75  # premature stop on uncompleted screen
                                    elif act.op == "click" and gt_box and act.x is not None and act.y is not None:
                                        x1, y1, x2, y2 = gt_box
                                        r_val = 1.5 if (x1 <= act.x <= x2 and y1 <= act.y <= y2) else -0.3
                                    else:
                                        r_val = -0.3
                                old_lps = [
                                    float(torch.log_softmax(raw_logit[0].float(), dim=-1)[tok_id].item())
                                    for raw_logit, tok_id in zip(gen.logits, resp_ids)
                                ]
                                group_rewards.append(r_val)
                                group_trajectories.append([(mm_extras, seq.detach().cpu(), resp_ids, old_lps, prompt_len)])
                        else:
                            for _g in range(group_size):
                                env = CuaEpisodeEnv(split="train", family=fam, seed=ep_seed, backend="sim")
                                if is_deskforge_native:
                                    prepare_deskforge_env(env)
                                history_lines: List[str] = []
                                traj_turns: List[Tuple[Dict[str, Any], Any, List[int], List[float], int]] = []
                                ep_return = 0.0
                                try:
                                    while not env.done:
                                        obs = env.observe()
                                        if is_deskforge_native:
                                            obs_text = format_deskforge_prompt(obs.goal, history_lines)
                                        else:
                                            obs_text = format_observation_text(obs, include_ui=True)
                                        messages = [
                                            {"role": "system", "content": [{"type": "text", "text": default_sys_prompt}]},
                                            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": obs_text}]},
                                        ]
                                        p_txt = processor.apply_chat_template(
                                            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                                        )
                                        im = Image.open(_BIO(_b64.b64decode(obs.frame.jpeg_b64))).convert("RGB")
                                        inputs = processor(text=[p_txt], images=[im], return_tensors="pt").to("cuda")
                                        prompt_len = int(inputs["input_ids"].shape[1])
                                        with torch.no_grad():
                                            gen = model.generate(
                                                **inputs,
                                                use_cache=True,
                                                max_new_tokens=grpo_cfg["max_new_tokens"],
                                                do_sample=True,
                                                temperature=grpo_cfg["temperature"],
                                                top_p=grpo_cfg["top_p"],
                                                return_dict_in_generate=True,
                                                output_logits=True,
                                            )
                                        seq = gen.sequences[0]
                                        resp_ids = seq[prompt_len:].tolist()
                                        pred_text = processor.tokenizer.decode(resp_ids, skip_special_tokens=True).strip()
                                        if is_deskforge_native:
                                            _, rb, _ = step_env_deskforge(
                                                env,
                                                pred_text,
                                                history_lines=history_lines,
                                                token_count=len(resp_ids),
                                                extra_overclick_penalty=0.25,
                                            )
                                        else:
                                            _, rb, _ = env.step(pred_text, token_count=len(resp_ids))
                                        ep_return += rb.total
                                        # Compute old_lps from raw unwarped gen.logits so step-0 importance ratio == 1.0!
                                        old_lps = [
                                            float(torch.log_softmax(raw_logit[0].float(), dim=-1)[tok_id].item())
                                            for raw_logit, tok_id in zip(gen.logits, resp_ids)
                                        ]
                                        mm_extras = {
                                            k: v.detach().cpu()
                                            for k, v in inputs.items()
                                            if k not in ("input_ids", "attention_mask", "mm_token_type_ids")
                                        }
                                        traj_turns.append((mm_extras, seq.detach().cpu(), resp_ids, old_lps, prompt_len))
                                finally:
                                    env.close()
                                group_rewards.append(ep_return)
                                group_trajectories.append(traj_turns)
                    finally:
                        model.config.use_cache = False
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

                    advs = grpo_group_advantages(group_rewards)
                    if advs is None:
                        continue
                    non_zero_groups += 1
                    mean_r_acc += sum(group_rewards) / len(group_rewards)

                    def _turn_logps(mm_extras_cpu, seq_cpu, resp_ids, prompt_len):
                        seq_gpu = seq_cpu.unsqueeze(0).to("cuda")
                        attn = torch.ones_like(seq_gpu)
                        mm_gpu = {k: v.to("cuda") for k, v in mm_extras_cpu.items()}
                        logits = model(input_ids=seq_gpu, attention_mask=attn, use_cache=False, **mm_gpu).logits[
                            0, prompt_len - 1 : -1
                        ].float()
                        toks = torch.tensor(resp_ids, device="cuda")
                        return torch.log_softmax(logits, dim=-1).gather(1, toks[:, None]).squeeze(1)

                    # Compute reference logprobs with frozen Stage 1 SFT adapter
                    model.train()
                    cur_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                    ref_lps_all: List[List[List[float]]] = []
                    set_peft_model_state_dict(model, sft_ref_sd)
                    with torch.no_grad():
                        for traj_turns in group_trajectories:
                            traj_refs: List[List[float]] = []
                            for mm_cpu, seq_cpu, resp_ids, _, prompt_len in traj_turns:
                                if not resp_ids:
                                    traj_refs.append([])
                                    continue
                                traj_refs.append(_turn_logps(mm_cpu, seq_cpu, resp_ids, prompt_len).tolist())
                            ref_lps_all.append(traj_refs)
                    set_peft_model_state_dict(model, cur_sd)

                    for traj_turns, traj_refs, adv in zip(group_trajectories, ref_lps_all, advs):
                        turn_scale = float(max(1, prompts_per_upd * group_size * max(1, len(traj_turns))))
                        for (mm_cpu, seq_cpu, resp_ids, old_lps, prompt_len), ref_lps in zip(traj_turns, traj_refs):
                            if not resp_ids:
                                continue
                            new_lp = _turn_logps(mm_cpu, seq_cpu, resp_ids, prompt_len).unsqueeze(0)
                            old_lp = torch.tensor([old_lps], device="cuda", dtype=torch.float32)
                            ref_lp = torch.tensor([ref_lps], device="cuda", dtype=torch.float32)
                            mask = torch.ones_like(new_lp)
                            loss, kl = dapo_grpo_torch_loss(
                                new_lp,
                                old_lp,
                                ref_lp,
                                torch.tensor([adv], device="cuda"),
                                mask,
                                eps_low=grpo_cfg["eps_low"],
                                eps_high=grpo_cfg["eps_high"],
                                kl_beta=grpo_cfg["kl_beta"],
                            )
                            (loss / turn_scale).backward()
                            total_loss_val += float(loss.item()) / max(1, len(traj_turns))
                            total_kl_val += float(kl.item()) / max(1, len(traj_turns))

                if non_zero_groups > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_lang, 1.0)
                    opt_rl.step()
                rec = {
                    "stage": "grpo",
                    "step": upd,
                    "non_zero_groups": non_zero_groups,
                    "mean_reward": round(mean_r_acc / max(1, non_zero_groups), 4),
                    "loss": round(total_loss_val / max(1, non_zero_groups * group_size), 5),
                    "kl": round(total_kl_val / max(1, non_zero_groups * group_size), 5),
                }
                metrics_lines.append(json.dumps(rec))
                print(f"[grpo] {json.dumps(rec)}", flush=True)

                if upd == 1 or upd % save_every_grpo == 0 or upd == grpo_updates or _should_flush_early():
                    is_final = (upd == grpo_updates) and (not config.get("export_gguf"))
                    _flush_ckpt(
                        "grpo",
                        upd,
                        opt_rl,
                        None,
                        {
                            "protocol": protocol,
                            "freeze_vision": freeze_vision,
                            "promotion": gate,
                            "loss": rec["loss"],
                            "dev_score": rec["mean_reward"],
                            "is_best": True,
                            "complete": is_final,
                        },
                    )
                    if _should_flush_early():
                        print("[CUA_WORKER_FLUSHED] GRPO wall/stop flush complete.", flush=True)
                        return

        # ---------------- STAGE 3: MERGE & GGUF/MMPROJ EXPORT ----------------
        # Capture pre-merge PEFT/merger/optimizer snapshot BEFORE merge_and_unload() destroys PEFT wrappers!
        pre_merge_snapshot = _capture_snapshot(last_opt, None)
        exp_manifest: Optional[Dict[str, Any]] = None
        if config.get("export_gguf", True):
            merged_dir = Path("/content/merged_deskforge_4b" if desk else "/content/merged_9b")
            merged = model.merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            processor.save_pretrained(merged_dir)
            cal_prompts = [r["prompt"] for r in train_rows[:256]]
            exp_manifest = _export_gguf_and_mmproj(
                merged_dir,
                Path("/content/exports"),
                cal_prompts,
                deskforge_4b=desk,
                export_mmproj=not freeze_vision,
            )
            print(f"[export] Complete: {json.dumps(exp_manifest)}", flush=True)

        # Final completion checkpoint using pre-merge snapshot (no PEFT/AdamW access after merge_and_unload!)
        write_export_completion_checkpoint(
            ckpt_dir,
            stage="export" if config.get("export_gguf", True) else "grpo",
            step=grpo_updates,
            pre_merge_snapshot=pre_merge_snapshot,
            export_manifest=exp_manifest,
        )
        print("[CUA_WORKER_COMPLETE] All stages finished.", flush=True)
    finally:
        gpu_mon.terminate()
        try:
            gpu_mon.wait(timeout=10)
        except subprocess.TimeoutExpired:
            gpu_mon.kill()
        gpu_csv.close()
        sys.stdout = _orig_out
        sys.stderr = _orig_err
        train_log_fh.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen3.5-9B Real-Time CUA Colab A100 Worker.")
    parser.add_argument("--dry-run-local", action="store_true", help="Run CPU-only local verification checks.")
    args = parser.parse_args(argv)
    if args.dry_run_local:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            res = dry_run_local(Path(tmp))
            print(json.dumps(res, indent=2), flush=True)
        return 0
    run_colab_training()
    return 0


def entrypoint():
    # colab exec -f runs in the notebook kernel, whose argv belongs to Jupyter.
    # Returning normally also avoids IPython treating SystemExit(0) as an error.
    if Path(sys.argv[0]).name in {"colab_kernel_launcher.py", "ipykernel_launcher.py"} or "ipykernel" in sys.modules:
        print("[worker] Colab kernel detected, starting training", flush=True)
        run_colab_training()
        return
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
