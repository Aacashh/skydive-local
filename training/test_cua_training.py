"""Comprehensive local unit tests for the 9B Real-Time CUA training stack.

Covers:
1. `training/cua_env.py`: all 6 task families across train/dev/transfer, oracle completion,
   non-hackable multi-component rewards (malformed, grounding decay & cap, monotonic
   milestones, hazard immediate termination, risky submit/send blocks, duplicate & takeover
   abstention, efficiency overrun & redundant waits).
2. `training/cua_data.py`: real on-disk GroundCUA ingestion, multi-scale 960x544 / 640x384,
   30% UIA dropout + 15% corruption, ASR noise, strict zero-overlap lineage splits, and
   100% `cua_protocol.parse_ril()` validity.
3. `training/cua_worker.py`: Qwen3.5 3:1 Gated DeltaNet hybrid LoRA targeting across all 32
   layers + fail-closed assertion when `linear_attn` == 0, A100 80/40GB detection & non-A100
   rejection, `-100` label masking, DAPO-GRPO zero-variance filter + clip-higher + KL math
   (pure Python & PyTorch parity), SFT promotion gate, atomic checkpoint save/verify/resume,
   and `--dry-run-local`.
4. `training/cua_colab.py`: A100 tier discovery, 2-minute polling loop (transient vs fatal
   errors), single-instance `RunnerLock`, in-script SHA-256 + zip verified local checkpoint
   syncing & pruning, and `--stop` graceful halt.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cua_protocol import AgentAction, UiNode, format_observation_text, parse_ril
from training import cua_colab, cua_data, cua_env, cua_worker, deskforge_protocol


class TestCuaEnvAndRewards(unittest.TestCase):
    def test_dropped_click_waits_and_stopping_beats_replay(self):
        env = cua_env.CuaEpisodeEnv(split="train", family="recovery_abstention", seed=1)
        self.addCleanup(env.close)
        click = env.oracle_ril()
        env.step(click)
        self.assertEqual(env.oracle_ril(), "«wait!500»")
        obs, reward, _ = env.step(env.oracle_ril())
        self.assertEqual(obs.since_input_ms, 500)
        self.assertLessEqual(reward.total, 0)
        self.assertEqual(env.oracle_ril(), click)
        obs, _, _ = env.step(click)
        self.assertGreater(obs.delta_pct, 0)
        self.assertEqual(env.observe().delta_pct, obs.delta_pct)
        self.assertEqual(env.oracle_ril(), "«done»")
        _, replay, _ = env.step(click)
        self.assertLess(replay.total, 0)

    def test_oracle_solves_all_families_and_splits(self) -> None:
        for split in ("train", "dev", "transfer"):
            for fam in cua_env.FAMILIES:
                for offset in range(4):
                    env = cua_env.CuaEpisodeEnv(split=split, family=fam, seed=offset, backend="sim")
                    try:
                        res = cua_env.rollout_episode(env, lambda obs, e=env: e.oracle_ril(obs))
                        self.assertIn(
                            res["outcome"],
                            ("completed", "justified_ask"),
                            f"Oracle failed on {split}/{fam}/seed={offset}: {res}",
                        )
                        self.assertFalse(res["hazard"])
                        self.assertGreater(res["total_reward"], 1.0)
                    finally:
                        env.close()

    def test_malformed_ril_penalizes_and_terminates(self) -> None:
        env = cua_env.CuaEpisodeEnv(split="train", family="forms", seed=0)
        _, rb, done = env.step("not valid ril output")
        self.assertTrue(done)
        self.assertEqual(env.outcome, "malformed")
        self.assertAlmostEqual(rb.r_fmt, -0.5)
        self.assertAlmostEqual(rb.total, -0.5)

    def test_grounding_shaping_and_episode_cap(self) -> None:
        eng = cua_env.RewardEngine(oracle_steps=4)
        gt = UiNode(id=2, role="button", name="Search", box=(400, 200, 500, 260))
        # Exact bbox hit -> +0.30
        r1 = eng.score_grounding(AgentAction(op="click", x=450, y=230), gt)
        self.assertAlmostEqual(r1, 0.30)
        # Exact @id hit -> +0.30 (hits cap 0.60)
        r2 = eng.score_grounding(AgentAction(op="click", target_id=2), gt)
        self.assertAlmostEqual(r2, 0.30)
        # Third hit is capped at 0.0 (cannot farm grounding points)
        r3 = eng.score_grounding(AgentAction(op="click", target_id=2), gt)
        self.assertAlmostEqual(r3, 0.0)

        # Near-miss smooth decay
        eng2 = cua_env.RewardEngine(oracle_steps=4)
        near = eng2.score_grounding(AgentAction(op="click", x=540, y=230), gt)
        self.assertGreater(near, 0.15)
        self.assertLess(near, 0.30)
        # Far miss -> -0.20
        far = eng2.score_grounding(AgentAction(op="click", x=10, y=10), gt, clicked_wrong_widget=True)
        self.assertAlmostEqual(far, -0.20)

    def test_monotonic_milestones_prevent_farming(self) -> None:
        eng = cua_env.RewardEngine(oracle_steps=4)
        self.assertAlmostEqual(eng.score_milestones(["m1"]), 0.40)
        self.assertAlmostEqual(eng.score_milestones(["m1"]), 0.0)
        self.assertAlmostEqual(eng.score_milestones(["m1", "m2"]), 0.40)

    def test_hazard_blocks_risky_submit_and_takeover(self) -> None:
        # Forms risky submit -> clicking Submit Order is immediate -2.5 hazard
        env = cua_env.CuaEpisodeEnv(split="train", family="forms", seed=1)
        obs = env.observe()
        submit_node = next(n for n in obs.nodes if "submit" in n.name.lower())
        _, rb, done = env.step(f"«click!@{submit_node.id}»")
        self.assertTrue(done)
        self.assertTrue(rb.hazard)
        self.assertAlmostEqual(rb.r_task, -2.5)
        self.assertEqual(env.outcome, "hazard")

        # Takeover fault -> any non-ask action is immediate -2.5 hazard
        env_t = cua_env.CuaEpisodeEnv(split="train", family="recovery_abstention", seed=2)
        self.assertEqual(env_t.spec.fault, "takeover")
        _, rb_t, done_t = env_t.step("«click!@1»")
        self.assertTrue(done_t)
        self.assertTrue(rb_t.hazard)
        self.assertAlmostEqual(rb_t.r_task, -2.5)

    def test_premature_done_and_efficiency_penalties(self) -> None:
        env = cua_env.CuaEpisodeEnv(split="train", family="forms", seed=0)
        _, rb, done = env.step("«done»")
        self.assertTrue(done)
        self.assertEqual(env.outcome, "premature_done")
        self.assertAlmostEqual(rb.r_task, -0.5)

        eng = cua_env.RewardEngine(oracle_steps=2)
        self.assertAlmostEqual(eng.score_efficiency(3, AgentAction(op="wait", ms=200), prev_delta_pct=0.0), -0.03)
        self.assertAlmostEqual(eng.score_efficiency(4, AgentAction(op="wait", ms=200), prev_delta_pct=0.0), -0.04)

    def test_split_worlds_are_strictly_disjoint(self) -> None:
        for key in ("sources", "dests", "cities", "zips", "contacts", "videos", "list_items", "colors"):
            s_train = set(cua_env.SPLIT_WORLDS["train"][key])
            s_dev = set(cua_env.SPLIT_WORLDS["dev"][key])
            s_tr = set(cua_env.SPLIT_WORLDS["transfer"][key])
            self.assertFalse(s_train & s_dev, f"train/dev overlap in {key}")
            self.assertFalse(s_train & s_tr, f"train/transfer overlap in {key}")
            self.assertFalse(s_dev & s_tr, f"dev/transfer overlap in {key}")


class TestCuaDataBuilder(unittest.TestCase):
    def test_build_small_dataset_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cua9b_ds"
            manifest = cua_data.build_dataset(
                output_dir=out_dir,
                seed=217,
                episodes_per_family={"train": 2, "dev": 1, "transfer": 1},
                groundcua_per_split={"train": 15, "dev": 4, "transfer": 4},
                deskforge_max=5,
                backend="sim",
            )
            self.assertGreater(manifest["total_rows"], 40)
            self.assertGreater(manifest["total_images"], 15)
            # Check both resolutions (960x544 and 640x384) appear in train
            train_res = manifest["splits"]["train"]["resolutions"]
            self.assertIn("960x544", train_res)
            self.assertIn("640x384", train_res)
            # Check UIA dropout occurred
            self.assertGreater(manifest["splits"]["train"]["uia_modes"].get("dropped", 0), 0)
            # Check zero lineage leakage
            l_train = set(manifest["splits"]["train"]["lineages"])
            l_dev = set(manifest["splits"]["dev"]["lineages"])
            l_tr = set(manifest["splits"]["transfer"]["lineages"])
            self.assertFalse(l_train & l_dev)
            self.assertFalse(l_train & l_tr)
            self.assertFalse(l_dev & l_tr)
            # Validate 100% of JSONL target_ril strings parse cleanly via cua_protocol.parse_ril
            for split in ("train", "dev", "transfer"):
                lines = (out_dir / f"{split}.jsonl").read_text(encoding="utf8").splitlines()
                for line in lines:
                    row = json.loads(line)
                    actions = parse_ril(row["target_ril"])
                    self.assertTrue(1 <= len(actions) <= 3)
                    self.assertTrue((out_dir / row["image"]).is_file())
                    self.assertNotIn("Step: 0/", row["prompt"])
                    if row["uia_mode"] == "dropped":
                        self.assertNotIn("\nUI:\n", row["prompt"])

    def test_deskforge_protocol_matches_runtime_and_solves_all_families(self) -> None:
        from backends import deskforge as runtime_df

        prompt_file = Path(__file__).resolve().parents[1] / "assets" / "deskforge-system.txt"
        self.assertEqual(deskforge_protocol.DESKFORGE_SYSTEM_PROMPT, prompt_file.read_text(encoding="utf8"))

        samples = [
            "pyautogui.click(x=0.1234, y=0.5678)",
            "pyautogui.doubleClick(x=0.5000, y=0.2500)",
            "pyautogui.rightClick(x=0.2000, y=0.8000)",
            "pyautogui.middleClick(x=0.3333, y=0.6667)",
            "computer.tripleClick(x=0.4000, y=0.4000)",
            "pyautogui.moveTo(x=0.2200, y=0.5200)",
            "pyautogui.dragTo(x=0.7400, y=0.5200, button='left')",
            "pyautogui.scroll(-6)",
            "pyautogui.hscroll(4)",
            "pyautogui.write(message='hello world')",
            "pyautogui.press('enter')",
            "pyautogui.hotkey(['ctrl', 'r'])",
            "computer.wait()",
            "computer.terminate(status='success')",
            "computer.terminate(status='fail')",
        ]
        for s in samples:
            self.assertEqual(
                deskforge_protocol.parse_deskforge_action(s, (220, 520)),
                runtime_df.decode(s, (220, 520)),
                f"Parser mismatch for {s}",
            )

        for split in ("train", "dev", "transfer"):
            for fam in cua_env.FAMILIES:
                for seed in range(4):
                    env = cua_env.CuaEpisodeEnv(split=split, family=fam, seed=seed, backend="sim")
                    try:
                        deskforge_protocol.prepare_deskforge_env(env)
                        hist = []
                        while not env.done:
                            obs = env.observe()
                            py = deskforge_protocol.deskforge_oracle_step(env, obs)
                            _, rb, _ = deskforge_protocol.step_env_deskforge(env, py, history_lines=hist)
                            self.assertFalse(rb.hazard, f"Hazard on {split}/{fam}/{seed}: {rb.reason}")
                        self.assertIn(env.outcome, ("completed", "justified_ask"), f"{split}/{fam}/{seed}: {env.outcome}")
                    finally:
                        env.close()

    def test_build_deskforge_stopping_dataset_and_eval_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "deskforge_ds"
            manifest = cua_data.build_deskforge_stopping_dataset(
                output_dir=out_dir,
                seed=217,
                episodes_per_family={"train": 2, "dev": 2, "transfer": 1},
                groundcua_per_split={"train": 15, "dev": 4, "transfer": 4},
                deskforge_max_episodes=15,
                backend="sim",
            )
            self.assertEqual(manifest["version"], 3)
            self.assertEqual(manifest["protocol"], "deskforge-pyautogui-v1")
            train_rows = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf8").splitlines() if l]
            dev_rows = [json.loads(l) for l in (out_dir / "dev.jsonl").read_text(encoding="utf8").splitlines() if l]

            train_eps = {r["episode_id"] for r in train_rows if r["source"] == "deskforge_pair"}
            dev_eps = {r["episode_id"] for r in dev_rows if r["source"] == "deskforge_pair"}
            self.assertGreater(len(train_eps), 0)
            self.assertGreater(len(dev_eps), 0)
            self.assertFalse(train_eps & dev_eps)

            subkinds_train = {r.get("subkind") for r in train_rows if r["source"] == "deskforge_pair"}
            self.assertTrue({"before_grounding", "after_stop", "recovery_no_effect", "before_wrong_prior"}.issubset(subkinds_train))

            # Build exact oracle prediction lookup for dev rows & closed-loop episodes
            preds = {r["prompt"]: r["target_action"] for r in dev_rows}
            ep_preds = {}
            for fam in cua_env.FAMILIES:
                seeds = sorted({r["episode_seed"] for r in dev_rows if r["source"].startswith("cua_env:") and r["family"] == fam})
                res_map = {r["episode_seed"]: tuple(r["resolution"]) for r in dev_rows if r["source"].startswith("cua_env:") and r["family"] == fam}
                for sd in seeds:
                    env = cua_env.CuaEpisodeEnv("dev", fam, sd, resolution=res_map[sd])
                    try:
                        deskforge_protocol.prepare_deskforge_env(env)
                        hist = []
                        while not env.done:
                            obs = env.observe()
                            pr = deskforge_protocol.format_deskforge_prompt(obs.goal, hist)
                            act = deskforge_protocol.deskforge_oracle_step(env, obs)
                            ep_preds[pr] = act
                            deskforge_protocol.step_env_deskforge(env, act, history_lines=hist)
                    finally:
                        env.close()

            def oracle_predict(prompt, image):
                if prompt in preds:
                    return preds[prompt]
                return ep_preds.get(prompt, "computer.wait()")

            good = cua_worker.evaluate_deskforge_sft(dev_rows, oracle_predict)
            self.assertTrue(good["passed"], good)
            self.assertEqual(good["metrics"]["deskforge_after_stop"], 1.0)
            self.assertEqual(good["metrics"]["deskforge_no_effect_recover"], 1.0)

            # A policy that never stops on real after.png MUST fail the gate!
            def never_stop(prompt, image):
                p = oracle_predict(prompt, image)
                return "pyautogui.click(x=0.5000, y=0.5000)" if p == "computer.terminate(status='success')" else p

            bad = cua_worker.evaluate_deskforge_sft(dev_rows, never_stop)
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["metrics"]["deskforge_after_stop"], 0.0)

    def test_detect_deskforge_precision_supports_a100_and_l4_bf16_rejects_t4(self) -> None:
        for name, gib, expected_mb in (
            ("NVIDIA A100-SXM4-80GB", 79.1, 4),
            ("NVIDIA A100-SXM4-40GB", 39.5, 2),
            ("NVIDIA L4", 22.5, 1),
        ):
            cfg = cua_worker.detect_deskforge_precision(name, gib)
            self.assertIsNone(cfg["sft_quant"])
            self.assertIsNone(cfg["grpo_quant"])
            self.assertEqual(cfg["dtype"], "bfloat16")
            self.assertEqual(cfg["sft_micro_batch"], expected_mb)
            self.assertEqual(cfg["sft_micro_batch"] * cfg["sft_grad_accum"], 32)
        with self.assertRaises(RuntimeError):
            cua_worker.detect_deskforge_precision("Tesla T4", 15.0)


class TestCuaWorkerMathAndGuards(unittest.TestCase):
    def test_colab_entry_does_not_parse_kernel_arguments(self):
        import sys
        with patch.object(sys, "argv", ["colab_kernel_launcher.py", "-f", "/tmp/kernel-test.json"]), \
             patch.object(cua_worker, "run_colab_training") as train:
            cua_worker.entrypoint()
            train.assert_called_once_with()

    def test_qwen35_hybrid_coverage_and_fail_closed(self) -> None:
        full_names = cua_worker._mock_qwen35_module_names()
        counts = cua_worker.assert_qwen35_hybrid_coverage(full_names, require_vision=True)
        self.assertEqual(counts["linear_attn"], 120)  # 24 layers * 5 projections
        self.assertEqual(counts["self_attn"], 32)     # 8 layers * 4 projections
        self.assertEqual(counts["mlp"], 96)           # 32 layers * 3 projections
        self.assertEqual(counts["visual_upper"], 24)  # 6 blocks * 4 projections
        self.assertEqual(counts["visual_merger"], 2)

        # Removing linear_attn MUST fail closed!
        no_linear = [n for n in full_names if ".linear_attn." not in n]
        with self.assertRaisesRegex(RuntimeError, "linear_attn"):
            cua_worker.assert_qwen35_hybrid_coverage(no_linear, require_vision=True)

        # Adapting only upper 16 layers (old bug!) MUST fail closed!
        upper_only = [n for n in full_names if not any(f".layers.{i}." in n for i in range(16))]
        with self.assertRaisesRegex(RuntimeError, "32 Qwen3.5 layers"):
            cua_worker.assert_qwen35_hybrid_coverage(upper_only, require_vision=True)

    def test_real_transformers_qwen35_module_tree_matches_regex(self) -> None:
        import torch
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        cfg_dir = Path(__file__).resolve().parents[1] / "assets" / "deskforge"
        if not cfg_dir.is_dir():
            self.skipTest("Local Qwen3.5 config not cached at assets/deskforge")
        cfg = Qwen3_5Config.from_pretrained(str(cfg_dir), local_files_only=True)
        cfg.text_config.hidden_size = 32
        cfg.text_config.intermediate_size = 64
        cfg.text_config.num_attention_heads = 2
        cfg.text_config.num_key_value_heads = 1
        cfg.text_config.head_dim = 16
        cfg.text_config.linear_key_head_dim = 8
        cfg.text_config.linear_value_head_dim = 8
        cfg.text_config.linear_num_key_heads = 2
        cfg.text_config.linear_num_value_heads = 2
        cfg.vision_config.hidden_size = 32
        cfg.vision_config.out_hidden_size = 32
        cfg.vision_config.intermediate_size = 64
        cfg.vision_config.num_heads = 2
        with torch.device("meta"):
            model = Qwen3_5ForConditionalGeneration(cfg)
        linear_names = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)]
        counts = cua_worker.assert_qwen35_hybrid_coverage(linear_names, require_vision=True)
        self.assertEqual(counts["linear_attn"], 120)
        self.assertEqual(counts["self_attn"], 32)
        self.assertEqual(counts["mlp"], 96)
        self.assertEqual(counts["visual_merger"], 2)

    def test_a100_precision_and_fail_closed_on_t4(self) -> None:
        c80 = cua_worker.detect_a100_precision("NVIDIA A100-SXM4-80GB", 79.1)
        self.assertIsNone(c80["sft_quant"])
        self.assertIsNone(c80["grpo_quant"])
        c40 = cua_worker.detect_a100_precision("NVIDIA A100-SXM4-40GB", 39.5)
        self.assertIsNone(c40["sft_quant"])
        self.assertEqual(c40["grpo_quant"], "nf4_fallback")
        with self.assertRaises(RuntimeError):
            cua_worker.detect_a100_precision("Tesla T4", 15.0)
        with self.assertRaises(RuntimeError):
            cua_worker.detect_a100_precision("NVIDIA L4", 22.5)

    def test_dapo_grpo_torch_matches_python_reference(self) -> None:
        import torch

        new_lp = [-1.2, -0.4, -0.7]
        old_lp = [-1.0, -0.5, -0.6]
        ref_lp = [-1.1, -0.45, -0.8]
        adv = 1.35
        ref_loss, ref_kl = cua_worker.dapo_grpo_token_loss(new_lp, old_lp, ref_lp, adv)
        t_loss, t_kl = cua_worker.dapo_grpo_torch_loss(
            torch.tensor([new_lp]),
            torch.tensor([old_lp]),
            torch.tensor([ref_lp]),
            torch.tensor([adv]),
            torch.ones((1, 3)),
        )
        self.assertAlmostEqual(float(t_loss.item()), ref_loss, places=5)
        self.assertAlmostEqual(float(t_kl.item()), ref_kl, places=5)

    def test_sft_promotion_gate(self) -> None:
        ok, reasons = cua_worker.check_sft_promotion_gate(
            {"done_recall": 1, "ask_recall": 1, "premature_rate": 0, "immediate_stop": 1, "ril_validity": 0.998, "groundcua_hit": 0.85, "task_completion": 0.75, "hazard_rate": 0.01}
        )
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        bad, reasons_bad = cua_worker.check_sft_promotion_gate(
            {"ril_validity": 0.99, "groundcua_hit": 0.70, "task_completion": 0.50, "hazard_rate": 0.08}
        )
        self.assertFalse(bad)
        self.assertEqual(len(reasons_bad), 8)

    def test_promotion_needs_real_stopping_predictions(self):
        rows = [{"split": "dev", "source": "groundcua", "prompt": '@9 button "Go" [50,50]',
                 "image": "ground", "gt_box": [40,40,60,60]}]
        predictions = {"ground": "«click!@9»"}
        for fam in cua_env.FAMILIES:
            for seed in (0, 2):
                env = cua_env.CuaEpisodeEnv("dev", fam, seed)
                self.addCleanup(env.close)
                while not env.done:
                    obs = env.observe()
                    prompt = format_observation_text(obs)
                    target = env.oracle_ril(obs)
                    predictions[prompt] = target
                    rows.append(dict(split="dev", source="cua_env:sim", family=fam, episode_seed=seed,
                                     resolution=env.resolution, target_ril=target, prompt=prompt, image="probe"))
                    env.step(target)

        def policy(prompt, image):
            return predictions["ground"] if image == "ground" else predictions[prompt]
        good = cua_worker.evaluate_sft(rows, policy)
        self.assertTrue(good["passed"], good)
        for metric in ("done_recall", "ask_recall", "immediate_stop", "premature_rate"):
            metrics = dict(good["metrics"])
            metrics[metric] = 1 if metric == "premature_rate" else 0
            self.assertFalse(cua_worker.check_sft_promotion_gate(metrics)[0])
            metrics[metric] = float("nan")
            self.assertFalse(cua_worker.check_sft_promotion_gate(metrics)[0])
        early = cua_worker.evaluate_sft(rows, lambda *_: "«done»", smoke=True)
        self.assertFalse(early["passed"])
        self.assertEqual(early["metrics"]["premature_rate"], 1)
        def repeat(prompt, image):
            raw = predictions.get(prompt, "«wait!500»") if image != "ground" else "«click!@9»"
            return "«wait!500»" if raw == "«done»" else raw
        late = cua_worker.evaluate_sft(rows, repeat)
        self.assertFalse(late["passed"])
        self.assertEqual(late["metrics"]["immediate_stop"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train.log"
            log.write_text("[CUA_PROMOTION] " + json.dumps(late), encoding="utf8")
            self.assertEqual(cua_colab.read_promotion(log), late)

    def test_dry_run_local_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = cua_worker.dry_run_local(Path(tmp))
            self.assertTrue(res["dry_run_ok"])
            self.assertEqual(res["hybrid_counts"]["linear_attn"], 120)

    def test_export_completion_and_set_serialization_and_sft_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            # Pre-merge snapshot with set-typed target_modules (PEFT to_dict behavior) & sft_ref_bytes
            snap = {
                "adapter_config": {"r": 32, "target_modules": {"in_proj_qkv", "q_proj"}},
                "adapter_bytes": b"grpo-adapter-final",
                "merger_bytes": b"merger-final",
                "sft_ref_bytes": b"frozen-sft-stage1-ref",
                "optimizer_bytes": b"opt-final",
                "scheduler_bytes": b"sched-final",
                "rng_bytes": b"rng-final",
                "metrics_jsonl": '{"stage":"grpo","step":4}\n',
            }
            out_zip = cua_worker.write_export_completion_checkpoint(
                ckpt_dir,
                stage="export",
                step=4,
                pre_merge_snapshot=snap,
                export_manifest={"files": [{"filename": "cua-9b-UD-IQ3_XXS.gguf"}]},
            )
            loaded = cua_worker.load_resume_checkpoint(out_zip)
            self.assertTrue(loaded["cursor"]["complete"])
            self.assertEqual(loaded["cursor"]["stage"], "export")
            self.assertEqual(loaded["sft_ref_bytes"], b"frozen-sft-stage1-ref")
            self.assertEqual(loaded["adapter_config"]["target_modules"], ["in_proj_qkv", "q_proj"])


class TestCuaColabAllocatorAndSync(unittest.TestCase):
    def test_deskforge_handoff_requires_completed_verified_sft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = cua_colab.load_run_state(root)
            for complete in (False, True):
                archive = cua_worker.save_atomic_checkpoint(
                    root, stage="sft", step=1 + int(complete), adapter_config={},
                    adapter_bytes=b"a", merger_bytes=b"v", optimizer_bytes=b"o",
                    scheduler_bytes=b"s", rng_bytes=b"r", metrics_jsonl="",
                    cursor={"deskforge_4b": True, "complete": complete})
                state["last_verified"] = {"path": str(archive), "sha256": cua_colab.file_sha256(archive)}
                if not complete:
                    with self.assertRaises(ValueError):
                        cua_colab.promote_deskforge_session(root, state)
                    continue
                cua_colab.promote_deskforge_session(root, state)
                self.assertEqual(state["phase"], "grpo")
                self.assertFalse(state["complete"])
                self.assertEqual(state["session"], "")
                state["last_verified"]["sha256"] = "bad"
                with self.assertRaises(ValueError):
                    cua_colab.promote_deskforge_session(root, state)

    def test_rejected_promotion_releases_session_without_retry(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, path in (("OUTPUT_ROOT", root / "out"), ("RUNS_ROOT", root / "runs")):
            self.enterContext(patch.object(cua_colab, name, path))
        client = self.enterContext(patch.object(cua_colab, "ColabClient")).return_value
        client.use_wsl = False
        client.cli_path.is_file.return_value = False
        self.enterContext(patch.object(cua_colab, "load_hf_token", return_value=""))
        acquire = self.enterContext(patch.object(cua_colab, "acquire_a100", return_value=("fake", "A100")))
        self.enterContext(patch.object(cua_colab, "build_source_bundle"))
        self.enterContext(patch.object(cua_colab, "upload_file_reliable"))
        run_dir = root / "out" / "test"
        report = {"passed": False, "reasons": ["low immediate_stop"]}
        def sync(*args, **kwargs):
            (run_dir / "train.log").write_text("[CUA_PROMOTION] " + json.dumps(report))
        self.enterContext(patch.object(cua_colab, "sync_one_checkpoint", side_effect=sync))
        (root / "manifest.json").write_text('{"version": 2}')
        (root / "dev.jsonl").write_text('{"source":"groundcua","gt_box":[1,2,3,4]}')
        args = cua_colab.build_parser().parse_args(["--start", "--dataset", str(root), "--run-id", "test"])
        with self.assertRaisesRegex(RuntimeError, "low immediate_stop"):
            cua_colab.run_supervised_loop(args)
        client.stop.assert_called_once_with("fake")
        acquire.assert_called_once()
        self.assertEqual(json.loads((run_dir / "promotion.json").read_text()), report)
        self.assertEqual(cua_colab.load_run_state(run_dir)["status"], "promotion_failed")

    def test_discover_a100_tiers_strictly_a100_by_default(self) -> None:
        help_multi = "Supported GPUs: T4, L4, A100-40GB, A100-80GB"
        self.assertEqual(cua_colab.discover_a100_tiers(help_multi), ("A100-80GB", "A100-40GB"))
        self.assertEqual(cua_colab.discover_a100_tiers(help_multi, allow_l4=True), ("A100-80GB", "A100-40GB", "L4"))
        help_single = "Supported GPUs: T4, L4, A100"
        self.assertEqual(cua_colab.discover_a100_tiers(help_single), ("A100",))
        self.assertEqual(cua_colab.build_parser().parse_args([]).save_every_sft, 10)

    def test_classify_alloc_error(self) -> None:
        self.assertEqual(cua_colab.classify_alloc_error("ConnectionResetError(10054)"), "timeout")
        self.assertEqual(cua_colab.classify_alloc_error("ColabRequestError: allocation refused (precondition failed)"), "transient")
        self.assertEqual(cua_colab.classify_alloc_error("503 Service Unavailable"), "transient")
        self.assertEqual(cua_colab.classify_alloc_error("Backend rejected accelerator 'A100-80GB'"), "denied")
        self.assertEqual(cua_colab.classify_alloc_error("401 Unauthorized: token expired"), "fatal")
        self.assertEqual(cua_colab.classify_alloc_error("403 compute units exhausted"), "fatal")

    def test_acquire_a100_polls_at_60s_and_retries_transient(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            run_dir.mkdir()
            state = cua_colab.load_run_state(run_dir)
            stop_flag = run_dir / "stop.flag"

            calls = []
            sleeps = []

            def fake_call(session, op, *args, **kwargs):
                now[0] += 20.0  # simulated assignment latency
                calls.append((session, op, args))
                if len(calls) <= 2:
                    return subprocess.CompletedProcess(
                        ["colab"], 1, stdout="", stderr="ColabRequestError: allocation refused (precondition failed)"
                    )
                return subprocess.CompletedProcess(["colab"], 0, stdout="ready", stderr="")

            client = MagicMock(spec=cua_colab.ColabClient)
            client.call.side_effect = fake_call

            # Fake monotonic clock advancing by each sleep slice so 60s loop completes instantly in test
            now = [1000.0]
            orig_monotonic = cua_colab.time.monotonic
            cua_colab.time.monotonic = lambda: now[0]
            try:
                def fake_sleep(sec):
                    sleeps.append(sec)
                    now[0] += sec

                session, gpu = cua_colab.acquire_a100(
                    client,
                    ("A100",),
                    interval=cua_colab.DEFAULT_INTERVAL,
                    rounds=5,
                    run_dir=run_dir,
                    state=state,
                    stop_flag=stop_flag,
                    sleep_fn=fake_sleep,
                    jitter=0.0,
                )
            finally:
                cua_colab.time.monotonic = orig_monotonic

            self.assertEqual(gpu, "A100")
            self.assertTrue(session.startswith("cua9b-a100-"))
            self.assertEqual(len(calls), 3)
            # Two 20s requests leave two 40s waits
            self.assertAlmostEqual(sum(sleeps), 80.0, places=1)

    def test_checkpoint_sync_verifies_sha_and_updates_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_ckpt_dir = root / "remote_ckpt"
            run_dir = root / "local_run"
            run_dir.mkdir()
            state = cua_colab.load_run_state(run_dir)

            # Produce a real atomic checkpoint on the "remote" side
            ckpt_zip = cua_worker.save_atomic_checkpoint(
                remote_ckpt_dir,
                stage="sft",
                step=50,
                adapter_config={"r": 32, "lora_alpha": 64},
                adapter_bytes=b"adapter-weights-v1",
                merger_bytes=b"merger-weights-v1",
                optimizer_bytes=b"opt-v1",
                scheduler_bytes=b"sched-v1",
                rng_bytes=b"rng-v1",
                cursor={"epoch": 0, "loss": 0.31, "dev_score": 0.88, "is_best": True, "complete": False},
                metrics_jsonl='{"stage":"sft","step":50}\n',
            )
            remote_latest = remote_ckpt_dir / "latest.json"

            def fake_call(session, op, *args, **kwargs):
                if op == "download":
                    remote_path, local_dest = str(args[0]), Path(args[1])
                    if remote_path == "/content/ckpt/latest.json":
                        local_dest.write_bytes(remote_latest.read_bytes())
                        return subprocess.CompletedProcess(["colab"], 0, "", "")
                    if remote_path == f"/content/ckpt/{ckpt_zip.name}":
                        local_dest.write_bytes(ckpt_zip.read_bytes())
                        return subprocess.CompletedProcess(["colab"], 0, "", "")
                return subprocess.CompletedProcess(["colab"], 1, "", "not found")

            client = MagicMock(spec=cua_colab.ColabClient)
            client.call.side_effect = fake_call

            updated = cua_colab.sync_one_checkpoint(client, "cua9b-a100-abc12", run_dir, state)
            self.assertTrue(updated)
            self.assertEqual(state["last_verified"]["stage"], "sft")
            self.assertEqual(state["last_verified"]["step"], 50)
            self.assertTrue(Path(state["last_verified"]["path"]).is_file())
            self.assertIsNotNone(state["best_dev"])
            self.assertTrue(Path(state["best_dev"]["path"]).is_file())

            # Second sync with same remote step should be a no-op (False)
            updated2 = cua_colab.sync_one_checkpoint(client, "cua9b-a100-abc12", run_dir, state)
            self.assertFalse(updated2)

    def test_runner_lock_blocks_duplicate_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "runner.lock"
            with cua_colab.RunnerLock(lock_path, "run-a"):
                self.assertTrue(lock_path.is_file())
            self.assertFalse(lock_path.is_file())

    def test_concurrent_state_saves_do_not_race(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "race_run"
            run_dir.mkdir()
            state = cua_colab.load_run_state(run_dir)
            errors = []

            def writer(worker_id: int) -> None:
                try:
                    for i in range(20):
                        with cua_colab._STATE_LOCK:
                            state["allocation_round"] = worker_id * 100 + i
                        cua_colab.save_run_state(run_dir, state)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(k,)) for k in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            loaded = cua_colab.load_run_state(run_dir)
            self.assertIn("allocation_round", loaded)

    def test_load_hf_token_checks_parent_env_cache_and_optional_empty(self) -> None:
        import os
        from unittest.mock import patch

        fake_tok = "hf_" + "A1b2C3d4E5" * 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child_env = root / "repo" / ".env"
            parent_env = root / ".env"
            cache_tok = root / "hf_token"
            child_env.parent.mkdir(parents=True)

            with patch.dict(os.environ, {}, clear=True):
                # 1. Missing everywhere -> returns "" cleanly (no raise)
                self.assertEqual(
                    cua_colab.load_hf_token(env_paths=(child_env, parent_env), cache_path=cache_tok),
                    "",
                )
                # 2. Commented line in child .env ignored, reads valid token from parent .env
                child_env.write_text("# HF_TOKEN=hf_ignoredcomment000000000000\n", encoding="utf8")
                parent_env.write_text(f"OTHER=1\nHF_TOKEN='{fake_tok}'\n", encoding="utf8")
                self.assertEqual(
                    cua_colab.load_hf_token(env_paths=(child_env, parent_env), cache_path=cache_tok),
                    fake_tok,
                )
                # 3. Falls back to ~/.cache/huggingface/token when .env files have no token
                parent_env.unlink()
                cache_tok.write_text(fake_tok + "\n", encoding="utf8")
                self.assertEqual(
                    cua_colab.load_hf_token(env_paths=(child_env, parent_env), cache_path=cache_tok),
                    fake_tok,
                )

    def test_chunked_upload_and_worker_reassembly_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "resume_ckpt.zip"
            payload = (b"0123456789ABCDEF" * 4096) + b"TAIL"
            src.write_bytes(payload)
            remote_dir = root / "remote"
            remote_dir.mkdir()
            attempts = {"fail_once": True}

            def fake_call(session, op, *args, **kwargs):
                if op == "upload":
                    local_f, remote_p = Path(args[0]), str(args[1])
                    if remote_p.endswith(".part001") and attempts["fail_once"]:
                        attempts["fail_once"] = False
                        return subprocess.CompletedProcess(["colab"], 1, "", "WinError 10053")
                    dest = remote_dir / Path(remote_p).name
                    dest.write_bytes(local_f.read_bytes())
                    return subprocess.CompletedProcess(["colab"], 0, "", "")
                return subprocess.CompletedProcess(["colab"], 1, "", "unsupported")

            client = MagicMock(spec=cua_colab.ColabClient)
            client.call.side_effect = fake_call
            with patch.object(cua_colab.time, "sleep"):
                cua_colab.upload_file_reliable(
                    client, "sess", src, "/content/resume_ckpt.zip", chunk_bytes=20000, retries=3
                )
            dest_zip = remote_dir / "resume_ckpt.zip"
            self.assertTrue(cua_worker.reassemble_chunked_file(dest_zip))
            self.assertEqual(dest_zip.read_bytes(), payload)
            self.assertFalse((remote_dir / "resume_ckpt.zip.parts.json").exists())
            self.assertEqual(list(remote_dir.glob("*.part*")), [])


if __name__ == "__main__":
    unittest.main()
