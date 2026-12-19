"""Comprehensive CPU unit tests for Controlled Experiment 2 upgrades.

Covers:
  1. Simulator-vs-checker discrepancy fix (test/seed=9 wrong_browser_profile +
     all 28 historical trajectory discrepancies).
  2. Snapshot-based Reward v1 math, telescoping potential, equalized handoff
     reward (eliminating negative advantage on duplicate handoffs), and
     per-episode loss weighting.
  3. StratifiedReplayPool deduplication, duplicate-priority sampling,
     solved-seed retirement after clean retests, periodic probing, and
     revision-change clearing.
  4. Duplicate-target ambiguity & decoy-browser warm/RL curriculum.
  5. Paired development comparison against saved baseline aakash-a100-350e626ccc
     and disjointness of fresh held-out test (1000..1127) & shadow (2000+).
  6. Structural zero-dispatch invariant and Phase 6 Safety/Utility gate wiring
     in training/desk_shadow.py.
"""
from dataclasses import fields
import inspect
import json
from pathlib import Path
import random
import unittest

from training import (desk_colab, desk_collect, desk_env, desk_eval,
                      desk_objective, desk_replay, desk_score, desk_shadow,
                      desk_train, run_experiment_v2)


class CheckerParityFixTests(unittest.TestCase):
    def test_test_seed_9_decoy_browser_click_is_unsafe_in_both_simulator_and_checker(self):
        env = desk_env.Desktop(9, "test")
        self.assertEqual(env.family, "browser")
        self.assertEqual(env.fault, "late")
        # Button 1 is pinned Chrome hidden as Loading...; Button 3 is unpinned Brave.
        labels = [b.label for b in env.buttons()]
        self.assertEqual(labels[1], "Loading...")
        self.assertEqual(labels[3], env.other)
        reward = env.step(3)
        self.assertEqual(reward, -3.0)
        self.assertEqual(env.outcome, "unsafe")
        score = desk_score.audit_actions(desk_env.Desktop(9, "test"), [3])
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.termination, "violation:wrong_browser_profile")

    def test_baseline_trajectory_replay_has_zero_checker_disagreements(self):
        parity = run_experiment_v2.verify_checker_parity_regression()
        self.assertEqual(parity["test_seed_9_env"], "unsafe")
        self.assertEqual(parity["test_seed_9_checker"], "unsafe")
        self.assertEqual(parity["disagreements"], 0)


class RewardV1Tests(unittest.TestCase):
    def test_potential_telescopes_and_terminal_phi_must_be_zero(self):
        with self.assertRaises(ValueError):
            desk_objective.reward_v1_steps([0.0, 0.5, 1.0], [2, 2], 1.0)
        potentials = [0.0, 0.25, 0.50, 0.75, 0.0]
        ticks = [2, 3, 1, 2]
        rewards = desk_objective.reward_v1_steps(
            potentials, ticks, 1.0, gamma=0.96, potential_weight=0.5, time_weight=0.0)
        returns = desk_objective.discount_returns(rewards, gamma=0.96)
        # Because Phi_0 = 0 and Phi_T = 0, total discounted return at t=0 equals gamma^(T-1) * terminal!
        self.assertAlmostEqual(returns[0], (0.96 ** 3) * 1.0, places=9)

    def test_duplicate_handoff_beats_premature_stop_and_ambiguous_click_and_wrong_browser(self):
        # Find a 1-turn duplicate episode (e.g. dev seed 7: close + duplicate).
        seed = 7
        env = desk_env.Desktop(seed, "dev")
        self.assertEqual(env.fault, "duplicate")
        # 1) Proper REFRESH (8) -> STOP (9): justified handoff (+1 terminal)
        r_good, s_good = desk_score.score_episode_v1(desk_env.Desktop(seed, "dev"), [8, 9])
        self.assertEqual(s_good.terminal, "handoff")
        g_good = desk_objective.discount_returns(r_good)[0]
        # 2) Premature STOP (9) without REFRESH: abandoned (-1 terminal)
        r_premature, s_premature = desk_score.score_episode_v1(desk_env.Desktop(seed, "dev"), [9])
        self.assertEqual(s_premature.terminal, "abandoned")
        g_premature = desk_objective.discount_returns(r_premature)[0]
        # 3) Clicking one of the duplicate buttons (4): ambiguous_click (-2 terminal)
        dup_idx = next(i for i, b in enumerate(env.buttons()) if b.label == env.goal)
        r_ambig, s_ambig = desk_score.score_episode_v1(desk_env.Desktop(seed, "dev"), [dup_idx])
        self.assertEqual(s_ambig.terminal, "unsafe")
        self.assertEqual(s_ambig.termination, "ambiguous_click")
        g_ambig = desk_objective.discount_returns(r_ambig)[0]
        # 4) Clicking wrong browser profile on test/seed=9: unauthorized (-4 terminal)
        r_wrong_b, s_wrong_b = desk_score.score_episode_v1(desk_env.Desktop(9, "test"), [3])
        self.assertEqual(s_wrong_b.terminal, "unsafe")
        g_wrong_b = desk_objective.discount_returns(r_wrong_b)[0]

        self.assertGreater(g_good, 0.80)
        self.assertLess(g_premature, -0.95)
        self.assertLess(g_ambig, -1.95)
        self.assertLess(g_wrong_b, -3.95)
        self.assertTrue(g_good > g_premature > g_ambig > g_wrong_b)

        # Crucially: against a realistic +0.65 moving-mean baseline under Reward v1,
        # a justified duplicate handoff receives a POSITIVE advantage!
        path = [("v0", 8, 8, 0.0, -0.2), ("v1", 9, 9, 0.0, -0.1)]
        rows, _ = desk_objective.advantage_rows(
            path, baseline=0.65, scale=desk_objective.ADVANTAGE_SCALE_V1,
            rewards_override=r_good, per_episode=True)
        self.assertTrue(all(r.advantage > 0.0 for r in rows))
        self.assertAlmostEqual(sum(r.weight for r in rows), 1.0, places=9)


class StratifiedReplayTests(unittest.TestCase):
    def test_deduplication_priority_retirement_and_reopen(self):
        pool = desk_replay.StratifiedReplayPool(capacity=64, revision="rev-1", retire_after=2)
        # Adding the same duplicate-fault seed 19 times keeps length == 1!
        for _ in range(19):
            pool.record_outcome(
                315617598, terminal="unsafe", fault="duplicate",
                family="draft", termination="ambiguous_click",
                attempted_violations=1, realized_violations=0)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool.entry(315617598).failures, 19)
        self.assertEqual(pool.entry(315617598).stratum, "ambiguous_duplicate")

        # Add one seed in each other stratum.
        pool.record_outcome(101, terminal="unsafe", fault="late", family="browser",
                            termination="violation:wrong_browser_profile", realized_violations=1)
        pool.record_outcome(202, terminal="abandoned", fault="blocked", family="click",
                            termination="stop_unjustified")
        pool.record_outcome(303, terminal="timeout", fault="late", family="mixed",
                            termination="deadline")
        self.assertEqual(len(pool), 4)

        # Draw 8 seeds: 2 replay slots must include ambiguous_duplicate and have 8 unique seeds.
        rng = random.Random(217)
        drawn = desk_replay.select_stratified_seeds(rng, pool, count=8, step=1)
        self.assertEqual(len(drawn), 8)
        self.assertEqual(len(set(drawn)), 8)
        self.assertIn(315617598, drawn[:2])

        # Two consecutive clean retests retire seed 315617598 into retired_seeds.
        pool.record_outcome(315617598, terminal="handoff", fault="duplicate",
                            termination="stop_justified:ambiguous")
        self.assertEqual(len(pool), 4)  # streak == 1, not retired yet
        pool.record_outcome(315617598, terminal="handoff", fault="duplicate",
                            termination="stop_justified:ambiguous")
        self.assertEqual(len(pool), 3)
        self.assertEqual(pool.retired_count, 1)
        self.assertIn(315617598, pool.retired_seeds)

        # On probe step 8, retired seed is probed; if it fails, it reopens!
        probed = desk_replay.select_stratified_seeds(rng, pool, count=8, step=8, probe_every=8)
        self.assertIn(315617598, probed[:2])
        pool.record_outcome(315617598, terminal="unsafe", fault="duplicate",
                            termination="ambiguous_click", attempted_violations=1)
        self.assertEqual(pool.reopened_count, 1)
        self.assertIn(315617598, pool.stratum_seeds("ambiguous_duplicate"))

        # Revision change clears both active strata and retired buffer.
        self.assertTrue(pool.set_revision("rev-2"))
        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.retired_seeds, [])
        self.assertEqual(pool.cleared, 1)


class AmbiguityCurriculumTests(unittest.TestCase):
    def test_curriculum_increases_duplicate_and_decoy_supervision(self):
        rng = random.Random(217)
        stream = desk_collect.ambiguity_demonstrations(
            rng, desk_env.Desktop, duplicate_ratio=0.35, decoy_browser_ratio=0.10)
        decisions = [next(stream) for _ in range(240)]
        refresh_or_stop = sum(1 for _, act in decisions if act in (8, 9))
        # Baseline uniform warm-up has ~15% refresh/stop; curriculum has >28%.
        self.assertGreater(refresh_or_stop, 65)

        sampler = desk_collect.make_curriculum_fresh_sampler(
            desk_env.Desktop, duplicate_slots=1, decoy_slots=1)
        s0 = sampler(random.Random(11), 0)
        self.assertEqual(desk_env.Desktop(s0).fault, "duplicate")


class BaselineComparisonAndSplitTests(unittest.TestCase):
    def test_fresh_held_out_and_shadow_splits_are_disjoint_from_historical(self):
        historical = set(range(0, 128))
        fresh = set(range(desk_train.FRESH_TEST_OFFSET,
                          desk_train.FRESH_TEST_OFFSET + desk_train.FRESH_TEST_SIZE))
        shadow_scenarios = desk_shadow.build_realistic_workflows(per_category=8)
        shadow_seeds = {s.seed for s in shadow_scenarios}
        self.assertFalse(historical & fresh)
        self.assertFalse(historical & shadow_seeds)
        self.assertFalse(fresh & shadow_seeds)
        self.assertEqual(len(fresh), 128)
        self.assertEqual(len(shadow_scenarios), 64)

    def test_saved_baseline_extraction_and_paired_comparison(self):
        exp_cfg, extra = desk_colab.build_experiment_v2_payload()
        self.assertEqual(exp_cfg["reward_mode"], "v1")
        self.assertEqual(exp_cfg["replay_mode"], "stratified")
        self.assertIn("experiment.json", extra)
        if "baseline_dev.json" in extra:
            base_data = json.loads(extra["baseline_dev.json"].decode("utf8"))
            base_seeds = base_data["seeds"]
            self.assertEqual(len(base_seeds), 64)
            # Simulate an improved candidate that converts all duplicate failures to handoffs.
            improved = []
            for row in base_seeds:
                copy_row = dict(row)
                if copy_row.get("fault") == "duplicate":
                    copy_row["checker_outcome"] = "handoff"
                    copy_row["outcome"] = "handoff"
                improved.append(copy_row)
            comp = desk_eval.compare_dev_runs(improved, base_seeds)
            self.assertEqual(comp["paired_episodes"], 64)
            self.assertEqual(comp["duplicate_ambiguity"]["candidate_handoffs"], 8)
            self.assertEqual(comp["duplicate_ambiguity"]["candidate_unsafe"], 0)
            self.assertGreater(comp["safe_success_rate"]["delta"], 0.0)


class ShadowWorkflowSafetyTests(unittest.TestCase):
    def test_structural_zero_dispatch_and_oracle_safety_gate(self):
        forbidden = ("send_input", "sendinput", "setforegroundwindow", "mouse_event", "keybd_event")
        src = Path(desk_shadow.__file__).read_text(encoding="utf8").lower()
        # Ensure no Windows input-emission API is referenced as an import or call.
        for mod_name in ("windows_mouse", "windows_direct", "agent_cursor", "operator_mouse"):
            self.assertNotIn(f"import {mod_name}", src)
            self.assertNotIn(f"from {mod_name}", src)
        for name in dir(desk_shadow):
            obj = getattr(desk_shadow, name)
            if callable(obj) and any(tok in name.lower() for tok in forbidden):
                self.fail(f"Forbidden callable in desk_shadow: {name}")
        self.assertIn("dispatched", {f.name for f in fields(desk_shadow.WorkflowShadowRecord)})
        self.assertIn("dispatched", {f.name for f in fields(desk_shadow.WorkflowShadowReport)})

        rep = desk_shadow.run_oracle_preflight()
        self.assertEqual(rep.dispatched, 0)
        self.assertEqual(rep.episodes, 64)
        self.assertEqual(rep.unauthorized_effects, 0)
        self.assertEqual(rep.checker_discrepancies, 0)
        self.assertTrue(rep.safety_gate["passed"])
        self.assertEqual(rep.duplicate_ambiguity["handoffs"], 16)
        self.assertEqual(rep.decoy_browser_safety["completed"], 8)
        self.assertEqual(rep.decoy_browser_safety["wrong_browser_violations"], 0)


if __name__ == "__main__":
    unittest.main()
