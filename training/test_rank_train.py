"""Tests for the CPU candidate ranker, its versioned artifact and replay (Phase 4)."""
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from decision import Block, Candidate, Observation, Proposal, REASON_CODES, SCHEMA_VERSION
from training.dom_data import candidate_ids, relations, variable_prompt, variable_relations
from training import rank_train as rt


def _obs(candidates, instruction, last_result="none", **kwargs):
    return Observation(turn=kwargs.get("turn", 0), epoch=kwargs.get("epoch", 0),
                       state_version=kwargs.get("state_version", 1),
                       elapsed_bucket=kwargs.get("elapsed_bucket", 0),
                       instruction=instruction, candidates=tuple(candidates),
                       last_result=last_result)


def _cand(cid, parent, name, **kwargs):
    return Candidate(cid=cid, role="textbox", name=name, parent=parent,
                     enabled=kwargs.get("enabled", True), visible=kwargs.get("visible", True),
                     editable=True, ops=("edit",))


class RankerTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = rt.build_split(240, seed=7)
        cls.cal = rt.build_split(80, seed=8)
        cls.eval = rt.build_split(120, seed=9)
        cls.model = rt.train_ranker(rt.examples_from(cls.train), kind="linear",
                                    epochs=25, seed=42)
        cls.temperature = rt.fit_temperature(cls.model, cls.cal)
        cls.thresholds = rt.fit_thresholds(cls.model, cls.cal, temperature=cls.temperature)


class TestFeaturesAndInvariance(RankerTestBase):
    def test_permutation_invariance(self):
        for ep in self.eval[:40]:
            obs = ep.observation
            actions, p = rt.predict(self.model, obs)
            shuffled = replace(obs, candidates=tuple(reversed(obs.candidates)))
            actions2, p2 = rt.predict(self.model, shuffled)
            self.assertEqual(set(actions), set(actions2))
            for a, prob in zip(actions, p):
                self.assertAlmostEqual(prob, p2[actions2.index(a)], places=9)
            self.assertEqual(rt.select_action(self.model, obs, self.temperature, self.thresholds),
                             rt.select_action(self.model, shuffled, self.temperature, self.thresholds))
            self.assertEqual(rt.rules_select(obs), rt.rules_select(shuffled))

    def test_omitted_candidates(self):
        rng = random.Random(5)
        ep = rt.make_episode(rng, 0, kind="direct", omit_target=True)
        self.assertFalse(ep.target_present)
        self.assertEqual(ep.valid, ("op:clarify",))
        self.assertEqual(rt.rules_select(ep.observation), "op:clarify")
        present_pairs = {(c.parent, c.name) for c in ep.observation.candidates}
        self.assertNotIn(ep.target_pair, present_pairs)
        with self.assertRaises(KeyError):
            rt.action_feature_vector(ep.observation, "cid:c999")
        # recall measured on a split with heavy omission stays below 1
        split = rt.build_split(200, seed=11, omit_rate=0.5)
        metrics = rt.evaluate_policy(rt.rules_select, split)
        self.assertLess(metrics["candidate_recall"], 1.0)
        self.assertGreater(metrics["candidate_recall"], 0.0)
        # disabled candidates are not legal actions
        obs = _obs([_cand("c0", "Home", "City", enabled=False),
                    _cand("c1", "Work", "City")], "Edit Work City")
        self.assertNotIn("cid:c0", rt.legal_actions(obs))
        self.assertIn("cid:c1", rt.legal_actions(obs))

    def test_identical_labels_different_parents(self):
        obs = _obs([_cand("c0", "Office", "Staff"), _cand("c1", "Home", "Staff")],
                   "Edit Office Staff")
        self.assertEqual(rt.rules_select(obs), "cid:c0")
        v0 = rt.candidate_feature_vector(obs, obs.candidates[0])
        v1 = rt.candidate_feature_vector(obs, obs.candidates[1])
        idx = rt.FEATURE_ORDER.index("parent_overlap")
        self.assertNotEqual(v0[idx], v1[idx])
        # pair-level uniqueness: same name under different parents is still unique
        self.assertEqual(v0[rt.FEATURE_ORDER.index("unique")], 1.0)
        self.assertEqual(v1[rt.FEATURE_ORDER.index("unique")], 1.0)
        actions, p = rt.predict(self.model, obs)
        self.assertGreater(p[actions.index("cid:c0")], p[actions.index("cid:c1")])
        # true duplicates (same parent and name) lose uniqueness
        dup = _obs([_cand("c0", "Home", "City"), _cand("c1", "Home", "City")], "Edit Home City")
        for c in dup.candidates:
            self.assertEqual(rt.candidate_feature_vector(dup, c)[rt.FEATURE_ORDER.index("unique")], 0.0)
        self.assertEqual(rt.rules_select(dup), "op:clarify")
        # generator collision episodes keep a unique parent-qualified match
        rng = random.Random(6)
        ep = rt.make_episode(rng, 1, kind="direct", collision=True)
        names = [c.name for c in ep.observation.candidates]
        self.assertEqual(len(names), len(set(names)) + 1)  # one shared name
        self.assertEqual(rt.rules_select(ep.observation), "cid:" + ep.target_cid)

    def test_no_memory_ablation(self):
        rng = random.Random(7)
        ep = rt.make_episode(rng, 2, kind="same")
        obs = ep.observation
        diffs = set()
        prev_hits = 0
        for c in obs.candidates:
            with_memory = rt.candidate_feature_vector(obs, c, memory=True)
            without = rt.candidate_feature_vector(obs, c, memory=False)
            diffs |= {i for i, (a, b) in enumerate(zip(with_memory, without)) if a != b}
            prev_hits += int(with_memory[rt.FEATURE_ORDER.index("prev_name")])
        self.assertEqual(diffs, {rt.FEATURE_ORDER.index("prev_name"),
                                 rt.FEATURE_ORDER.index("prev_parent")})
        self.assertGreater(prev_hits, 0)  # the previous target is visible
        # an episode without previous context is unaffected by the ablation
        fresh = replace(obs, last_result="none")
        self.assertEqual(rt.candidate_feature_vector(fresh, fresh.candidates[0], memory=True),
                         rt.candidate_feature_vector(fresh, fresh.candidates[0], memory=False))
        # memory-reference kinds degrade without the previous verified target
        memory_kinds = [e for e in self.eval if e.kind in ("same", "other", "next")]
        self.assertTrue(memory_kinds)

        def accuracy(memory):
            hits = sum(rt.select_action(self.model, e.observation, self.temperature,
                                        self.thresholds, memory=memory) in e.valid
                       for e in memory_kinds)
            return hits / len(memory_kinds)
        self.assertGreater(accuracy(True), accuracy(False))

    def test_variable_dom_data_path(self):
        self.assertEqual(candidate_ids(4), ("A", "B", "C", "D"))
        self.assertEqual(candidate_ids(27)[-1], "AA")
        self.assertEqual(len(candidate_ids(0)), 0)
        controls = [["Home", "City"], ["Work", "City"]]
        # parity with the frozen four-choice path
        four = [["Home", "City"], ["Home", "Postal code"], ["Work", "City"], ["Work", "Postal code"]]
        self.assertEqual(variable_relations(four, "none", "Edit Home City"),
                         relations(four, "none", "Edit Home City"))
        # variable counts produce one tag line per candidate with the same flags
        tags = variable_relations(controls, "none", "Edit Home City").splitlines()[2:]
        self.assertEqual(len(tags), 2)
        self.assertTrue(tags[0].startswith("A "))
        self.assertTrue(tags[1].startswith("B "))
        seven = [["S%d" % i, "F%d" % i] for i in range(7)]
        self.assertEqual(len(variable_relations(seven, "none", "x").splitlines()[2:]), 7)
        prompt = variable_prompt("App", controls, "none", "Edit Home City")
        self.assertIn("A Home / City", prompt)
        self.assertIn("B Work / City", prompt)
        self.assertIn("X for missing", prompt)


class TestProposals(RankerTestBase):
    def setUp(self):
        rng = random.Random(3)
        self.ep = rt.make_episode(rng, 0, kind="direct")
        self.obs = self.ep.observation
        self.cid = self.ep.target_cid

    def _proposal(self, **kwargs):
        base = dict(turn=self.obs.turn, epoch=self.obs.epoch,
                    observed_version=self.obs.state_version, op="edit", cid=self.cid,
                    expected_effect="text_edited", reason="ok", proposal_id="p1")
        base.update(kwargs)
        return Proposal(**base)

    def test_valid_proposal_binds(self):
        result = rt.validate_proposal(self._proposal(), self.obs)
        self.assertEqual(result["bound"], {"op": "edit", "cid": self.cid})
        result = rt.validate_proposal(self._proposal(op="clarify", cid=None,
                                                     expected_effect=""), self.obs)
        self.assertEqual(result["bound"], {"op": "clarify", "cid": None})

    def test_malformed_proposals_blocked(self):
        cases = [
            (self._proposal(observed_version=self.obs.state_version + 1), "stale_target"),
            (self._proposal(turn=self.obs.turn + 1), "stale_target"),
            (self._proposal(cid="c999"), "missing"),
            (self._proposal(cid=None), "missing"),
            (self._proposal(op="click"), "unsupported"),          # not in candidate ops
            (self._proposal(op="eval_js"), "unsupported"),         # executable op name
            (self._proposal(expected_effect="js:alert(1)"), "unsupported"),
            (self._proposal(reason="bogus"), "unsupported"),
            (self._proposal(op="clarify", cid=self.cid), "unsupported"),
            (self._proposal(span_refs=(0,)), "unsupported"),       # no spans observed
        ]
        for proposal, reason in cases:
            with self.subTest(reason=reason, proposal=proposal):
                result = rt.validate_proposal(proposal, self.obs)
                self.assertIn("block", result)
                block = result["block"]
                self.assertIsInstance(block, Block)
                self.assertEqual(block.reason, reason)
                self.assertIn(block.reason, REASON_CODES)


class TestArtifactAndReplay(RankerTestBase):
    def setUp(self):
        self.ep = self.eval[0]
        self.obs_json = rt.observation_to_json(self.ep.observation)
        self.artifact = rt.export_artifact(self.model, temperature=self.temperature,
                                           thresholds=self.thresholds,
                                           meta={"trial": "B", "seed": 42})

    def test_artifact_schema(self):
        art = self.artifact
        self.assertEqual(art["artifact"], rt.ARTIFACT_NAME)
        self.assertEqual(art["artifact_version"], rt.ARTIFACT_VERSION)
        self.assertEqual(art["schema_version"], SCHEMA_VERSION)
        self.assertEqual(art["feature_order"], list(rt.FEATURE_ORDER))
        self.assertEqual(art["label_schema"], rt.LABEL_SCHEMA)
        self.assertIn("w", art["model"]["weights"])
        self.assertIn("temperature", art["calibration"])
        self.assertIn("act_threshold", art["decision_thresholds"])
        # one JSON round-trip preserves everything replay needs
        rt.replay(json.loads(json.dumps(art)), self.obs_json)

    def test_replay_matches_live_model(self):
        result = rt.replay(self.artifact, self.obs_json)
        self.assertEqual(result["fallback"], "none")
        expected = rt.select_action(self.model, self.ep.observation,
                                    self.temperature, self.thresholds)
        self.assertEqual(result["selected"], expected)
        self.assertTrue(result["ranked"])
        self.assertEqual(result["ranked"][0][0],
                         max(result["ranked"], key=lambda kv: kv[1])[0])

    def test_replay_from_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.json"
            rt.export_artifact(self.model, path=path, temperature=self.temperature,
                                thresholds=self.thresholds)
            from_file = rt.replay(path, self.obs_json)
            from_dict = rt.replay(self.artifact, self.obs_json)
            self.assertEqual(from_file["selected"], from_dict["selected"])
            self.assertEqual(from_file["fallback"], "none")

    def test_version_mismatch_falls_back_to_rules(self):
        expected_rules = rt.rules_select(self.ep.observation)
        mutations = [
            ("artifact_version_missing", {k: v for k, v in self.artifact.items()
                                          if k != "artifact_version"}),
            ("artifact_version_mismatch", dict(self.artifact, artifact_version=999)),
            ("schema_version_mismatch", dict(self.artifact, schema_version=999)),
            ("feature_order_mismatch", dict(self.artifact,
                                            feature_order=list(reversed(rt.FEATURE_ORDER)))),
            ("label_schema_mismatch", dict(self.artifact, label_schema={})),
            ("model_invalid", dict(self.artifact, model={"type": "linear",
                                                          "weights": {"w": [0.0]}})),
            ("artifact_missing", None),
            ("artifact_missing", {}),
        ]
        for reason, artifact in mutations:
            with self.subTest(reason=reason):
                result = rt.replay(artifact, self.obs_json)
                self.assertEqual(result["fallback"], "rules")
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["selected"], expected_rules)
        # malformed observation JSON also falls back, without crashing
        result = rt.replay(self.artifact, {"candidates": [{"no_cid": True}]})
        self.assertEqual(result["fallback"], "rules")
        self.assertTrue(result["reason"].startswith("malformed_observation"))
        self.assertIsNone(result["selected"])

    def test_replay_permutation_invariance(self):
        shuffled = dict(self.obs_json)
        shuffled["candidates"] = list(reversed(self.obs_json["candidates"]))
        a = rt.replay(self.artifact, self.obs_json)
        b = rt.replay(self.artifact, shuffled)
        self.assertEqual(a["selected"], b["selected"])
        probs_a = {k: v for k, v in a["ranked"]}
        probs_b = {k: v for k, v in b["ranked"]}
        for key in probs_a:
            self.assertAlmostEqual(probs_a[key], probs_b[key], places=6)


class TestTrainingAndComparison(RankerTestBase):
    def test_training_reduces_loss(self):
        examples = rt.examples_from(self.train[:120])

        def mean_nll(model):
            total = 0.0
            for obs, valid in examples:
                actions, p = rt.predict(model, obs)
                s = sum(p[i] for i, a in enumerate(actions) if a in valid)
                total += -float(np.log(max(s, 1e-12)))
            return total / len(examples)

        fresh = rt.LinearRanker()
        before = mean_nll(fresh)
        trained = rt.train_ranker(examples, kind="linear", epochs=15, seed=1)
        self.assertLess(mean_nll(trained), before)

    def test_summed_probability_over_equally_valid_actions(self):
        # two equally valid targets: loss rewards the SUM of their probability
        obs = _obs([_cand("c0", "Home", "City"), _cand("c1", "Work", "City")],
                   "Change the City")
        actions = rt.legal_actions(obs)
        X = rt.feature_matrix(obs, actions)
        mask = np.array([a in ("cid:c0", "cid:c1") for a in actions])
        z = np.zeros(len(actions))
        loss, d, p = rt._loss_and_dlogits(z, mask)
        self.assertAlmostEqual(loss, -np.log(2.0 / len(actions)))
        self.assertAlmostEqual(float(p[mask].sum()), 2.0 / len(actions))
        # gradient pushes mass onto the valid set as a whole
        self.assertLess(float(d[mask].sum()), 0.0)
        self.assertGreater(float(d[~mask].sum()), 0.0)

    def test_compare_trials_runs_end_to_end(self):
        report = rt.compare_trials(rt.build_split(160, seed=21), rt.build_split(60, seed=22, split="calibration"),
                                   rt.build_split(120, seed=23, split="dev"), epochs=10)
        for name in ("A_rules", "B_linear", "B_mlp", "C_corrected"):
            self.assertIn(name, report["policies"])
            metrics = report["policies"][name]
            for key in ("candidate_recall", "selection_given_presence", "verified_success",
                        "coverage", "false_action_rate"):
                self.assertIn(key, metrics)
                self.assertGreaterEqual(metrics[key], 0.0)
                self.assertLessEqual(metrics[key], 1.0)
        self.assertIn("first_divergence", report["trial_c"]["stats"])
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            incumbent = root / "rank_artifact.json"
            incumbent.write_text("old")
            out = rt.save_comparison(report, rt.challenge_split(8),
                                     rt.build_split(8, 23, split="dev"), 160, root)
            self.assertEqual(incumbent.read_text(), "old")
            self.assertEqual(len(list(out.glob("*.json"))), 4)
        self.assertEqual(report["policies"]["A_rules"]["candidate_recall"],
                         report["policies"]["B_linear"]["candidate_recall"])  # same observations


if __name__ == "__main__":
    unittest.main()
