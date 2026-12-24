"""Tests for shadow_rank.py: shadow/fixture scoring that is structurally
unable to dispatch, comparison against the rules baseline, and rules fallback
on version-mismatched artifacts.

CPU-only: a tiny linear artifact is built with rank_train's own exporter.
No host input, no network, no OS effects.
"""
import inspect
import unittest
from dataclasses import fields
from unittest.mock import Mock, patch

import numpy as np

from decision import Candidate, Observation
from app.runtime_flags import Flags
from app.shadow_rank import ShadowRanker, ShadowReport, ScoredProposal, compare
from training import rank_train


def make_artifact():
    """A tiny but schema-valid linear artifact: reward name overlap + editability."""
    model = rank_train.LinearRanker()
    w = np.zeros(len(rank_train.FEATURE_ORDER))
    w[rank_train.FEATURE_ORDER.index("name_overlap")] = 4.0
    w[rank_train.FEATURE_ORDER.index("editable")] = 1.0
    model.w = w
    return rank_train.export_artifact(model, temperature=1.0, thresholds={},
                                     meta={"trial": "fake", "seed": 0})


def make_observation(instruction, names_parents, turn=0):
    candidates = tuple(
        Candidate(cid="c%d" % i, role="textbox", name=name, parent=parent,
                  enabled=True, visible=True, editable=True, ops=("edit",))
        for i, (name, parent) in enumerate(names_parents))
    return Observation(turn=turn, epoch=0, state_version=turn + 1, elapsed_bucket=0,
                       instruction=instruction, foreground="app", scope="page",
                       candidates=candidates, last_result="none")


def agree_observation():
    # Unique name+parent match: rules and the ranker both pick cid:c0.
    return make_observation("Edit Home City",
                            [("City", "Home"), ("Postal code", "Home")], turn=0)


def diverge_observation():
    # Two equally scored fields force the ranker to abstain, while
    # the parent-aware rule resolves the explicit section.
    return make_observation("Edit Home City",
                            [("City", "Home"), ("City", "Work")], turn=1)


def shadow_flags(mode="shadow"):
    return Flags(ranker_mode=mode)


class StructuralNoDispatchTests(unittest.TestCase):
    """The runner must be UNABLE to dispatch, not merely configured not to."""

    def test_constructor_accepts_no_executor(self):
        params = set(inspect.signature(ShadowRanker.__init__).parameters)
        self.assertEqual(params, {"self", "flags", "artifact_source", "log_sink"})

    def test_executor_and_dispatch_kwargs_are_rejected(self):
        sentinel = Mock(side_effect=AssertionError("dispatch invoked"))
        with self.assertRaises(TypeError):
            ShadowRanker(shadow_flags(), make_artifact(), executor=sentinel)
        with self.assertRaises(TypeError):
            ShadowRanker(shadow_flags(), make_artifact(), dispatch=sentinel)
        ranker = ShadowRanker(shadow_flags(), make_artifact())
        with self.assertRaises(TypeError):
            ranker.run([agree_observation()], dispatch=sentinel)
        with self.assertRaises(TypeError):
            ranker.score(agree_observation(), executor=sentinel)
        sentinel.assert_not_called()

    def test_no_dispatch_like_callable_exists(self):
        bad = ("dispatch", "execut", "send_input", "click", "press", "keypress", "type_text")
        for owner in (ShadowRanker,):
            for name in dir(owner):
                attr = getattr(owner, name, None)
                if callable(attr) and any(k in name.lower() for k in bad):
                    self.fail("dispatch-like callable found: %s.%s" % (owner.__name__, name))
        from app import shadow_rank
        for name in dir(shadow_rank):
            attr = getattr(shadow_rank, name)
            if callable(attr) and not name.startswith("_") \
                    and any(k in name.lower() for k in bad):
                self.fail("dispatch-like module function found: %s" % name)

    def test_output_records_carry_no_executable_payload(self):
        self.assertEqual({f.name for f in fields(ScoredProposal)},
                         {"index", "turn", "epoch", "state_version", "action", "score",
                          "ranked", "fallback", "reason", "abstained", "mode", "recorded"})
        self.assertEqual({f.name for f in fields(ShadowReport)},
                         {"mode", "proposals", "comparison", "artifact_status",
                          "dispatched", "log_records"})

    def test_router_dispatch_tripwire_is_never_touched(self):
        # Even with the real router's dispatch replaced by a tripwire, a full
        # shadow run over recorded fixtures never calls it.
        tripwire = Mock(side_effect=AssertionError("dispatch invoked"))
        ranker = ShadowRanker(shadow_flags(), make_artifact())
        with patch("app.decision_router.dispatch_once", tripwire):
            report = ranker.run([agree_observation(), diverge_observation()])
        tripwire.assert_not_called()
        self.assertEqual(report.dispatched, 0)


class OffModeTests(unittest.TestCase):
    def test_off_mode_is_a_complete_noop(self):
        sink = Mock()
        ranker = ShadowRanker(Flags.default(), make_artifact(), log_sink=sink)
        self.assertIsNone(ranker.score(agree_observation()))
        report = ranker.run([agree_observation(), diverge_observation()])
        self.assertEqual(report.mode, "off")
        self.assertEqual(report.proposals, ())
        self.assertIsNone(report.comparison)
        self.assertEqual(report.dispatched, 0)
        self.assertEqual(ranker.log, [])
        sink.assert_not_called()
        self.assertEqual(ranker.artifact_status()["fallback_reason"], "ranker_mode_off")


class ShadowModeTests(unittest.TestCase):
    def setUp(self):
        self.artifact = make_artifact()
        self.observations = [agree_observation(), diverge_observation()]

    def test_shadow_scores_and_logs_but_never_dispatches(self):
        sink = Mock()
        ranker = ShadowRanker(shadow_flags("shadow"), self.artifact, log_sink=sink)
        report = ranker.run(self.observations)
        self.assertEqual(report.mode, "shadow")
        self.assertEqual(report.dispatched, 0)          # structural invariant
        self.assertEqual(len(report.proposals), 2)
        for proposal in report.proposals:
            self.assertIsInstance(proposal, ScoredProposal)
            self.assertEqual(proposal.fallback, "none")  # artifact matched and scored
            self.assertTrue(proposal.action.startswith(("cid:", "op:")))
            self.assertTrue(proposal.ranked)
            self.assertGreaterEqual(proposal.score, 0.0)
        self.assertEqual(sink.call_count, 2)             # logging works
        self.assertEqual(len(ranker.log), 2)
        self.assertEqual(report.log_records, 2)
        self.assertTrue(ranker.artifact_status()["loaded"])

    def test_shadow_scores_observation_json_fixtures(self):
        ranker = ShadowRanker(shadow_flags("shadow"), self.artifact)
        obs = agree_observation()
        from_json = ranker.score(rank_train.observation_to_json(obs))
        from_record = ranker.score(obs)
        self.assertEqual(from_json.action, from_record.action)
        self.assertEqual(from_json.fallback, "none")

    def test_run_reports_comparison_against_rules_baseline(self):
        ranker = ShadowRanker(shadow_flags("shadow"), self.artifact)
        report = ranker.run(self.observations)
        comparison = report.comparison
        self.assertEqual(comparison["total"], 2)
        self.assertEqual(comparison["agreements"], 1)
        self.assertEqual(comparison["divergences"], 1)
        first = comparison["first_divergence"]
        self.assertIsNotNone(first)
        self.assertEqual(first["index"], 1)
        self.assertEqual(first["rules"], rank_train.rules_select(self.observations[1]))
        self.assertEqual(first["ranker"], report.proposals[1].action)
        self.assertNotEqual(first["rules"], first["ranker"])

    def test_shadow_may_score_unrecorded_observations_but_still_never_dispatches(self):
        ranker = ShadowRanker(shadow_flags("shadow"), self.artifact)
        report = ranker.run([agree_observation()], recorded=False)
        self.assertEqual(report.dispatched, 0)
        self.assertFalse(report.proposals[0].recorded)


class FixtureModeTests(unittest.TestCase):
    def test_fixture_mode_runs_recorded_fixtures_only(self):
        ranker = ShadowRanker(shadow_flags("fixture"), make_artifact())
        report = ranker.run([agree_observation()], recorded=True)
        self.assertEqual(report.mode, "fixture")
        self.assertEqual(len(report.proposals), 1)
        self.assertEqual(report.dispatched, 0)

    def test_fixture_mode_refuses_unrecorded_input(self):
        ranker = ShadowRanker(shadow_flags("fixture"), make_artifact())
        with self.assertRaises(ValueError):
            ranker.run([agree_observation()], recorded=False)
        with self.assertRaises(ValueError):
            ranker.score(agree_observation(), recorded=False)
        self.assertEqual(ranker.log, [])   # nothing was scored or logged


class RulesFallbackTests(unittest.TestCase):
    def test_version_mismatched_artifact_falls_back_to_rules(self):
        artifact = make_artifact()
        artifact["artifact_version"] = rank_train.ARTIFACT_VERSION + 1
        ranker = ShadowRanker(shadow_flags("shadow"), artifact)
        obs = agree_observation()
        proposal = ranker.score(obs)
        self.assertEqual(proposal.fallback, "rules")
        self.assertEqual(proposal.reason, "artifact_version_mismatch")
        self.assertEqual(proposal.action, rank_train.rules_select(obs))
        self.assertFalse(ranker.artifact_status()["loaded"])

    def test_schema_mismatched_artifact_falls_back_to_rules(self):
        artifact = make_artifact()
        artifact["schema_version"] = 999
        ranker = ShadowRanker(shadow_flags("shadow"), artifact)
        proposal = ranker.score(agree_observation())
        self.assertEqual(proposal.fallback, "rules")
        self.assertEqual(proposal.reason, "schema_version_mismatch")

    def test_missing_artifact_falls_back_to_rules(self):
        ranker = ShadowRanker(shadow_flags("shadow"), None)
        obs = agree_observation()
        proposal = ranker.score(obs)
        self.assertEqual(proposal.fallback, "rules")
        self.assertEqual(proposal.action, rank_train.rules_select(obs))
        self.assertEqual(ranker.artifact_status()["fallback_reason"], "artifact_missing")


class CompareTests(unittest.TestCase):
    def test_compare_reports_agreement_and_first_divergence(self):
        observations = [agree_observation(), diverge_observation()]
        ranker = ShadowRanker(shadow_flags("shadow"), make_artifact())

        def ranker_fn(obs):
            return ranker.score(obs).action

        result = compare(rank_train.rules_select, ranker_fn, observations)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["agreements"] + result["divergences"], 2)
        self.assertEqual(result["divergence_indices"],
                         [i for i in range(2)
                          if rank_train.rules_select(observations[i])
                          != ranker_fn(observations[i])])
        if result["divergences"]:
            first = result["first_divergence"]
            self.assertEqual(first["index"], result["divergence_indices"][0])
            self.assertEqual(first["rules"],
                             rank_train.rules_select(observations[first["index"]]))
            self.assertEqual(first["ranker"], ranker_fn(observations[first["index"]]))
        else:
            self.assertIsNone(result["first_divergence"])

    def test_compare_identical_functions_agree_everywhere(self):
        observations = [agree_observation(), diverge_observation()]
        result = compare(rank_train.rules_select, rank_train.rules_select, observations)
        self.assertEqual(result["divergences"], 0)
        self.assertEqual(result["agreement_rate"], 1.0)
        self.assertIsNone(result["first_divergence"])

    def test_compare_first_divergence_is_the_first_index(self):
        observations = [agree_observation(), diverge_observation(), agree_observation()]
        result = compare(lambda o: "cid:c0", lambda o: "op:clarify", observations)
        self.assertEqual(result["divergences"], 3)
        self.assertEqual(result["first_divergence"]["index"], 0)
        self.assertEqual(result["first_divergence"]["rules"], "cid:c0")
        self.assertEqual(result["first_divergence"]["ranker"], "op:clarify")

    def test_compare_empty_input(self):
        result = compare(lambda o: "a", lambda o: "b", [])
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["agreement_rate"], 1.0)
        self.assertIsNone(result["first_divergence"])

    def test_compare_accepts_observation_json(self):
        obs = agree_observation()
        result = compare(lambda o: "x", lambda o: "x",
                         [rank_train.observation_to_json(obs)])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["divergences"], 0)


class FlagsMappingTests(unittest.TestCase):
    def test_constructor_accepts_a_flags_mapping(self):
        ranker = ShadowRanker({"ranker_mode": "shadow", "endpoint_frames": 16,
                               "vision_fallback": False}, make_artifact())
        self.assertEqual(ranker.mode, "shadow")
        with self.assertRaises(ValueError):
            ShadowRanker({"ranker_mode": "live"})

    def test_constructor_rejects_non_flags(self):
        with self.assertRaises(TypeError):
            ShadowRanker("shadow")


if __name__ == "__main__":
    unittest.main()
