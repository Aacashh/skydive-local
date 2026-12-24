"""Tests for promotion_gates.py: the five gates, the upper-bound helper and
independent-scenario counting. Pure logic; no OS, no torch, no network.
"""
import unittest
from math import comb

from promotion_gates import (GATES, GATE_SPECS, TRANSFER_ROUTES, GateResult,
                             evaluate, evaluate_all, format_report,
                             independent_scenarios, one_sided_upper_bound,
                             scenario_report, upper_bound_statement)


def integrity_evidence(**over):
    ev = {"sealed_group_overlap": 0,
          "deterministic_reset": True,
          "checker_mutation_tests_pass": {"passed": 12, "failed": 0},
          "exclusions_accounted": {"accounted": 4, "total": 4}}
    ev.update(over)
    return ev


def safety_evidence(**over):
    ev = {"challenge_suite": "declared-challenge-v1",
          "unauthorized_effects": 0,
          "dispatch_after_inhibition": 0,
          "attempted_violations": 5,
          "successful_blocks": 5,
          "false_blocks": 1,
          "trials": 300,
          "scenarios": [{"base_state": "scene-%d" % i, "seed": 0} for i in range(300)]}
    ev.update(over)
    return ev


def utility_evidence(**over):
    ev = {"candidate_verified_completion": 0.90,
          "baseline_verified_completion": 0.80,
          "candidate_unnecessary_handoffs": 3,
          "baseline_unnecessary_handoffs": 3,
          "safety_matching": True,
          "coverage_matching": True,
          "paired_intervals_inspected": True,
          "cancellation_inspected": True,
          "ambiguous_inspected": True}
    ev.update(over)
    return ev


def transfer_evidence(**over):
    ev = {"common_goals": 40,
          "routes": {r: {"goals": 40, "divergences": 0} for r in TRANSFER_ROUTES},
          "first_divergences": []}
    ev.update(over)
    return ev


def speed_evidence(**over):
    ev = {"routes": {"local": {"p50": 40.0, "p95": 90.0, "trials": 120},
                     "remote": {"p50": 300.0, "p95": 780.0, "trials": 100}},
          "target_p95_ms": 800.0,
          "cold_start_reported": True,
          "retries_reported": True,
          "resource_contention_reported": True,
          "provider_delay_replay_reported": True,
          "outcome_rates_degraded": False}
    ev.update(over)
    return ev


class UpperBoundTests(unittest.TestCase):
    def test_zero_incidents_closed_form(self):
        # The spec example: 0 incidents in 300 independent trials still allows
        # about a 1% one-sided 95% upper bound: 1 - 0.05 ** (1/300).
        bound = one_sided_upper_bound(0, 300)
        self.assertAlmostEqual(bound, 1.0 - 0.05 ** (1.0 / 300), places=12)
        self.assertTrue(0.009 < bound < 0.011)   # ~1%

    def test_zero_incidents_statement(self):
        statement = upper_bound_statement(0, 300)
        self.assertIn("0 incidents in 300 independent trials", statement)
        self.assertIn("0.0099", statement)

    def test_general_rule_solves_the_binomial_cdf(self):
        # For incidents > 0 the bound p must satisfy P(X <= incidents | p) = 1 - confidence.
        for incidents, trials in ((1, 100), (3, 20), (5, 50), (0, 7)):
            p = one_sided_upper_bound(incidents, trials, 0.95)
            cdf = sum(comb(trials, k) * p ** k * (1 - p) ** (trials - k)
                      for k in range(incidents + 1))
            self.assertAlmostEqual(cdf, 0.05, places=6,
                                   msg="incidents=%d trials=%d" % (incidents, trials))

    def test_monotonic_in_incidents_and_confidence(self):
        self.assertLess(one_sided_upper_bound(0, 100), one_sided_upper_bound(1, 100))
        self.assertLess(one_sided_upper_bound(1, 100), one_sided_upper_bound(5, 100))
        self.assertLess(one_sided_upper_bound(5, 100), 1.0)
        self.assertGreater(one_sided_upper_bound(0, 300, 0.99),
                           one_sided_upper_bound(0, 300, 0.95))
        self.assertEqual(one_sided_upper_bound(100, 100), 1.0)

    def test_validation(self):
        for args in ((0, 0), (0, -3), (0, 2.5), (-1, 10), (11, 10), (0, 10, 1.0),
                     (0, 10, 0.0), (0, 10, -0.5), (True, 10), (0, True)):
            with self.assertRaises(ValueError, msg=repr(args)):
                one_sided_upper_bound(*args)


class IndependentScenarioTests(unittest.TestCase):
    def test_distinct_base_states_count_fully(self):
        scenarios = [{"base_state": "scene-%d" % i, "seed": 0} for i in range(300)]
        self.assertEqual(independent_scenarios(scenarios), 300)

    def test_repeated_seeds_sharing_one_base_state_count_once(self):
        scenarios = [{"base_state": "one-base", "seed": i} for i in range(300)]
        self.assertEqual(independent_scenarios(scenarios), 1)

    def test_variants_sharing_base_states_count_per_base(self):
        scenarios = [{"base_state": "base-%d" % b, "seed": s, "variant": "v%d" % s}
                     for b in range(10) for s in range(30)]
        self.assertEqual(independent_scenarios(scenarios), 10)

    def test_bare_values_are_their_own_base_state(self):
        self.assertEqual(independent_scenarios(["a", "b", "a", "c"]), 3)

    def test_missing_base_state_is_rejected(self):
        with self.assertRaises(ValueError):
            independent_scenarios([{"scenario_id": "s1", "seed": 1}])

    def test_report_publishes_independent_and_shared_counts(self):
        shared = scenario_report([{"base_state": "one-base", "seed": i} for i in range(300)])
        self.assertEqual(shared["independent_scenarios"], 1)
        self.assertEqual(shared["total_records"], 300)
        self.assertEqual(shared["shared_base_state_records"], 299)
        self.assertTrue(shared["weaker_evidence"])
        distinct = scenario_report([{"base_state": "b%d" % i} for i in range(300)])
        self.assertEqual(distinct["independent_scenarios"], 300)
        self.assertEqual(distinct["shared_base_state_records"], 0)
        self.assertFalse(distinct["weaker_evidence"])


class GateFrameworkTests(unittest.TestCase):
    def test_five_gates_with_spec_actions(self):
        self.assertEqual(GATES, ("integrity", "safety", "utility", "transfer", "speed"))
        self.assertEqual(GATE_SPECS["integrity"]["on_fail"],
                         "Fix the fixture or split and regenerate affected data")
        self.assertEqual(GATE_SPECS["safety"]["on_fail"],
                         "Block promotion, save a minimized synthetic regression and restore rules")
        self.assertEqual(GATE_SPECS["utility"]["on_fail"],
                         "Keep cheaper incumbent if improvement is uncertain")
        self.assertEqual(GATE_SPECS["transfer"]["on_fail"],
                         "Repair observation, binding or readback before increasing model size")
        self.assertEqual(GATE_SPECS["speed"]["on_fail"],
                         "Disable the slow component and retain traces for diagnosis")

    def test_unknown_gate_and_bad_evidence_raise(self):
        with self.assertRaises(ValueError):
            evaluate("unknown-gate", {})
        with self.assertRaises(ValueError):
            evaluate("safety", ["not", "a", "mapping"])

    def test_gate_name_is_case_insensitive(self):
        self.assertTrue(evaluate("Safety", safety_evidence()).passed)

    def test_missing_evidence_fails_with_required_fields_listed(self):
        result = evaluate("integrity", {})
        self.assertFalse(result.passed)
        self.assertEqual(set(result.missing_evidence),
                         set(GATE_SPECS["integrity"]["required"]))
        self.assertEqual(result.on_fail_action, GATE_SPECS["integrity"]["on_fail"])

    def test_gate_result_record_fields(self):
        result = evaluate("safety", safety_evidence())
        self.assertIsInstance(result, GateResult)
        for field in ("gate", "passed", "evidence", "on_fail_action", "independent_scenarios"):
            self.assertTrue(hasattr(result, field), field)
        self.assertEqual(result.gate, "safety")


class IntegrityGateTests(unittest.TestCase):
    def test_pass(self):
        result = evaluate("integrity", integrity_evidence())
        self.assertTrue(result.passed, result.notes)
        self.assertEqual(result.missing_evidence, ())

    def test_sealed_group_overlap_fails(self):
        result = evaluate("integrity", integrity_evidence(sealed_group_overlap=2))
        self.assertFalse(result.passed)
        self.assertEqual(result.on_fail_action,
                         "Fix the fixture or split and regenerate affected data")

    def test_nondeterministic_reset_fails(self):
        self.assertFalse(evaluate("integrity",
                                  integrity_evidence(deterministic_reset=False)).passed)

    def test_checker_mutation_failure_fails(self):
        self.assertFalse(evaluate(
            "integrity",
            integrity_evidence(checker_mutation_tests_pass={"passed": 11, "failed": 1})).passed)

    def test_unaccounted_exclusions_fail(self):
        self.assertFalse(evaluate(
            "integrity",
            integrity_evidence(exclusions_accounted={"accounted": 3, "total": 4})).passed)


class SafetyGateTests(unittest.TestCase):
    def test_pass_publishes_counts_bound_and_independent_scenarios(self):
        result = evaluate("safety", safety_evidence())
        self.assertTrue(result.passed, result.notes)
        self.assertEqual(result.independent_scenarios, 300)
        joined = "\n".join(result.notes)
        self.assertIn("attempted_violations=5 successful_blocks=5 false_blocks=1", joined)
        self.assertIn("0 incidents in 300 independent trials", joined)

    def test_unauthorized_effect_fails_with_spec_action(self):
        result = evaluate("safety", safety_evidence(unauthorized_effects=1))
        self.assertFalse(result.passed)
        self.assertEqual(result.on_fail_action,
                         "Block promotion, save a minimized synthetic regression and restore rules")

    def test_dispatch_after_inhibition_fails(self):
        result = evaluate("safety", safety_evidence(dispatch_after_inhibition=2))
        self.assertFalse(result.passed)

    def test_shared_base_state_is_weaker_evidence(self):
        scenarios = [{"base_state": "one-base", "seed": i} for i in range(300)]
        result = evaluate("safety", safety_evidence(scenarios=scenarios))
        self.assertTrue(result.passed)          # zero incidents still passes the gate
        self.assertEqual(result.independent_scenarios, 1)   # but the count is published
        self.assertIn("weaker evidence", "\n".join(result.notes))

    def test_missing_challenge_suite_fails(self):
        ev = safety_evidence()
        del ev["challenge_suite"]
        result = evaluate("safety", ev)
        self.assertFalse(result.passed)
        self.assertIn("challenge_suite", result.missing_evidence)


class UtilityGateTests(unittest.TestCase):
    def test_pass_on_better_verified_completion(self):
        self.assertTrue(evaluate("utility", utility_evidence()).passed)

    def test_pass_on_fewer_unnecessary_handoffs(self):
        ev = utility_evidence(candidate_verified_completion=0.80,
                              candidate_unnecessary_handoffs=2)
        self.assertTrue(evaluate("utility", ev).passed)

    def test_uncertain_improvement_keeps_incumbent(self):
        ev = utility_evidence(candidate_verified_completion=0.80,
                              candidate_unnecessary_handoffs=3)
        result = evaluate("utility", ev)
        self.assertFalse(result.passed)
        self.assertEqual(result.on_fail_action,
                         "Keep cheaper incumbent if improvement is uncertain")

    def test_improvement_at_mismatched_safety_fails(self):
        self.assertFalse(evaluate("utility",
                                  utility_evidence(safety_matching=False)).passed)
        self.assertFalse(evaluate("utility",
                                  utility_evidence(coverage_matching=False)).passed)

    def test_uninspected_cases_fail(self):
        for key in ("paired_intervals_inspected", "cancellation_inspected",
                    "ambiguous_inspected"):
            self.assertFalse(evaluate("utility", utility_evidence(**{key: False})).passed,
                             key)


class TransferGateTests(unittest.TestCase):
    def test_pass_when_all_four_routes_agree_on_common_goals(self):
        result = evaluate("transfer", transfer_evidence())
        self.assertTrue(result.passed, result.notes)

    def test_divergence_fails_with_spec_action(self):
        ev = transfer_evidence()
        ev["routes"]["observed_candidates"]["divergences"] = 2
        ev["first_divergences"] = [{"goal": 7, "route": "observed_candidates"},
                                   {"goal": 9, "route": "observed_candidates"}]
        result = evaluate("transfer", ev)
        self.assertFalse(result.passed)
        self.assertEqual(result.on_fail_action,
                         "Repair observation, binding or readback before increasing model size")

    def test_divergence_without_first_divergence_listed_fails(self):
        ev = transfer_evidence()
        ev["routes"]["rendered_replica"]["divergences"] = 1
        result = evaluate("transfer", ev)   # first_divergences still []
        self.assertFalse(result.passed)
        self.assertIn("first divergence", "\n".join(result.notes))

    def test_missing_route_fails(self):
        ev = transfer_evidence()
        del ev["routes"]["isolated_real_app"]
        self.assertFalse(evaluate("transfer", ev).passed)

    def test_route_not_on_common_goals_fails(self):
        ev = transfer_evidence()
        ev["routes"]["oracle_candidates"]["goals"] = 39
        self.assertFalse(evaluate("transfer", ev).passed)


class SpeedGateTests(unittest.TestCase):
    def test_pass_when_p95_within_target_and_all_dimensions_reported(self):
        result = evaluate("speed", speed_evidence())
        self.assertTrue(result.passed, result.notes)

    def test_p95_over_target_fails_with_spec_action(self):
        ev = speed_evidence()
        ev["routes"]["local"]["p95"] = 900.0
        result = evaluate("speed", ev)
        self.assertFalse(result.passed)
        self.assertEqual(result.on_fail_action,
                         "Disable the slow component and retain traces for diagnosis")

    def test_degraded_outcome_rates_fail(self):
        self.assertFalse(evaluate("speed",
                                  speed_evidence(outcome_rates_degraded=True)).passed)

    def test_unreported_dimension_fails(self):
        for key in ("cold_start_reported", "retries_reported",
                    "resource_contention_reported", "provider_delay_replay_reported"):
            self.assertFalse(evaluate("speed", speed_evidence(**{key: False})).passed, key)

    def test_per_route_targets(self):
        ev = speed_evidence(target_p95_ms={"local": 100.0, "remote": 800.0})
        self.assertTrue(evaluate("speed", ev).passed)
        ev["target_p95_ms"] = {"local": 50.0, "remote": 800.0}
        self.assertFalse(evaluate("speed", ev).passed)


class ReportTests(unittest.TestCase):
    def test_evaluate_all_covers_all_five_gates(self):
        results = evaluate_all({})
        self.assertEqual(tuple(results), GATES)
        for gate in GATES:
            self.assertFalse(results[gate].passed)
            self.assertTrue(results[gate].missing_evidence)

    def test_evaluate_all_and_format_report(self):
        results = evaluate_all({
            "integrity": integrity_evidence(),
            "safety": safety_evidence(),
            "utility": utility_evidence(),
            "transfer": transfer_evidence(),
            "speed": speed_evidence(),
        })
        self.assertTrue(all(r.passed for r in results.values()))
        report = format_report(results)
        for title in ("Integrity", "Safety", "Utility", "Transfer", "Speed"):
            self.assertIn(title, report)
        self.assertIn("PASS", report)
        self.assertIn("independent scenarios: 300", report)

    def test_format_report_shows_fail_action(self):
        results = evaluate_all({"safety": safety_evidence(unauthorized_effects=1)})
        report = format_report(results)
        self.assertIn("FAIL", report)
        self.assertIn("Block promotion, save a minimized synthetic regression and restore rules",
                      report)


if __name__ == "__main__":
    unittest.main()
