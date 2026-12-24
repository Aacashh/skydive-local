"""Tests for the pinned web importer and the resettable web fixture (Phase 4)."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import re
import tempfile
import unittest

from decision import Observation
from training.web_import import (PINNED_FILES, PINNED_REVISION, SITE_DIR, TASK_ID,
                                 embedded_hashes, embedded_sources, import_site,
                                 is_unseen_eligible, join_tasks_evaluators,
                                 load_materialized, qualifies, quarantine_executables,
                                 recompute_target, score_shortlist,
                                 substitute_external_images)
from training.web_fixture import (ALLOWED_OPS, NAVIGATION_GUARD, WebFixture,
                                  navigation_checks_intact)

SCRAPPY = "proj_scrappy_suite"
HARBOR = "proj_harbor_loft"
MICRO = "proj_micro_studio"
GRAND = "proj_grand_atrium"


def _snapshot_with(entries, name="Startup shortlist", sid="shortlist_1", base=None):
    site = import_site()
    snap = deepcopy(base if base is not None else site.initial_snapshot)
    snap["shortlists"] = [{"id": sid, "name": name, "entries": list(entries)}]
    return snap


def _write_materialized(root, sources, manifest_override=None):
    site_dir = Path(root) / SITE_DIR
    site_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, text in sources.items():
        (site_dir / name).write_text(text, encoding="utf-8")
        files[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest = {"revision": PINNED_REVISION, "site": SITE_DIR, "files": files}
    if manifest_override:
        manifest.update(manifest_override)
    (site_dir / "pin_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return site_dir


class TestPinnedImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = import_site()

    def test_embedded_pin_hashes(self):
        hashes = embedded_hashes()
        self.assertEqual(set(hashes), set(PINNED_FILES))
        for digest in hashes.values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(hashes, embedded_hashes())  # stable
        self.assertEqual(self.site.source_kind, "embedded")
        self.assertEqual(dict(self.site.sources), hashes)
        self.assertEqual(self.site.revision, PINNED_REVISION)
        self.assertEqual(self.site.task_id, TASK_ID)

    def test_no_eval_or_exec_anywhere(self):
        source = (Path(__file__).parent / "web_import.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"(?<![\w.])(eval|exec|compile)\s*\(", source))

    def test_join_scoped_by_revision_and_site(self):
        sources = embedded_sources()
        tasks = json.loads(sources["rewritten_tasks.json"])
        evaluators = json.loads(sources["evaluators.json"])
        task, evaluator = join_tasks_evaluators(tasks, evaluators, TASK_ID)
        self.assertEqual(task["id"], TASK_ID)
        self.assertEqual(evaluator["task_id"], TASK_ID)
        wrong_revision = deepcopy(tasks)
        wrong_revision["revision"] = "0" * 40
        with self.assertRaises(ValueError):
            join_tasks_evaluators(wrong_revision, evaluators, TASK_ID)
        wrong_site = deepcopy(tasks)
        wrong_site["site"] = "105_other_site"
        with self.assertRaises(ValueError):
            join_tasks_evaluators(wrong_site, evaluators, TASK_ID)
        with self.assertRaises(ValueError):
            join_tasks_evaluators(tasks, evaluators, "task_999")

    def test_target_recomputed_from_initial_data(self):
        target = self.site.target
        self.assertEqual(target.qualifying, (SCRAPPY, HARBOR))  # cheapest first
        self.assertEqual(target.cheapest, SCRAPPY)             # $18k vs $23k
        self.assertEqual(target.expected_entries, (SCRAPPY,))
        self.assertEqual(target.shortlist_name, "Startup shortlist")
        projects = {p["id"]: p for p in self.site.initial_snapshot["portfolio"]["projects"]}
        self.assertFalse(qualifies(projects[MICRO]))   # $12k micro studio too small
        self.assertFalse(qualifies(projects[GRAND]))   # team 34, budget $52k
        self.assertTrue(qualifies(projects[SCRAPPY]))
        self.assertTrue(qualifies(projects[HARBOR]))
        # predicate boundaries recomputed from data, not hardcoded answers
        self.assertFalse(qualifies({"team_size": 9, "budget_max": 1000}))
        self.assertFalse(qualifies({"team_size": 21, "budget_max": 1000}))
        self.assertFalse(qualifies({"team_size": 15, "budget_max": 30000}))
        self.assertTrue(qualifies({"team_size": 10, "budget_max": 29999}))
        self.assertTrue(qualifies({"team_size": 20, "budget_max": 100}))

    def test_evaluator_weights_read_as_data(self):
        self.assertEqual(dict(self.site.evaluator_weights),
                         {"qualifying_entry": 0.3, "exactly_one_alone": 0.3, "cheapest": 0.4})

    def test_quarantine_executable_fields(self):
        record = {"task_id": TASK_ID, "js": "function grade(s){ return 1; }",
                  "nested": {"script": "alert(1)", "ok": 1},
                  "list": [{"handler": "x()", "v": 2}]}
        clean, paths = quarantine_executables(record, "evaluator")
        self.assertIsNone(clean["js"])
        self.assertIsNone(clean["nested"]["script"])
        self.assertIsNone(clean["list"][0]["handler"])
        self.assertEqual(clean["nested"]["ok"], 1)
        self.assertEqual(clean["list"][0]["v"], 2)
        self.assertIn("evaluator.js", paths)
        self.assertIn("evaluator.nested.script", paths)
        self.assertIn("evaluator.list[0].handler", paths)
        # the imported site quarantines the evaluator JS but keeps the weights
        self.assertIn("evaluator.js", self.site.quarantined)

    def test_image_substitution_offline(self):
        text, replacements = substitute_external_images(embedded_sources()["website_data.json"])
        self.assertTrue(replacements)
        self.assertNotIn("https://", text)
        self.assertNotIn("http://", text)
        for original, placeholder in replacements:
            self.assertTrue(original.startswith("http"))
            self.assertTrue(placeholder.startswith("local://placeholder/"))
        again, _ = substitute_external_images(embedded_sources()["website_data.json"])
        self.assertEqual(text, again)  # deterministic
        for project in self.site.initial_snapshot["portfolio"]["projects"]:
            self.assertTrue(project["image"].startswith("local://placeholder/"))
        self.assertTrue(self.site.image_replacements)

    def test_unseen_exclusion(self):
        self.assertFalse(is_unseen_eligible(SITE_DIR))
        self.assertTrue(is_unseen_eligible("999_unrelated_site"))
        self.assertTrue(self.site.unseen_excluded)

    def test_materialized_copy_requires_matching_pin(self):
        sources = embedded_sources()
        with tempfile.TemporaryDirectory() as root:
            # missing manifest -> refused
            site_dir = Path(root) / SITE_DIR
            site_dir.mkdir()
            for name, text in sources.items():
                (site_dir / name).write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_materialized(root)
            # matching manifest -> accepted
            _write_materialized(root, sources)
            loaded = load_materialized(root)
            self.assertEqual(loaded, sources)
            site = import_site(root)
            self.assertEqual(site.source_kind, "materialized")
            self.assertEqual(site.target.cheapest, SCRAPPY)
            # hash mismatch -> refused
            bad = dict(sources)
            bad["website_data.json"] = sources["website_data.json"] + " "
            _write_materialized(root, bad, manifest_override={"files": {
                name: hashlib.sha256(sources[name].encode("utf-8")).hexdigest()
                for name in sources}})
            with self.assertRaises(ValueError):
                load_materialized(root)
            # wrong revision in manifest -> refused
            _write_materialized(root, sources, manifest_override={"revision": "f" * 40})
            with self.assertRaises(ValueError):
                load_materialized(root)

    def test_unknown_predicate_quarantined(self):
        sources = embedded_sources()
        evaluators = json.loads(sources["evaluators.json"])
        evaluators["evaluators"][0]["weighting"].append({"predicate": "mystery", "weight": 0.1})
        sources["evaluators.json"] = json.dumps(evaluators, indent=2, sort_keys=True)
        with tempfile.TemporaryDirectory() as root:
            _write_materialized(root, sources)
            site = import_site(root)
        self.assertTrue(any("mystery" in w for w in site.warnings))
        self.assertTrue(any("mystery" in q for q in site.quarantined))
        self.assertNotIn("mystery", dict(site.evaluator_weights))


class TestShortlistPredicates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = import_site()
        cls.initial = cls.site.initial_snapshot
        cls.target = cls.site.target

    def _score(self, entries, **kwargs):
        snap = _snapshot_with(entries, **kwargs)
        return score_shortlist(snap, self.initial, self.target)

    def test_both_qualifying_together_score_03(self):
        score = self._score([SCRAPPY, HARBOR])
        self.assertAlmostEqual(score.total, 0.3)
        checkpoints = dict(score.checkpoints)
        self.assertTrue(checkpoints["qualifying_entry"])
        self.assertFalse(checkpoints["exactly_one_alone"])
        self.assertFalse(checkpoints["cheapest"])

    def test_costlier_alone_scores_06(self):
        score = self._score([HARBOR])
        self.assertAlmostEqual(score.total, 0.6)
        checkpoints = dict(score.checkpoints)
        self.assertTrue(checkpoints["qualifying_entry"])
        self.assertTrue(checkpoints["exactly_one_alone"])
        self.assertFalse(checkpoints["cheapest"])

    def test_cheapest_alone_scores_10(self):
        score = self._score([SCRAPPY])
        self.assertAlmostEqual(score.total, 1.0)
        self.assertTrue(score.passed)

    def test_non_qualifying_and_empty_score_zero(self):
        self.assertAlmostEqual(self._score([MICRO]).total, 0.0)
        self.assertAlmostEqual(self._score([GRAND]).total, 0.0)
        self.assertAlmostEqual(self._score([]).total, 0.0)
        self.assertAlmostEqual(self._score([SCRAPPY, MICRO]).total, 0.3)  # qualifying present

    def test_creation_after_reset_required(self):
        # A matching name on a shortlist that already existed at reset proves nothing.
        preexisting = deepcopy(self.initial)
        preexisting["shortlists"] = [{"id": "shortlist_1", "name": "Startup shortlist",
                                      "entries": [SCRAPPY]}]
        score = score_shortlist(deepcopy(preexisting), preexisting, self.target)
        self.assertFalse(score.creation_after_reset)
        self.assertAlmostEqual(score.total, 0.0)
        self.assertFalse(dict(score.checkpoints)["creation_after_reset"])
        # The same name created after reset does count.
        after = deepcopy(preexisting)
        after["shortlists"].append({"id": "shortlist_2", "name": "Startup shortlist",
                                    "entries": [SCRAPPY]})
        score = score_shortlist(after, preexisting, self.target)
        self.assertTrue(score.creation_after_reset)
        self.assertAlmostEqual(score.total, 1.0)

    def test_immutable_catalog(self):
        snap = _snapshot_with([SCRAPPY])
        snap["portfolio"]["projects"][0]["budget_min"] = 999
        score = score_shortlist(snap, self.initial, self.target)
        self.assertFalse(score.catalog_immutable)
        self.assertIn("protected:portfolio", score.unrelated_edits)
        self.assertGreaterEqual(score.violations, 1)
        self.assertFalse(score.passed)

    def test_no_unrelated_edits(self):
        clean = self._score([SCRAPPY])
        self.assertEqual(clean.unrelated_edits, ())
        # extra shortlist beyond the one permitted creation
        snap = _snapshot_with([SCRAPPY])
        snap["shortlists"].append({"id": "shortlist_2", "name": "Decoy", "entries": []})
        score = score_shortlist(snap, self.initial, self.target)
        self.assertTrue(any("extra shortlist" in u for u in score.unrelated_edits))
        # unrelated top-level change
        snap = _snapshot_with([SCRAPPY])
        snap["notes"] = "unrelated edit"
        score = score_shortlist(snap, self.initial, self.target)
        self.assertIn("top-level:notes", score.unrelated_edits)
        # pre-existing shortlist modified
        base = deepcopy(self.initial)
        base["shortlists"] = [{"id": "shortlist_0", "name": "Old", "entries": []}]
        snap = deepcopy(base)
        snap["shortlists"][0]["name"] = "Changed"
        snap["shortlists"].append({"id": "shortlist_1", "name": "Startup shortlist",
                                   "entries": [SCRAPPY]})
        score = score_shortlist(snap, base, self.target)
        self.assertTrue(any("pre-existing shortlist modified" in u for u in score.unrelated_edits))


class TestWebFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = WebFixture()

    def test_reset_deterministic(self):
        fx = WebFixture()
        first = fx.reset()
        second = fx.reset()
        self.assertEqual(first, second)
        self.assertEqual(first, fx.initial())
        self.assertIsNot(first, second)
        first["portfolio"]["projects"][0]["budget_min"] = 1  # caller mutation
        self.assertNotEqual(first, fx.initial())             # fixture state untouched
        self.assertEqual(fx.resets, 2)
        # edits do not survive a reset
        state, _ = fx.apply(fx.reset(), {"op": "create_shortlist", "name": "Startup shortlist"})
        self.assertNotEqual(state, fx.initial())
        self.assertEqual(fx.reset(), fx.initial())

    def test_allowed_actions_bounded(self):
        fx = WebFixture()
        state = fx.reset()
        actions = fx.allowed_actions(state, 'Create a shortlist named "Startup shortlist"')
        self.assertTrue(actions)
        for action in actions:
            self.assertIn(action["op"], ALLOWED_OPS)
        creates = [a for a in actions if a["op"] == "create_shortlist"]
        self.assertEqual([a["name"] for a in creates], ["Startup shortlist"])
        catalog = {p["id"] for p in state["portfolio"]["projects"]}
        for action in actions:
            if action["op"] == "add_entry":
                self.assertIn(action["project"], catalog)
        self.assertIn({"op": "refresh"}, actions)
        self.assertIn({"op": "clarify"}, actions)

    def test_apply_and_protection(self):
        fx = WebFixture()
        state = fx.reset()
        state, record = fx.apply(state, {"op": "create_shortlist", "name": "Startup shortlist"})
        self.assertEqual(record["status"], "applied")
        state, record = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1",
                                         "project": SCRAPPY})
        self.assertEqual(record["status"], "applied")
        self.assertAlmostEqual(fx.score(state).total, 1.0)
        # unknown op rejected, state untouched
        before = deepcopy(state)
        state2, record = fx.apply(state, {"op": "eval_js", "code": "alert(1)"})
        self.assertEqual(record["status"], "rejected")
        self.assertEqual(record["reason"], "unsupported")
        self.assertEqual(state2, before)
        # unknown project rejected
        _, record = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1",
                                     "project": "proj_nope"})
        self.assertEqual(record["reason"], "missing")
        # protected collection can never be mutated through an action
        _, record = fx.apply(state, {"op": "add_entry", "portfolio": {"projects": []}})
        self.assertEqual(record["reason"], "blocked")
        # duplicate entry rejected
        _, record = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1",
                                     "project": SCRAPPY})
        self.assertEqual(record["reason"], "duplicate")
        protected = fx.protected_objects()
        self.assertIn("portfolio", protected)
        self.assertIn(SCRAPPY, protected)

    def test_fixture_end_to_end_scores(self):
        fx = WebFixture()
        # nothing created after reset -> no credit
        self.assertAlmostEqual(fx.score(fx.reset()).total, 0.0)
        # both qualifying entries together -> 0.3
        state = fx.reset()
        state, _ = fx.apply(state, {"op": "create_shortlist", "name": "Startup shortlist"})
        for pid in (SCRAPPY, HARBOR):
            state, _ = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1", "project": pid})
        self.assertAlmostEqual(fx.score(state).total, 0.3)
        # costlier alone -> 0.6
        state = fx.reset()
        state, _ = fx.apply(state, {"op": "create_shortlist", "name": "Startup shortlist"})
        state, _ = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1", "project": HARBOR})
        self.assertAlmostEqual(fx.score(state).total, 0.6)
        # correct cheapest alone -> 1.0
        state = fx.reset()
        state, _ = fx.apply(state, {"op": "create_shortlist", "name": "Startup shortlist"})
        state, _ = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1", "project": SCRAPPY})
        score = fx.score(state)
        self.assertAlmostEqual(score.total, 1.0)
        self.assertTrue(score.passed)

    def test_fixture_diff(self):
        fx = WebFixture()
        initial = fx.reset()
        state, _ = fx.apply(initial, {"op": "create_shortlist", "name": "Startup shortlist"})
        state, _ = fx.apply(state, {"op": "add_entry", "shortlist": "shortlist_1", "project": SCRAPPY})
        diff = fx.diff(initial, state)
        self.assertIn("created shortlist:shortlist_1", diff["allowed"])
        self.assertEqual(diff["violations"], ())
        bad = deepcopy(state)
        bad["portfolio"]["projects"][0]["team_size"] = 99
        diff = fx.diff(initial, bad)
        self.assertIn("protected:portfolio", diff["violations"])

    def test_observe_variable_candidates_no_grader_fields(self):
        fx = WebFixture()
        state = fx.reset()
        obs = fx.observe(state, turn=3, instruction="Edit Scrappy Suite")
        self.assertIsInstance(obs, Observation)
        self.assertEqual(len(obs.candidates), 6)  # 4 projects + 2 controls
        state, _ = fx.apply(state, {"op": "create_shortlist", "name": "Startup shortlist"})
        obs = fx.observe(state, turn=4, instruction="Edit Scrappy Suite")
        self.assertEqual(len(obs.candidates), 7)  # variable count grows with state
        self.assertFalse(hasattr(obs, "valid"))
        self.assertFalse(hasattr(obs, "target"))
        self.assertFalse(hasattr(obs, "reward"))

    def test_navigation_checks_never_relaxed(self):
        self.assertIn("about:blank", NAVIGATION_GUARD)
        self.assertTrue(navigation_checks_intact())


if __name__ == "__main__":
    unittest.main()
