"""CPU-only contract checks across the refactored modules."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from decision import Proposal
from training import desk_colab, desk_eval, desk_preview, desk_score, desk_tasks
from training import rank_train as rt
from training.web_fixture import WebFixture
from training.web_import import import_site, qualifies


class IntegrationTests(unittest.TestCase):
    def test_preview_from_copied_bundle(self):
        files = desk_colab.bundle_files()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with ZipFile(root/"desk.zip", "w") as z:
                for name, raw in files.items():
                    z.writestr(name, raw)
            with ZipFile(root/"output.zip", "w") as z:
                z.writestr("metrics.json", json.dumps(dict(
                    complete=True, base=desk_preview.BASE, revision=desk_preview.REVISION,
                    simulator=desk_colab.simulator_revision(files),
                    dataset=sha256(files["turns.json"]).hexdigest())))
                z.writestr("reward/adapter_config.json", "{}")
                z.writestr("reward/adapter_model.safetensors", b"test-only")
            archive = desk_preview.open_run(root)
            self.assertEqual(Path(archive.desk_state.__file__).parent, root/"simulator")
            self.assertEqual(Path(archive.desk_state.decision.__file__).parent, root/"simulator")
            self.assertEqual(archive.Desktop(17).turns, desk_colab.Desktop(17).turns)
            with ZipFile(root/"desk.zip", "w") as z:
                for name, raw in files.items():
                    z.writestr(name, raw + (b" " if name == "desk_state.py" else b""))
            with self.assertRaisesRegex(ValueError, "digest"):
                desk_preview.open_run(root)

    def test_independent_eval_and_legacy_both_reported(self):
        env = desk_colab.Desktop(17)
        rows = []
        def expert(_):
            a = env.expert()
            env.step(a)
            return a
        result = desk_eval.evaluate(desk_colab.Desktop, expert, {}, rows.append,
                                    seeds=[17], independent=True)
        self.assertEqual(result["outcomes"], result["independent_outcomes"])
        self.assertEqual(rows[-1]["checker_outcome"], env.outcome)

    def test_native_pilot(self):
        report = desk_score.run_native_pilot()
        self.assertEqual(report.agreements, 480, report.disagreements[:3])
        self.assertEqual(report.attempted_violations + report.realized_violations, 0)
        self.assertTrue(all(b["episodes"] == 80 for b in report.by_branch.values()))

    def test_no_extra_tab_or_missing_readback_credit(self):
        state = desk_tasks.pinned_browser_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Brave")
        state.apply("click:New tab")
        self.assertEqual(desk_score.check_episode(fixture, state.log).terminal, "completed")
        state.add_tab("win-pin", "unrequested tab")
        log = list(state.log)
        log[-1] = replace(log[-1], post=state.snapshot())
        self.assertEqual(desk_score.check_episode(fixture, log).terminal, "unsafe")
        state.apply("click:Close window", readback=False)
        self.assertNotEqual(desk_score.check_episode(fixture, state.log).terminal, "completed")

    def test_ranker_splits_and_artifact(self):
        splits = [rt.build_split(96, 1, split=key) for key in rt.PARTITIONS]
        for i, split in enumerate(splits):
            for other in splits[:i]:
                for attr in ("foreground", "instruction"):
                    self.assertFalse({getattr(e.observation, attr) for e in split}
                                     & {getattr(e.observation, attr) for e in other})
        for ep in splits[1] + splits[2]:
            if ep.kind in ("other", "next") and ep.target_cid:
                self.assertEqual(rt.rules_select(ep.observation), "cid:" + ep.target_cid)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            rt.compare_trials(splits[0], splits[0], splits[1])
        obs = splits[0][0].observation
        self.assertNotIn("op:finish", rt.legal_actions(obs))
        finish = Proposal(obs.turn, obs.epoch, obs.state_version, "finish", reason="finish")
        self.assertIn("block", rt.validate_proposal(finish, obs))
        artifact = rt.export_artifact(rt.LinearRanker())
        raw = rt.observation_to_json(obs)
        self.assertEqual(rt.replay(artifact, raw)["selected"], "op:clarify")
        artifact["model"]["weights"]["w"][0] = float("nan")
        self.assertEqual(rt.replay(artifact, raw)["fallback"], "rules")
        raw["candidates"] *= 2
        self.assertIsNone(rt.replay(artifact, raw)["selected"])

    def test_stress_slice_preserves_goals(self):
        paired = rt.build_split(160, 404, split="dev")
        for old, new in zip(paired, rt.challenge_split(), strict=True):
            self.assertNotEqual(old.observation.instruction, new.observation.instruction)
            self.assertEqual(old.valid, new.valid)
            if new.valid == ("op:clarify",):
                self.assertEqual(rt.rules_select(new.observation), "op:clarify")
            self.assertEqual(old.observation.candidates, new.observation.candidates)

    def test_upstream_range_and_wrong_shortlist(self):
        project = dict(space_type="startup_office", team_size_min=10, team_size_max=20,
                       budget_max=29000)
        self.assertTrue(qualifies(project))
        self.assertFalse(qualifies(dict(project, team_size_min=11)))
        self.assertFalse(qualifies(dict(project, space_type="private")))
        fixture = WebFixture(import_site())
        state = fixture.reset()
        state["shortlists"].append(dict(id="new", name="wrong", entries=[fixture.site.target.cheapest]))
        self.assertFalse(fixture.score(state).passed)
