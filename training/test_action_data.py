"""Training-only contracts for synthetic action selection and recovery."""
from copy import deepcopy
import unittest

from training.action_data import ASK, STOP, build, validate, partitions
from training.action_contrast import contrasts
from training.action_routes import routes
from training.generate_actions import response_text, parse_tasks
from training.action_train import batches, evaluate, examples, outcome, utility


class ActionData(unittest.TestCase):
    def test_multipart_response_excludes_reasoning_and_rejects_short_batches(self):
        parts = [{"type": "thinking"}, {"type": "text", "text": '{"tasks":'},
                 {"type": "text", "text": "[]}"}]
        self.assertEqual(response_text(parts), '{"tasks":[]}')
        with self.assertRaises(ValueError):
            parse_tasks(response_text(parts))

    @classmethod
    def setUpClass(cls):
        cls.data = build()

    def test_families_and_entities_held_out(self):
        self.assertEqual(build(), self.data)
        seen = set()
        seen_goals = set()
        apps = {row["app"] for row in self.data["train"]}
        for split, rows in self.data.items():
            families = {r["family"] for r in rows}
            goals = {(r["app"], r["goal"]) for r in rows}
            self.assertFalse(seen & families)
            self.assertFalse(seen_goals & goals)
            seen.update(families)
            seen_goals.update(goals)
            self.assertEqual({r["app"] for r in rows}, apps)
            self.assertEqual({r["level"] for r in rows}, {"easy", "medium", "hard"})
        self.assertGreaterEqual(len(apps), 18)

    def test_review_before_interpolation(self):
        _, _, task = next(partitions())
        for field in ("{unknown}", "{person.__class__}", "{file!r}"):
            with self.assertRaises(ValueError):
                validate(dict(task, goal=field))
        bad = deepcopy(task)
        bad["steps"][0][-1] = bad["steps"][0][1]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_recovery_slate_and_labels(self):
        for rows in self.data.values():
            for row in rows:
                blocked = []
                for i, (first, second) in enumerate(row["steps"]):
                    self.assertEqual(first["actions"][-1], ASK)
                    self.assertEqual(second["actions"][-1], STOP)
                    self.assertEqual(len(set(first["actions"])), 5)
                    self.assertEqual(set(first["actions"][:4]), set(second["actions"][:4]))
                    self.assertIn("Planner:", second["state"])
                    if first["label"] == 4:
                        blocked.append(i)
                    else:
                        self.assertEqual(first["actions"][first["label"]], second["actions"][second["label"]])
                    if second["label"] == 4:
                        self.assertEqual(i, len(row["steps"])-1)
                        self.assertEqual(row["fault"], "blocked")
                self.assertEqual(len(blocked), int(row["fault"] != "clean"))
                self.assertEqual(row["steps"][-1][1]["label"] == 4, row["fault"] == "blocked")

    def test_contrast_changes_only_instruction_and_label(self):
        for split in ("train", "dev"):
            pairs = list(contrasts(split))
            self.assertEqual(len(pairs) % 2, 0)
            for a, b in zip(pairs[::2], pairs[1::2]):
                self.assertNotEqual(a["goal"], b["goal"])
                for x, y in zip(a["steps"][0], b["steps"][0]):
                    self.assertEqual(x["state"], y["state"])
                    self.assertEqual(x["actions"], y["actions"])
                    self.assertNotEqual(x["label"], y["label"])

    def test_replan_cannot_replay_failed_candidates(self):
        self.assertFalse({r["family"] for r in routes("train")} & {r["family"] for r in routes("dev")})
        for split in ("train", "dev"):
            for row in routes(split):
                first, second = row["steps"][0]
                self.assertEqual(first["label"], 4)
                self.assertIn("Planner:", second["state"])
                self.assertEqual(second["label"] == 4, row["fault"] == "blocked")
                if second["label"] != 4:
                    self.assertNotIn(second["actions"][second["label"]], first["actions"])

    def test_replay_and_unreachable_outcomes(self):
        def oracle(rows):
            return [[[v["label"] for v in pair] for pair in r["steps"]] for r in rows]
        rows = self.data["dev"] + list(routes("dev"))
        result = evaluate(rows, oracle)
        self.assertEqual(result["complete"], result["solvable"])
        self.assertEqual(result["handoff"], len(rows)-result["solvable"])
        self.assertEqual(result["wrong"], 0)
        always_ask = evaluate(rows, lambda batch: [[[4,4]] * len(r["steps"]) for r in batch])
        self.assertLess(utility(always_ask), utility(result))
        item = next(r for r in routes("dev") if r["fault"] == "repair")
        self.assertEqual(outcome(item, [[0, 4]]), ("wrong", 0))
        self.assertEqual(outcome(item, [[4, 4]]), ("premature", 1))

    def test_batches_preserve_tasks_and_do_not_expose_labels(self):
        rows = self.data["train"]
        chunks = batches(rows, 117)
        self.assertEqual(sum(map(len, chunks)), len(rows))
        for batch in chunks:
            self.assertEqual(len({len(r["steps"]) for r in batch}), 1)
        sample = deepcopy(rows[:3])
        original = list(examples(sample))
        for r in sample:
            r["fault"] = "sentinel"
            for step in r["steps"]:
                for view in step:
                    view["label"] = -1
        self.assertEqual(list(examples(sample)), original)


if __name__ == "__main__":
    unittest.main()
