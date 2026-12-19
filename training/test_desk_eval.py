"""CPU-only tests for training/desk_eval.py using a fake environment and policy.

No torch, no model, no Tk and no host input: the environment and policy are
injected as plain callables, and eval/train mode restore is verified with a fake
model object (torch is imported lazily and is absent on this host).
"""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from io import StringIO

from training.desk_eval import (PROVENANCE, build_manifest, evaluate,
                                run_episodes, source_digest)

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeEnv:
    """Minimal stand-in for the Desktop public interface (no PIL/torch)."""

    def __init__(self, seed, split="train", max_steps=3):
        self.seed = seed
        self.split = split
        self.family = "fake"
        self.fault = "none"
        self.steps = 0
        self.outcome = None
        self.max_steps = max_steps

    def view(self):
        return ("view", self.seed, self.steps)

    def expert(self):
        return 0

    def step(self, action):
        self.steps += 1
        if self.steps >= self.max_steps:
            self.outcome = "completed"
            return 1.0
        return 0.0


def fake_policy(view):
    return 0


class FakeModel:
    """Records eval()/train() calls; mimics a torch module's mode flags."""

    def __init__(self):
        self.training = True
        self.calls = []

    def eval(self):
        self.training = False
        self.calls.append("eval")

    def train(self):
        self.training = True
        self.calls.append("train")


def manifest_for(seeds, stage="warm", provenance="fresh"):
    return build_manifest(split="dev", seeds=seeds, stage=stage, provenance=provenance)


class EvalLoopTests(unittest.TestCase):
    def test_one_row_per_step_and_final_row_per_seed(self):
        rows = []
        seeds = [0, 1, 2]
        summary = evaluate(lambda s: FakeEnv(s, max_steps=3), fake_policy,
                           manifest_for(seeds), rows.append, seeds=seeds)
        kinds = [r["kind"] for r in rows]
        self.assertEqual(kinds.count("manifest"), 1)
        self.assertEqual(kinds.count("step"), 9)   # 3 envs x 3 steps
        self.assertEqual(kinds.count("seed"), 3)   # one final row per seed
        self.assertEqual(kinds[0], "manifest")     # manifest leads the stream
        # Aggregate summary matches the trainer's original shape.
        self.assertEqual(summary["episodes"], 3)
        self.assertEqual(summary["outcomes"], {"completed": 3})
        self.assertEqual(summary["steps"], 9)
        self.assertEqual(summary["by_task"], {"fake": {"completed": 3}})
        seed_rows = [r for r in rows if r["kind"] == "seed"]
        self.assertEqual({r["seed"] for r in seed_rows}, {0, 1, 2})
        for r in seed_rows:
            self.assertEqual(r["outcome"], "completed")
            self.assertEqual(r["steps"], 3)
            self.assertEqual(r["reward"], 1.0)
        step_rows = [r for r in rows if r["kind"] == "step"]
        # Round-robin across envs (like the original play): each seed steps 1,2,3.
        for seed in seeds:
            self.assertEqual([r["step"] for r in step_rows if r["seed"] == seed],
                             [1, 2, 3])

    def test_file_like_writer(self):
        buf = StringIO()
        evaluate(lambda s: FakeEnv(s, max_steps=2), fake_policy,
                 manifest_for([0]), buf, seeds=[0])
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        kinds = [l["kind"] for l in lines]
        self.assertEqual(kinds.count("step"), 2)
        self.assertEqual(kinds.count("seed"), 1)
        self.assertEqual(kinds.count("manifest"), 1)

    def test_run_episodes_returns_paths(self):
        envs = [FakeEnv(0, max_steps=2), FakeEnv(1, max_steps=4)]
        paths = run_episodes(envs, fake_policy)
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(paths[0]), 2)
        self.assertEqual(len(paths[1]), 4)
        for path in paths:
            for view, action, expert, reward in path:
                self.assertEqual(action, 0)
                self.assertEqual(expert, 0)

    def test_eval_mode_restored_to_training(self):
        model = FakeModel()
        seen_during = []

        def policy(view):
            seen_during.append(model.training)
            return 0

        evaluate(lambda s: FakeEnv(s, max_steps=2), policy,
                 manifest_for([0, 1]), None, seeds=[0, 1], model=model)
        self.assertTrue(seen_during)
        self.assertTrue(all(t is False for t in seen_during),
                        "policy must run in explicit eval mode")
        self.assertTrue(model.training, "training mode must be restored afterward")
        self.assertEqual(model.calls[0], "eval")
        self.assertEqual(model.calls[-1], "train")

    def test_eval_mode_preserves_existing_eval(self):
        model = FakeModel()
        model.eval()
        model.calls.clear()
        evaluate(lambda s: FakeEnv(s, max_steps=1), fake_policy,
                 manifest_for([0]), None, seeds=[0], model=model)
        self.assertFalse(model.training, "a model already in eval mode stays in eval")

    def test_mode_restored_on_policy_error(self):
        model = FakeModel()

        def bad(view):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            evaluate(lambda s: FakeEnv(s, max_steps=2), bad,
                     manifest_for([0]), None, seeds=[0], model=model)
        self.assertTrue(model.training, "training mode restored even on error")


class ManifestTests(unittest.TestCase):
    def test_manifest_fields_and_digests(self):
        with TemporaryDirectory() as tmp:
            sim = Path(tmp) / "desk_env.py"
            sim.write_bytes(b"simulator-v1")
            data = Path(tmp) / "turns.json"
            data.write_bytes(b"dataset-v1")
            m = build_manifest(
                split="test", seeds=[7, 8, 9], stage="reward", provenance="parent_init",
                simulator=sim, data=data,
                task_schema="desk-turns/v1", action_schema="desk-letters/10",
                simulator_revision="simrev", checker_revision="checkrev",
                data_revision="datarev", processor_revision="procrev",
                base_revision="baserev", adapter_revision="adapterrev",
                dtype="bfloat16", quantization="nf4", hardware="L4")
            self.assertEqual(m["provenance"], "parent_init")
            self.assertEqual(m["stage"], "reward")
            self.assertEqual(m["split"], "test")
            self.assertEqual(m["seeds"], [7, 8, 9])
            self.assertEqual(m["task_schema"], "desk-turns/v1")
            self.assertEqual(m["action_schema"], "desk-letters/10")
            for key in ("simulator_revision", "checker_revision", "data_revision",
                        "processor_revision", "base_revision", "adapter_revision"):
                self.assertIsNotNone(m[key], key)
            self.assertEqual(m["dtype"], "bfloat16")
            self.assertEqual(m["quantization"], "nf4")
            self.assertEqual(m["hardware"], "L4")
            self.assertEqual(m["source_digests"]["simulator"],
                             sha256(b"simulator-v1").hexdigest())
            self.assertEqual(m["source_digests"]["data"],
                             sha256(b"dataset-v1").hexdigest())
            self.assertEqual(source_digest(sim), sha256(b"simulator-v1").hexdigest())

    def test_provenance_labels(self):
        for label in PROVENANCE:
            m = build_manifest(split="dev", seeds=[0], stage="warm", provenance=label)
            self.assertEqual(m["provenance"], label)
        self.assertEqual(set(PROVENANCE), {"fresh", "parent_init", "exact_resume"})
        with self.assertRaises(ValueError):
            build_manifest(split="dev", seeds=[0], stage="warm", provenance="bogus")

    def test_manifest_row_carries_labels(self):
        rows = []
        evaluate(lambda s: FakeEnv(s, max_steps=1), fake_policy,
                 manifest_for([0], stage="reward", provenance="exact_resume"),
                 rows.append, seeds=[0])
        header = rows[0]
        self.assertEqual(header["kind"], "manifest")
        self.assertEqual(header["manifest"]["stage"], "reward")
        self.assertEqual(header["manifest"]["provenance"], "exact_resume")


class CpuImportTests(unittest.TestCase):
    def test_importable_without_model_or_tk_dependencies(self):
        code = ("import sys; import training.desk_eval; "
                "print([m for m in ('torch','transformers','peft','PIL','tkinter')"
                " if m in sys.modules])")
        out = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True, cwd=REPO_ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]",
                         "desk_eval must not import torch/transformers/peft/PIL/tkinter")


if __name__ == "__main__":
    unittest.main()
