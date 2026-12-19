"""CPU-only tests for the Phase 5 desk trainer factoring (06-refactor.md section 5).

No torch on this host: the pure-logic modules (desk_replay, desk_objective,
desk_collect) are tested directly, torch-dependent paths are exercised through
their pure-Python mirrors, and the bundle/import-path tests run in a temporary
empty directory that simulates the /content layout.
"""

import ast
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import zipfile

from training import desk_colab, desk_collect, desk_env, desk_eval, desk_objective, desk_policy, desk_replay
import training.desk_train as desk_train
from training.desk_collect import Step, demonstrations, play
from training.desk_objective import (UpdateRow, MovingMean, advantage_rows,
                                     check_consistency, cross_entropy_row,
                                     discount_returns, legal_indices,
                                     normalized_probs, partition_fresh,
                                     reference_row_losses, selected_logp)
from training.desk_replay import (ReplayPool, SIMULATOR_FILES, combined_digest,
                                  select_seeds, simulator_digest)

REPO_ROOT = Path(__file__).resolve().parent.parent


def worker_bundle_files():
    """desk_worker's explicit write list, parsed from its source (it imports
    google.colab at top level, so it cannot be imported on this host)."""
    source = (desk_colab.HERE/"desk_worker.py").read_text(encoding="utf8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BUNDLE_FILES":
                    return [elt.value for elt in node.value.elts]
    raise AssertionError("BUNDLE_FILES not found in desk_worker.py")


class FakeEnv:
    """Minimal stand-in for the Desktop public interface (no PIL/torch)."""

    def __init__(self, seed, split="train", length=3):
        self.seed = seed
        self.split = split
        self.family = "fake"
        self.fault = "none"
        self.steps = 0
        self.outcome = None
        self.length = length

    def view(self):
        return ("view", self.seed, self.steps)

    def expert(self):
        return self.steps % 2

    def step(self, action):
        self.steps += 1
        if self.steps >= self.length:
            self.outcome = "completed"
            return 1.0
        return 0.0


class ReplaySeedTests(unittest.TestCase):
    def test_select_seeds_reproduces_original_branch_logic(self):
        rng_a = random.Random(217)
        pool = ReplayPool()
        pool.extend([5, 6, 7])
        seeds = select_seeds(rng_a, pool, count=8)
        # The trainer's original inline expression, replayed on a fresh RNG.
        rng_b = random.Random(217)
        hard = deque(maxlen=512)
        hard.extend([5, 6, 7])
        expected = [rng_b.choice(hard) if hard and i < 2 else rng_b.randrange(2**31)
                    for i in range(8)]
        self.assertEqual(seeds, expected)
        # Fresh and replay counters are kept separate.
        self.assertEqual(pool.replay_count, 2)
        self.assertEqual(pool.fresh_count, 6)

    def test_empty_pool_draws_all_fresh(self):
        rng_a = random.Random(99)
        pool = ReplayPool()
        seeds = select_seeds(rng_a, pool, count=8)
        rng_b = random.Random(99)
        self.assertEqual(seeds, [rng_b.randrange(2**31) for _ in range(8)])
        self.assertEqual((pool.replay_count, pool.fresh_count), (0, 8))

    def test_pool_is_capped(self):
        pool = ReplayPool(capacity=512)
        pool.extend(range(600))
        self.assertEqual(len(pool), 512)
        self.assertEqual(pool.seeds[0], 88)    # oldest dropped first
        self.assertEqual(pool.seeds[-1], 599)

    def test_eligibility_change_clears_pool_explicitly(self):
        pool = ReplayPool(revision="rev-a")
        pool.extend([1, 2, 3])
        self.assertFalse(pool.set_revision("rev-a"))   # same revision keeps seeds
        self.assertEqual(len(pool), 3)
        self.assertTrue(pool.set_revision("rev-b"))     # changed revision remaps
        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.cleared, 1)
        self.assertEqual(pool.revision, "rev-b")

    def test_combined_digest_is_order_independent_and_sensitive(self):
        a = combined_digest({"x": b"1", "y": b"2"})
        self.assertEqual(a, combined_digest({"y": b"2", "x": b"1"}))
        self.assertNotEqual(a, combined_digest({"x": b"1", "y": b"3"}))
        self.assertNotEqual(a, combined_digest({"x": b"1"}))

    def test_simulator_digest_tracks_every_source(self):
        with TemporaryDirectory() as tmp:
            for name in SIMULATOR_FILES:
                (Path(tmp)/name).write_bytes(name.encode())
            before = simulator_digest(tmp)
            self.assertEqual(before, simulator_digest(tmp))
            (Path(tmp)/"desk_state.py").write_bytes(b"changed")
            self.assertNotEqual(before, simulator_digest(tmp))


class ObjectiveTests(unittest.TestCase):
    def test_discount_returns_hand_computed(self):
        rewards = [1.0, 2.0, 3.0]
        totals = discount_returns(rewards)
        self.assertAlmostEqual(totals[2], 3.0)
        self.assertAlmostEqual(totals[1], 2.0 + 0.96*3.0)
        self.assertAlmostEqual(totals[0], 1.0 + 0.96*(2.0 + 0.96*3.0))

    def test_advantage_rows_reverse_order_scale_and_stamps(self):
        path = [("v0", 0, 9, 1.0, -0.5), ("v1", 1, 8, 2.0, -0.7)]
        rows, totals = advantage_rows(path, 0.6, behavior=4)
        self.assertEqual([r.view for r in rows], ["v1", "v0"])  # reverse order
        self.assertAlmostEqual(rows[0].advantage, (2.0-0.6)/3)
        self.assertAlmostEqual(rows[1].advantage, (1.0 + 0.96*2.0 - 0.6)/3)
        self.assertEqual(totals, [2.0, 1.0 + 0.96*2.0])
        self.assertEqual([r.rollout_logp for r in rows], [-0.7, -0.5])
        self.assertEqual([r.behavior for r in rows], [4, 4])
        self.assertEqual([r.teacher for r in rows], [8, 9])

    def test_moving_mean_uses_09_decay(self):
        mean = MovingMean()
        first = mean.update([2.0, 4.0])
        self.assertAlmostEqual(first, 0.9*0.0 + 0.1*3.0)
        second = mean.update([2.0, 4.0])
        self.assertAlmostEqual(second, 0.9*first + 0.1*3.0)
        with self.assertRaises(ValueError):
            mean.update([])

    def test_constant_reward_groups_give_no_relative_signal(self):
        # Identical episodes in a group receive identical advantages.
        path = [("v", 0, 0, 1.0), ("v", 1, 1, 1.0)]
        rows_a, _ = advantage_rows(path, 0.3, 0)
        rows_b, _ = advantage_rows(path, 0.3, 0)
        self.assertEqual([r.advantage for r in rows_a],
                         [r.advantage for r in rows_b])
        # A baseline equal to the constant return yields exactly zero advantage.
        single = [("v", 0, 0, 2.0)]
        rows, _ = advantage_rows(single, 2.0, 0)
        self.assertEqual(rows[0].advantage, 0.0)
        # The moving mean converges to a constant return stream.
        mean = MovingMean()
        for _ in range(400):
            mean.update([2.0, 2.0])
        self.assertAlmostEqual(mean.value, 2.0, places=9)
        rows, _ = advantage_rows(single, mean.value, 0)
        self.assertAlmostEqual(rows[0].advantage, 0.0, places=9)

    def test_stopping_rewards_propagate_discounted_credit(self):
        rewards = [0.0, 0.0, 1.0]   # terminal stop reward only
        totals = discount_returns(rewards)
        self.assertAlmostEqual(totals[2], 1.0)
        self.assertAlmostEqual(totals[1], 0.96)
        self.assertAlmostEqual(totals[0], 0.96**2)
        path = [("v", a, a, r) for a, r in enumerate(rewards)]
        rows, _ = advantage_rows(path, 0.0, 0)
        # Rows are reverse order: the stopping decision first.
        self.assertAlmostEqual(rows[0].advantage, 1.0/3)
        self.assertAlmostEqual(rows[1].advantage, 0.96/3)
        self.assertAlmostEqual(rows[2].advantage, 0.96**2/3)

    def test_delayed_postconditions_reach_the_causing_action(self):
        # The effect lands two steps after the causing action at t=1.
        rewards = [0.0, 0.0, 0.0, 1.0]
        totals = discount_returns(rewards)
        self.assertAlmostEqual(totals[1], 0.96**2)
        self.assertGreater(totals[1], 0.0)
        path = [("v", a, a, r) for a, r in enumerate(rewards)]
        rows, _ = advantage_rows(path, 0.0, 0)
        by_action = {r.action: r.advantage for r in rows}
        self.assertAlmostEqual(by_action[1], 0.96**2/3)
        self.assertAlmostEqual(by_action[0], 0.96**3/3)

    def test_masked_actions_normalize_over_legal_choices_only(self):
        logits = [1.0, 2.0, 3.0, 4.0]
        legal = [True, False, True, False]
        probs = normalized_probs(logits, legal)
        self.assertEqual(probs[1], 0.0)
        self.assertEqual(probs[3], 0.0)
        self.assertAlmostEqual(probs[0] + probs[2], 1.0)
        # Matches a softmax computed over the legal subset alone.
        top = 3.0
        z = math.exp(1.0-top) + math.exp(3.0-top)
        self.assertAlmostEqual(probs[0], math.exp(1.0-top)/z)
        self.assertAlmostEqual(probs[2], math.exp(3.0-top)/z)
        self.assertAlmostEqual(selected_logp(logits, 0, legal), math.log(probs[0]))
        with self.assertRaises(ValueError):
            selected_logp(logits, 1, legal)          # illegal action
        with self.assertRaises(ValueError):
            legal_indices(4, [False]*4)              # no legal choices
        with self.assertRaises(ValueError):
            legal_indices(4, [True, False])           # width mismatch

    def test_consistency_check_same_legal_choices_rollout_vs_update(self):
        logits = [0.5, -0.2, 1.1]
        rollout_logp = selected_logp(logits, 2)
        # Identical distributions pass and return the update-time value.
        self.assertAlmostEqual(check_consistency(rollout_logp, logits, 2), rollout_logp)
        # A stale sample (the selected action's logit shifted) is rejected.
        shifted = [x + (5.0 if i == 2 else 0.0) for i, x in enumerate(logits)]
        with self.assertRaises(ValueError):
            check_consistency(rollout_logp, shifted, 2)
        # Within tolerance passes.
        check_consistency(rollout_logp, [x + 1e-9 for x in logits], 2)
        # Different legal sets in rollout and update are rejected.
        with self.assertRaises(ValueError):
            check_consistency(rollout_logp, logits, 2,
                              rollout_legal=[True, True, True],
                              update_legal=[True, True, False])
        # The same mask on both sides passes.
        mask = [True, False, True]
        masked_logp = selected_logp(logits, 2, mask)
        check_consistency(masked_logp, logits, 2,
                          rollout_legal=mask, update_legal=mask)

    def test_stale_behavior_versions_are_partitioned_out(self):
        rows = [UpdateRow(None, 0, 0, 0.0, None, b) for b in (0, 1, 2, 2)]
        fresh, stale = partition_fresh(rows, 2)
        self.assertEqual((len(fresh), len(stale)), (2, 2))
        fresh, stale = partition_fresh(rows, 0)
        self.assertEqual((len(fresh), len(stale)), (1, 3))

    def test_expert_sets_sum_probability_mass(self):
        logits = [0.0, 1.0, 2.0]
        probs = normalized_probs(logits)
        # A set of equally valid experts sums their mass.
        self.assertAlmostEqual(cross_entropy_row(logits, (1, 2)),
                               -math.log(probs[1] + probs[2]))
        # A single teacher reduces to standard cross-entropy.
        self.assertAlmostEqual(cross_entropy_row(logits, (2,)), -math.log(probs[2]))
        # Summing over a set never exceeds the best single-teacher loss.
        self.assertLessEqual(cross_entropy_row(logits, (1, 2)),
                             cross_entropy_row(logits, (1,)))
        with self.assertRaises(ValueError):
            cross_entropy_row(logits, ())                 # empty expert set
        with self.assertRaises(ValueError):
            cross_entropy_row(logits, (5,))                # out of range
        with self.assertRaises(ValueError):
            cross_entropy_row(logits, (0,), legal=[False, True, True])

    def test_reference_loss_matches_control_formula(self):
        logits = [0.1, 0.2, 0.3]
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        z = sum(exps)
        probs = [e/z for e in exps]
        logp = [math.log(p) for p in probs]
        entropy = -sum(p*lp for p, lp in zip(probs, logp))
        row = UpdateRow(None, 1, 2, 0.5)   # action 1, teacher 2, advantage 0.5
        expected_reward = -0.01*entropy - logp[1]*0.5 + 0.25*(-logp[2])
        got = reference_row_losses([logits], [row], "reward")[0]
        self.assertAlmostEqual(got, expected_reward, places=12)
        # Warm stage is plain cross-entropy toward the teacher.
        self.assertAlmostEqual(reference_row_losses([logits], [row], "warm")[0],
                               -logp[2], places=12)

    def test_finite_gradients_and_extreme_logits(self):
        row = UpdateRow(None, 2, 1, 0.4, -0.9, 0)
        logits = [0.3, -0.1, 0.7, 0.2]

        def loss_at(values):
            return reference_row_losses([values], [row], "reward")[0]

        eps = 1e-5
        for i in range(len(logits)):
            plus, minus = list(logits), list(logits)
            plus[i] += eps
            minus[i] -= eps
            grad = (loss_at(plus) - loss_at(minus))/(2*eps)
            self.assertTrue(math.isfinite(grad), f"gradient {i} not finite")
        # Extreme logit magnitudes stay finite (stable log-sum-exp).
        extreme = UpdateRow(None, 1, 0, 0.4, None, 0)
        for values in ([1000.0, -1000.0, 0.0], [-1000.0, -1000.0, -1000.0]):
            loss = reference_row_losses([values], [extreme], "reward")[0]
            self.assertTrue(math.isfinite(loss))

    def test_collected_steps_flow_into_update_rows(self):
        path = [Step(("v", 0), 1, 0, 0.5, -0.3), Step(("v", 1), 2, 1, 1.0, -0.8)]
        rows, totals = advantage_rows(path, 0.2, behavior=3)
        self.assertEqual([r.rollout_logp for r in rows], [-0.8, -0.3])  # reverse
        self.assertEqual([r.behavior for r in rows], [3, 3])
        logits = [[0.1, 0.4, 0.2], [0.3, 0.1, 0.5]]
        losses = reference_row_losses(logits, rows, "reward")
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(math.isfinite(l) for l in losses))


class CollectTests(unittest.TestCase):
    def test_demonstrations_streams_expert_decisions(self):
        rng = random.Random(5)
        stream = demonstrations(rng, lambda seed: FakeEnv(seed, length=2))
        items = [next(stream) for _ in range(4)]
        # Two decisions per episode, then a fresh episode starts at step 0.
        self.assertEqual([view[2] for view, _ in items], [0, 1, 0, 1])
        self.assertEqual([action for _, action in items], [0, 1, 0, 1])
        self.assertEqual(items[0][0][1], items[1][0][1])   # same episode seed
        self.assertEqual(items[2][0][2], 0)                 # new episode reset

    def test_play_records_steps_logps_and_micro_batches(self):
        envs = [FakeEnv(1, length=2), FakeEnv(2, length=3), FakeEnv(3, length=2)]
        batches = []

        def act(views, sample):
            batches.append(len(views))
            return [(i % 2, -0.1*(i+1)) for i in range(len(views))]

        paths = play(envs, act, micro=2, sample=True)
        self.assertEqual([len(p) for p in paths], [2, 3, 2])
        self.assertTrue(batches)
        self.assertTrue(all(b <= 2 for b in batches))
        for env, path in zip(envs, paths):
            for t, step in enumerate(path):
                self.assertEqual(step.view, ("view", env.seed, t))
                self.assertEqual(step.teacher, t % 2)
                self.assertEqual(step.reward, 1.0 if t == len(path)-1 else 0.0)
                self.assertIn(step.action, (0, 1))
                self.assertIsNotNone(step.rollout_logp)

    def test_play_rejects_wrong_choice_count(self):
        with self.assertRaises(ValueError):
            play([FakeEnv(1, length=1)], lambda views, sample: [], micro=2)

    def test_action_schema_versions(self):
        self.assertEqual(desk_collect.TASK_SCHEMA, "desk-turns/v1")
        self.assertEqual(desk_collect.action_schema("ABCDEFGHIJ"), "desk-letters/10")
        self.assertEqual(desk_collect.action_schema("AB"), "desk-letters/2")


class BundleTests(unittest.TestCase):
    def test_bundle_lists_match_and_include_eval_and_factored_modules(self):
        worker = set(worker_bundle_files())
        colab = set(desk_colab.BUNDLE) | set(desk_colab.ROOT_BUNDLE)
        self.assertEqual(worker, colab)
        for required in ("desk_train.py", "desk_eval.py", "desk_collect.py",
                         "desk_policy.py", "desk_objective.py", "desk_replay.py",
                         "desk_env.py", "desk_tasks.py", "desk_state.py",
                         "desk_render.py", "decision.py", "turns.json",
                         "requirements.txt"):
            self.assertIn(required, worker)
            self.assertIn(required, colab)

    def test_bundle_construction_compiles_every_source(self):
        files = desk_colab.bundle_files()
        self.assertEqual(set(files), set(desk_colab.BUNDLE) | set(desk_colab.ROOT_BUNDLE))
        for name, data in files.items():
            self.assertTrue(data, name)
            if name.endswith(".py"):
                compile(data, name, "exec")
        self.assertEqual(desk_colab.simulator_revision(files),
                         desk_colab.simulator_revision(files))

    def test_extraction_import_paths_and_one_cpu_episode_in_empty_dir(self):
        files = desk_colab.bundle_files()
        worker_list = worker_bundle_files()
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)/"desk.zip"
            with zipfile.ZipFile(bundle, "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)
                z.writestr("gpu.txt", "L4")
            content = Path(tmp)/"content"
            content.mkdir()
            # Extract exactly like desk_worker does, into an empty directory.
            with zipfile.ZipFile(bundle) as archive:
                for name in worker_list:
                    (content/name).write_bytes(archive.read(name))
            self.assertEqual({p.name for p in content.iterdir()}, set(worker_list))

            # Import paths: flat imports of the trainer and every factored
            # module must succeed with no torch/transformers/peft imported.
            code = (
                "import sys, os; sys.path.insert(0, os.getcwd());"
                "import desk_train, desk_collect, desk_objective, desk_replay,"
                " desk_policy, desk_eval, desk_env;"
                "heavy = [m for m in ('torch','transformers','peft') if m in sys.modules];"
                "print('heavy=' + repr(heavy));"
                "print('schema=' + desk_train.TASK_SCHEMA + '/' + desk_train.ACTION_SCHEMA);"
                "print('IMPORT_OK')"
            )
            out = subprocess.run([sys.executable, "-B", "-c", code],
                                 capture_output=True, text=True, cwd=content)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("heavy=[]", out.stdout)
            self.assertIn("schema=desk-turns/v1/desk-letters/10", out.stdout)
            self.assertIn("IMPORT_OK", out.stdout)

            # One CPU episode plus a factored collect/objective/replay pipeline.
            code2 = "\n".join((
                "import sys, os, random; sys.path.insert(0, os.getcwd())",
                "from desk_env import Desktop",
                "import desk_collect, desk_objective, desk_replay",
                "env = Desktop(3)",
                "while not env.outcome: env.step(env.expert())",
                "assert env.outcome in ('completed','handoff'), env.outcome",
                "print('outcome=' + env.outcome)",
                "envs = [Desktop(11), Desktop(12)]",
                "paths = desk_collect.play(envs,",
                "     lambda views, sample: [(0, -1.0)]*len(views), micro=2)",
                "assert all(e.outcome for e in envs)",
                "base = desk_objective.MovingMean()",
                "rows, totals = [], []",
                "for path in paths:",
                "    r, t = desk_objective.advantage_rows(path, base.value, 0)",
                "    rows += r; totals += t",
                "base.update(totals)",
                "pool = desk_replay.ReplayPool(revision='rev')",
                "seeds = desk_replay.select_seeds(random.Random(7), pool)",
                "assert len(seeds) == 8 and pool.fresh_count == 8",
                "assert pool.replay_count == 0",
                "print('rows=' + str(len(rows)))",
                "print('EPISODE_OK')",
            ))
            out2 = subprocess.run([sys.executable, "-B", "-c", code2],
                                  capture_output=True, text=True, cwd=content)
            self.assertEqual(out2.returncode, 0, out2.stderr)
            self.assertIn("outcome=", out2.stdout)
            self.assertIn("EPISODE_OK", out2.stdout)


def make_parent(root, run, files, *, metrics_overrides=None, seeds=(1, 2, 3),
                drop_schema=False):
    """Build a fake prior-run bundle for previous_round tests."""
    folder = Path(root)/run
    folder.mkdir(parents=True, exist_ok=True)
    metrics = dict(dataset=sha256(files["turns.json"]).hexdigest(),
                   updates=[dict(stage="reward", step=1)],
                   base="base", revision="rev",
                   task_schema=desk_colab.TASK_SCHEMA,
                   action_schema=desk_colab.ACTION_SCHEMA,
                   simulator=desk_colab.simulator_revision(files))
    if drop_schema:
        del metrics["task_schema"]
        del metrics["action_schema"]
    if metrics_overrides:
        metrics.update(metrics_overrides)
    with zipfile.ZipFile(folder/"output.zip", "w") as z:
        z.writestr("metrics.json", json.dumps(metrics))
        z.writestr("replay.json", json.dumps(list(seeds)))
        z.writestr("reward/adapter_model.safetensors", b"weights")
    return folder


class PreviousRoundTests(unittest.TestCase):
    def setUp(self):
        self.files = desk_colab.bundle_files()
        self.digest = sha256(self.files["turns.json"]).hexdigest()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = "aakash-l4-0123456789"

    def previous(self, **kwargs):
        make_parent(self.tmp.name, self.run, self.files, **kwargs)
        return desk_colab.previous_round(self.run, self.digest, self.files,
                                         output_root=self.tmp.name)

    def test_happy_path_keeps_seeds_and_stamps_schema(self):
        out = self.previous()
        parent = json.loads(out["parent.json"])
        self.assertEqual(parent["seeds"], [1, 2, 3])
        self.assertFalse(parent["replay_remapped"])
        self.assertEqual(parent["task_schema"], desk_colab.TASK_SCHEMA)
        self.assertEqual(parent["action_schema"], desk_colab.ACTION_SCHEMA)
        self.assertEqual(parent["simulator"], desk_colab.simulator_revision(self.files))
        self.assertEqual(out["parent.safetensors"], b"weights")

    def test_rejects_task_schema_mismatch(self):
        with self.assertRaises(ValueError):
            self.previous(metrics_overrides=dict(task_schema="desk-turns/v0"))

    def test_rejects_action_schema_mismatch(self):
        with self.assertRaises(ValueError):
            self.previous(metrics_overrides=dict(action_schema="desk-letters/4"))

    def test_rejects_bundle_without_schema_versions(self):
        with self.assertRaises(ValueError):
            self.previous(drop_schema=True)

    def test_rejects_dataset_mismatch(self):
        with self.assertRaises(ValueError):
            self.previous(metrics_overrides=dict(dataset="0"*64))

    def test_rejects_non_reward_checkpoint(self):
        with self.assertRaises(ValueError):
            self.previous(metrics_overrides=dict(updates=[dict(stage="warm")]))

    def test_rejects_invalid_replay_list(self):
        with self.assertRaises(ValueError):
            self.previous(seeds=(2**31,))
        with self.assertRaises(ValueError):
            self.previous(seeds=("x",))

    def test_rejects_bad_run_name(self):
        make_parent(self.tmp.name, self.run, self.files)
        with self.assertRaises(ValueError):
            desk_colab.previous_round("not-a-run", self.digest, self.files,
                                      output_root=self.tmp.name)

    def test_simulator_change_clears_replay_pool_explicitly(self):
        out = self.previous(metrics_overrides=dict(simulator="old-revision"))
        parent = json.loads(out["parent.json"])
        self.assertEqual(parent["seeds"], [])         # remapped, not carried over
        self.assertTrue(parent["replay_remapped"])
        self.assertEqual(parent["simulator"], desk_colab.simulator_revision(self.files))


class TrainWiringTests(unittest.TestCase):
    def test_orchestrator_constants(self):
        self.assertEqual(desk_train.TASK_SCHEMA, "desk-turns/v1")
        self.assertEqual(desk_train.ACTION_SCHEMA, "desk-letters/10")
        self.assertEqual((desk_train.WARM, desk_train.ONLINE), (256, 192))
        self.assertEqual(desk_train.BASE, "docling-project/DeskForge-Qwen3.5-4B")
        self.assertEqual(desk_train.REV, "72337e2fe9e8489ee324c40ea16da49d14b480ff")

    def test_orchestrator_wires_factored_modules_and_eval(self):
        self.assertIs(desk_train.desk_collect, desk_collect)
        self.assertIs(desk_train.desk_objective, desk_objective)
        self.assertIs(desk_train.desk_replay, desk_replay)
        self.assertIs(desk_train.desk_policy, desk_policy)
        self.assertIs(desk_train.desk_eval, desk_eval)
        self.assertIs(desk_train.Desktop, desk_env.Desktop)
        self.assertEqual(desk_train.LETTERS, desk_env.LETTERS)

    def test_desk_train_importable_without_torch(self):
        code = ("import sys; import training.desk_train; "
                "print([m for m in ('torch','transformers','peft') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True, cwd=REPO_ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_factored_modules_importable_without_torch(self):
        code = ("import sys;"
                "import training.desk_collect, training.desk_objective,"
                " training.desk_replay, training.desk_policy;"
                "print([m for m in ('torch','transformers','peft') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-B", "-c", code],
                             capture_output=True, text=True, cwd=REPO_ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
