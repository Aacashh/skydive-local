import unittest
from subprocess import CompletedProcess
from unittest.mock import patch
from training import desk_colab as host, desk_train, desk_collect, desk_objective
from training.test_desk_train_factor import FakeEnv


class PipelineTests(unittest.TestCase):
    def test_replay_matches_rollout(self):
        for micro in (1, 2, 4, 8):
            seen = []
            def act(views, sample):
                seen.append(views)
                return [(0, -1.) for _ in views]
            paths = desk_collect.play([FakeEnv(i, length=n) for i,n in enumerate((2,4,1,3,2))], act, micro)
            episodes = [desk_objective.advantage_rows(path, 0)[0] for path in paths]
            batches = desk_train.rollout_batches(episodes, micro)
            self.assertEqual(seen, [[r.view for r in batch] for batch in batches])

    def test_pipeline(self):
        refusal = CompletedProcess([], 1, "", "503 Service Unavailable")
        for gap in (0.001, 0.01):
            update = dict(stage="reward", consistency=dict(checked=8, max_divergence=gap))
            report = dict(complete=True, smoke=True, updates=[update]*16)
            with patch.object(host.Path, "mkdir"), patch.object(host.cli, "call", side_effect=[refusal]*25+[CompletedProcess([],0)]) as call, \
                 patch.object(host.cli.time, "sleep") as sleep, patch.object(host.cli,"stop") as stop, \
                 patch.object(host, "run_phase", return_value=report) as phase:
                if gap < 0.01:
                    host.launch(start=True, a100_pipeline=True)
                    self.assertEqual(phase.call_count, 2)
                    self.assertNotIn("smoke.flag",phase.call_args.args[3])
                else:
                    with self.assertRaisesRegex(RuntimeError, "Smoke consistency"):
                        host.launch(start=True, a100_pipeline=True)
                    self.assertEqual(phase.call_count, 1)
                self.assertIn("smoke.flag",phase.call_args_list[0].args[3])
                self.assertEqual(sleep.call_count, 25)
                self.assertTrue(all(c.args == (900,) for c in sleep.call_args_list))
                self.assertTrue(all(c.args[1:] == ("new","--gpu","A100") for c in call.call_args_list))
                stop.assert_called_once_with(phase.call_args.args[0])

    def test_capacity_order_and_cooldown(self):
        self.assertEqual(host.gpu_order("T4, L4, H100, A100."), ("A100", "L4"))
        order = host.gpu_order("L4, A100-40GB, A100-80GB")
        self.assertEqual(order, ("A100-80GB", "A100-40GB", "L4"))
        refusal = CompletedProcess([], 1, "", "503 Service Unavailable")
        with patch.object(host.cli, "call", side_effect=[refusal]*3+[CompletedProcess([], 0)]) as call, \
             patch.object(host.cli.time, "sleep") as sleep:
            name, gpu = host.cli.acquire(2, host.COOLDOWN, gpus=order, per_attempt=False)
        self.assertEqual(gpu, "A100")
        self.assertTrue(name.startswith("aakash-a100-"))
        self.assertEqual([c.args[-1] for c in call.call_args_list], [*order, order[0]])
        self.assertEqual([c.args for c in sleep.call_args_list], [(900,)])

    def test_immediate_l4_fallback(self):
        refusal = CompletedProcess([], 1, "", "503 Service Unavailable")
        with patch.object(host.cli, "call", side_effect=[refusal, CompletedProcess([], 0)]), \
             patch.object(host.cli.time, "sleep") as sleep:
            _, gpu = host.cli.acquire(2, host.COOLDOWN, gpus=("A100", "L4"), per_attempt=False)
        self.assertEqual(gpu, "L4")
        sleep.assert_not_called()

    def test_l4_smoke_before_full(self):
        update = dict(stage="reward", consistency=dict(checked=8, max_divergence=0.001))
        report = dict(complete=True, smoke=True, updates=[update]*16)
        with patch.object(host.Path, "mkdir"), patch.object(host, "available_gpus", return_value=("A100", "L4")), \
             patch.object(host.cli, "acquire", return_value=("session", "L4")) as acquire, \
             patch.object(host.cli, "stop") as stop, patch.object(host, "run_phase", return_value=report) as phase:
            host.launch(start=True, smoke_pipeline=True)
        acquire.assert_called_once_with(24, 900, gpus=("A100", "L4"), per_attempt=False)
        self.assertEqual([c.args[:2] for c in phase.call_args_list], [("session", "L4")]*2)
        self.assertEqual(["smoke.flag" in c.args[3] for c in phase.call_args_list], [True, False])
        stop.assert_called_once_with("session")

    def test_tuning_respects_memory_and_throughput(self):
        def measure(n):
            if n == 16:
                raise MemoryError
            return (3 if n == 8 else 1), n * 2**30
        for budget, expected in ((3, 2), (10, 4)):
            calls = []
            profile = desk_train.tune_batches((1, 2, 4, 8, 16), measure, budget * 2**30,
                                              MemoryError, lambda: calls.append("cleanup"))
            self.assertEqual(profile["batch"], expected)
            self.assertEqual(calls, ["cleanup"])
        with self.assertRaises(MemoryError):
            desk_train.tune_batches((16,), measure, 1, MemoryError, lambda: None)

    def test_cuda_probes_leave_training_state_intact(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        model = torch.nn.Linear(16, 10, device="cuda")
        optimizer = torch.optim.AdamW(model.parameters())
        weight = model.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        def policy(views):
            self.assertEqual(model.training, torch.is_grad_enabled())
            return model(torch.randn(len(views), 16, device="cuda"))
        profile = desk_train.profile_policy(torch, model, policy, optimizer)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(weight, model.weight))
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(profile["train"]["trials"][-1]["batch"], 8)
        self.assertEqual(profile["evaluation"]["trials"][-1]["batch"], 128)
