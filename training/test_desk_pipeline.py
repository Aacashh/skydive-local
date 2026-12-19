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
                self.assertTrue(all(c.args == (10,) for c in sleep.call_args_list))
                self.assertTrue(all(c.args[1:] == ("new","--gpu","A100") for c in call.call_args_list))
                stop.assert_called_once_with(phase.call_args.args[0])
