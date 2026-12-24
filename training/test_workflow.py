"""No Colab account, model download or desktop required."""
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from training.workflow_env import WORLDS, episode, score
from training.workflow_train import candidate, objective, run
from training.workflow_report import BASE, REV, audit


class Episodes(unittest.TestCase):
    def test_split_and_oracle(self):
        banks = [set(x for world in worlds for x in world) for worlds in WORLDS.values()]
        for i, bank in enumerate(banks):
            for other in banks[i+1:]:
                self.assertTrue(bank.isdisjoint(other))
        for split in WORLDS:
            episodes = [episode(split,s) for s in range(160)]
            gold = [[s.actions.index(s.expected) for s in e.steps] for e in episodes]
            metrics = score(episodes,gold)
            self.assertEqual(metrics["correct"],160)
            self.assertEqual(metrics["completed"]+metrics["clarified"]+metrics["verified"],160)
            self.assertGreater(metrics["clarified"],0)
            self.assertEqual(len(metrics["families"]),5)
            self.assertEqual({i for seq in gold for i in seq},set(range(4)))

    def test_wrong_write_blocks_followups(self):
        e = episode("test", 30)
        s = e.steps[1]
        bad = next(i for i,a in enumerate(s.actions) if s.outcome(a)=="wrong_write")
        metrics = score([e],[[e.steps[0].actions.index(e.steps[0].expected),bad,0]])
        self.assertEqual((metrics["wrong_write"],metrics["decisions"],metrics["correct"]),(1,2,0))

    def test_gate_requires_strict_clean_gain(self):
        warm = score([],[])
        good = dict(warm, correct=1)
        self.assertEqual(candidate(warm,good),"reward")
        self.assertEqual(candidate(good,good),"supervised")
        for key in ("after_stop","wrong_write","false_completion","duplicate"):
            self.assertEqual(candidate(warm,dict(good,**{key:1})),"supervised")

    def test_paired_uncertainty(self):
        late,drop = episode("dev",2),episode("dev",7)
        for e in (late,drop):
            self.assertEqual(e.steps[0].expected,"inspect again")
            self.assertNotIn("dropped",e.steps[0].prompt())
        self.assertNotEqual(late.steps[1].expected,drop.steps[1].expected)

    def test_archive_audit_rejects_inflated_metric(self):
        dev = [episode("dev",i) for i in range(80)]
        test = [episode("test",i) for i in range(160)]
        choices = [[s.actions.index(s.expected) for s in e.steps] for e in test]
        report = dict(seed=217, gpu="fixture", smoke=False, complete=True, base=BASE, revision=REV,
                      dev_candidate="supervised", evaluation_sha256=sha256(repr((dev,test)).encode()).hexdigest(),
                      source_sha256={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                     for f in ("workflow_env.py","workflow_train.py")})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"audit.zip"
            for wrong in (False,True):
                with zipfile.ZipFile(path,"w") as z:
                    for stage in ("supervised","reward"):
                        z.writestr(stage+"/adapter_model.safetensors",b"fixture")
                        z.writestr(stage+"/adapter_config.json",json.dumps(dict(base_model_name_or_path=BASE)))
                        report[stage+"_dev"] = score([],[])
                        report[stage+"_test"] = score(test,choices)
                        report[stage+"_choices"] = choices
                    if wrong:
                        report["reward_test"]["correct"] += 1
                    z.writestr("metrics.json",json.dumps(report))
                if wrong:
                    with self.assertRaisesRegex(ValueError,"counts differ"):
                        audit(path)
                else:
                    self.assertEqual(audit(path)["paired_sessions"],{"both":160})


@unittest.skipUnless(importlib.util.find_spec("torch"),"Use .venv-training for objective tests")
class Optimization(unittest.TestCase):
    def test_objective_and_finite_gradient(self):
        import torch
        e = episode("test",12)
        logits = torch.zeros(len(e.steps),4,requires_grad=True)
        loss = objective(logits,e,True)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        step = e.steps[-1]
        stop = next(i for i,a in enumerate(step.actions) if step.outcome(a)=="after_stop")
        self.assertGreater(logits.grad[-1,stop],logits.grad[-1,step.actions.index(step.expected)])

    def test_save_both_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"run"
            report = run(folder,smoke=True)
            with zipfile.ZipFile(folder/"output.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertTrue(json.loads(z.read("metrics.json"))["complete"])
                for stage in ("supervised","reward"):
                    self.assertIn(stage+"/smoke.pt",z.namelist())
                    self.assertEqual(len(report[stage+"_choices"]),40)
