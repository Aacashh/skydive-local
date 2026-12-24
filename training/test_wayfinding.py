"""CPU-only checks. No CLI calls, app execution, downloads or voice data needed."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import importlib.util
import tempfile

from . import workflow_colab as launcher
from .wayfinding import Panel, scenes, trace, render
from .wayfind_train import FILES, ROOT, train, select
from .wayfind_local import replay


class NavigationTraining(TestCase):
    def test_solver_and_splits(self):
        for split in ("train","dev","transfer"):
            outcomes = {trace(scene)[1] for scene in scenes(split,15,96,12)}
            self.assertEqual(outcomes,{"completed","handoff","restored"})

    def test_same_request_different_observation(self):
        for index in range(8):
            clean = Panel("train",index*2)
            missing = Panel("train",index*2+1)
            self.assertEqual(clean.text,missing.text)
            self.assertNotEqual(render(clean.observe()),render(missing.observe()))
            self.assertEqual(trace(clean)[1],"completed")
            self.assertEqual(trace(missing)[1],"handoff")

    def test_no_credit_for_no_movement(self):
        a,b = [Panel("dev",2*(8*3+3)+i) for i in range(2)]
        self.assertEqual(render(a.observe()),render(b.observe()))
        for s in (a,b):
            s.step(s.expert())
            s.step(next(i for i,c in enumerate(s.observe().candidates) if c.ops==("finish",)))
        self.assertEqual((a.end,b.end),("completed","false_finish"))

    def test_transfer_never_selects(self):
        clean = dict(hazards=0,successful=45,outcomes={"completed":39})
        self.assertEqual(select({"supervised":clean,"reward":dict(clean,hazards=1,successful=90)}),
                         "supervised")

    def test_upload_and_wait(self):
        self.assertTrue(all((ROOT/f).is_file() for f in FILES))
        self.assertFalse(any("replay" in f or "human" in f or "runs" in f for f in FILES))
        replies = [SimpleNamespace(returncode=1,stdout="",stderr="503 service unavailable"),
                   SimpleNamespace(returncode=0)]
        with patch.object(launcher.cli,"call",side_effect=replies),patch.object(launcher.cli.time,"sleep") as sleep:
            _,gpu = launcher.cli.acquire(0,120,gpus=("A100","L4"),per_attempt=True)
        self.assertEqual(gpu,"L4")
        sleep.assert_called_once_with(120)

    def test_local_eval_counts_abstention(self):
        case = dict(source="speech",key="a",ranking=dict(prompt="?",labels=["item A","blocked"],expected="blocked"))
        self.assertEqual(replay(lambda *_:0,[case])["summary"]["speech"]["missed_block"],1)

    def test_train_and_save(self):
        if not importlib.util.find_spec("torch"):
            self.skipTest("Use training environment")
        with tempfile.TemporaryDirectory() as tmp:
            report = train(Path(tmp)/"run",smoke=True)
            self.assertTrue(report["complete"])
            self.assertEqual(set(report["transfer"]),{"supervised","reward"})
            self.assertTrue(any(s["paired_delta"] for s in report["updates"]))
