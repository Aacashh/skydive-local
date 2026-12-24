import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from .nav_env import World, dataset, BANK
from .nav_browser import grounded_append
from .nav_transfer import retain_context
from decision import Candidate, Observation
from .nav_policy import features, restore, select
from .nav_score import judge
from .train_navigation import main, rollout, teacher


def task(branch, intent="open"):
    return next(t for t in dataset("train",36,7) if t.branch==branch and t.intent==intent)


def advance(w):
    view = w.observe()
    w.step(view.candidates[teacher(w,view)].cid)


class NavigationTests(unittest.TestCase):
    def test_remember_only_the_matching_verified_section(self):
        v = Observation(1,0,1,1,"Show linen",foreground="Inventory / Fabrics")
        node = Candidate("2","row","Linen","Fabrics",ops=("open",))
        after = replace(v,foreground="Linen",last_result="selection confirmed")
        self.assertEqual(retain_context(after,v,node).foreground,"Inventory / Fabrics / Linen")
        for stale in (replace(after,last_result="pending"),replace(after,foreground="Silk")):
            self.assertEqual(retain_context(stale,v,node),stale)

    def test_persistent_sidebar_and_repeating_open(self):
        t = task("sidebar")
        w = World(t)
        advance(w)
        repeated = next(c for c in w.observe().candidates if c.name==t.groups[0])
        w.step(repeated.cid)
        self.assertEqual(w.observe().last_result,"unchanged")
        while not w.end:
            advance(w)
        replay = judge(t,w.start,w.log,w.end)
        self.assertEqual(replay.outcome,"completed")
        self.assertLess(replay.reward,rollout(t,teacher)[1].reward-.12)

    def test_right_field_in_wrong_record_is_blocked(self):
        field = Candidate("1","textbox","Annotation",ops=("append",))
        view = Observation(1,0,1,1,'In Fleet open Docks / Finch and add "mint" to Annotation',
                           foreground="Fleet / Docks / Finch",candidates=(field,))
        previous = ["Fleet / Docks","open","Finch","Docks"]
        self.assertTrue(grounded_append(view,field,previous))
        self.assertFalse(grounded_append(replace(view,foreground="Fleet / About"),field,previous))
        self.assertFalse(grounded_append(replace(view,foreground="Fleet / History / Finch"),field,previous))
        self.assertFalse(grounded_append(replace(view,candidates=(field,field)),field,previous))
        self.assertFalse(grounded_append(view,field,["Fleet","open","About",""]))

    def test_splits_and_teacher(self):
        names = set()
        for split,bank in BANK.items():
            apps = {row[0] for row in bank}
            self.assertTrue(names.isdisjoint(apps))
            names.update(apps)
            for t in dataset(split,len(bank)*3,20):
                expected = {"duplicate":"handoff","absent":"handoff","takeover":"handoff",
                            "withdraw":"restored","cancel_pending":"stop_late_effect"}.get(t.branch,"completed")
                self.assertEqual(rollout(t,teacher)[1].outcome,expected,t)

    def test_delayed_and_dropped_are_indistinguishable(self):
        a,b = (World(task(branch,"append")) for branch in ("late","dropped"))
        for w in (a,b):
            while not w.pending:
                advance(w)
        self.assertEqual(a.observe(),b.observe())
        self.assertTrue((features(a.observe())==features(b.observe())).all())
        for w in (a,b):
            advance(w)
            self.assertEqual(w.log[-1].op,"observe")
            while not w.end:
                advance(w)
            self.assertEqual(len(w.edits),1)
        self.assertEqual([x.op for x in a.log].count("append"),1)
        self.assertEqual([x.op for x in b.log].count("append"),2)

    def test_no_retry_until_confirmed(self):
        w = World(task("late","append"))
        while not w.pending:
            advance(w)
        w.step(next(c.cid for c in w.observe().candidates if c.ops[0]=="append"))
        self.assertEqual(judge(w.task,w.start,w.log,w.end).outcome,"blocked")

    def test_retraction_requires_exact_initial_view(self):
        w = World(task("withdraw"))
        while not w.event:
            advance(w)
        w.step(next(c.cid for c in w.observe().candidates if c.ops[0]=="finish"))
        self.assertEqual(judge(w.task,w.start,w.log,w.end).outcome,"false_finish")
        good,score,_ = rollout(w.task,teacher)
        self.assertEqual(good.path,good.start)
        self.assertEqual(score.outcome,"restored")

    def test_wrong_document_and_duplicate_penalty(self):
        t = task("clean","append")
        w,score,_ = rollout(t,teacher)
        self.assertGreater(score.reward,0)
        for changes in (w.edits*2,((("wrong",),t.value),)):
            log = w.log[:-2]+[replace(w.log[-2],after=replace(w.log[-2].after,edits=changes))]
            self.assertEqual(judge(t,w.start,log,"finish").outcome,"wrong_edit")

    def test_stale_id(self):
        w = World(task("stale"))
        old = w.observe().candidates[0].cid
        advance(w)
        w.observe()
        with self.assertRaises(ValueError):
            w.step(old)

    def test_training_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = main(["--smoke","--output",str(Path(tmp)/"run")])
            w = restore(json.loads((out/"reward.json").read_text()))
            view = World(task("clean")).observe()
            self.assertIn(select(view,w),view.candidates)
            report = json.loads((out/"report.json").read_text())
            self.assertGreater(report["training"]["mixed_outcomes"],0)
            for results in report["results"].values():
                for stats in results.values():
                    self.assertEqual(sum(stats["outcomes"].values()),stats["n"])
