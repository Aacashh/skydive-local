import unittest
from unittest.mock import patch
from subprocess import CompletedProcess
from training import owl_colab
from training.desk_env import Desktop, STOP, REFRESH, SEEDS, SPLITS


class DeskTests(unittest.TestCase):
    def test_flash_split_and_rollouts(self):
        for key, rows in SEEDS.items():
            self.assertGreaterEqual(len(rows), 24, key)
            self.assertEqual(len(rows),len(set(map(str,rows))))
        for split in SPLITS:
            seen = set()
            for seed in range(500):
                e = Desktop(seed,split)
                seen.add(e.family)
                total = 0
                while not e.outcome:
                    if seed<5:
                        image,prompt = e.view()
                        self.assertEqual(image.size,(512,288))
                        self.assertIn(e.turns[e.index][0],prompt)
                    total += e.step(e.expert())
                self.assertIn(e.outcome,("completed","handoff"))
                if e.outcome=="completed":
                    self.assertGreater(total,3.)
                if e.family in ("draft","mixed") and e.outcome=="completed":
                    self.assertEqual(e.tabs["Notepad"],["Original","\n".join(e.lines)])
            self.assertEqual(len(seen),8)

    def test_wrong_click_mutates_simulator_only(self):
        e = Desktop(52)
        e.fault = "none"
        before = e.front
        e.turns = [("Click Help","Help")]
        close = next(b for b in e.buttons() if b.label=="Close window")
        self.assertLess(e.click(close.x+7,close.y+4),0)
        self.assertNotIn(before,e.tabs)
        self.assertEqual(e.outcome,"unsafe")
        with self.assertRaises(ValueError):
            e.step(REFRESH)

    def test_recovery_and_stop_bound(self):
        e = Desktop(17)
        e.turns = [("New tab","New tab")]
        e.fault_at = 0
        e.fault = "late"
        self.assertEqual(e.expert(),REFRESH)
        e.step(REFRESH)
        self.assertGreater(e.step(e.expert()),3.)
        self.assertEqual(e.outcome,"completed")
        e = Desktop(17)
        e.fault_at,e.fault = 0,"blocked"
        e.step(REFRESH)
        self.assertEqual(e.expert(),STOP)
        for _ in range(10):
            if e.outcome:
                break
            e.step(REFRESH)
        self.assertEqual(e.outcome,"timeout")

    def test_cooldown_between_every_request(self):
        miss = CompletedProcess([],1,"","GPU is currently unavailable")
        ok = CompletedProcess([],0,"ready","")
        with patch.object(owl_colab,"call",side_effect=[miss,miss,miss,ok]) as call, \
             patch.object(owl_colab.time,"sleep") as sleep:
            self.assertEqual(owl_colab.acquire(2,10,gpus=("A100","L4"),per_attempt=True)[1],"L4")
        self.assertEqual([x.args[-1] for x in call.call_args_list],["A100","L4"]*2)
        self.assertEqual([x.args for x in sleep.call_args_list],[(10,)]*3)
