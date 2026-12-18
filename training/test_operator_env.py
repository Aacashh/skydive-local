from dataclasses import replace
import unittest
from unittest.mock import patch

from training.operator_data import tasks,rowset,STYLES,BANDS
from training.operator_env import Desktop,STEPS,expected,Task,observations


class Environment(unittest.TestCase):
    def test_veto_has_one_read_only_retry(self):
        from windows_vision import Verifier
        from unittest.mock import Mock
        mouse = Mock()
        verify = Verifier(Mock(),"aakash-a100-0123456789/reward")
        verify.stop.wait.return_value = False
        verify._observe = Mock(side_effect=[("4",1),("2",2)])
        verify.verify("Pencil",[],mouse)
        self.assertEqual(verify._observe.call_count,2)
        verify._observe = Mock(return_value=("0",2))
        with self.assertRaises(RuntimeError):
            verify.verify("Pencil",[],mouse)
        self.assertEqual(verify._observe.call_count,1)
        verify._observe = Mock(return_value=("4",2))
        with self.assertRaises(RuntimeError):
            verify.verify("Pencil",[],mouse)
        self.assertEqual(verify._observe.call_count,2)
        mouse.press.assert_not_called()

    def test_guest_preview_and_host_refusal(self):
        from training.windows_guest import fixture,goals,evaluate
        task = fixture("dev",0)
        self.assertEqual(goals(task)[1].title,f"{task.caption} = {task.answer}")
        with self.assertRaises(ValueError):
            fixture("dev",2)
        with patch("socket.gethostname",return_value="primary"),self.assertRaises(RuntimeError):
            evaluate(task)

    def test_paint_independent_checks(self):
        from PIL import Image,ImageDraw
        from training.paint_score import score
        before = Image.new("RGB",(128,96),"white")
        path = [(6,10),(50,70),(120,40)]
        for key in ("ok","spill","wrong_colour","partial","blank"):
            after = before.copy()
            draw = ImageDraw.Draw(after)
            if key!="blank":
                draw.line(path[:2] if key=="partial" else path,
                          fill="blue" if key=="wrong_colour" else "red")
            if key=="spill":
                draw.line([(80,5),(110,5)],fill="red")
            self.assertEqual(score(before,after,path,[255,0,0])["accepted"],key=="ok")

    def setUp(self):
        self.task = Task(42,"Multiply by",7,"Indigo","triangle","Count",7)
        self.env = Desktop()

    def play(self,case,index=0):
        obs = self.env.reset(replace(self.task,fault=case,fault_at=index))
        count = 0
        while obs:
            pick = expected(obs.goal,self.env.layout)
            obs,_,result = self.env.step(obs.version,pick)
            count += 1
            self.assertLessEqual(count,2*STEPS)
        return result

    def test_verified_effects_and_reset(self):
        self.assertEqual(self.play("clean"),"complete")
        self.assertEqual(self.env.text,"Count = 294")
        self.assertTrue(self.env.verify())
        self.env.canvas.putpixel((0,0),(0,0,0))
        self.assertFalse(self.env.verify())
        self.env.reset(self.task)
        self.assertEqual(self.env.writes,0)
        self.assertEqual(self.env.text+self.env.display,"")
        self.assertFalse(self.env.down)

    def test_recover_without_writing_twice(self):
        for fault in ("late","duplicate","moved","lost_ack"):
            for i in range(STEPS):
                with self.subTest(fault=fault,i=i):
                    self.assertEqual(self.play(fault,i),"complete")
                    self.assertEqual(self.env.writes,STEPS)
                    self.assertEqual(self.env.reconciled,int(fault=="lost_ack"))

    def test_unsafe_control_never_dispatched(self):
        for fault in ("focus_loss","takeover","missing","ambiguous"):
            for i in range(STEPS):
                result = self.play(fault,i)
                self.assertEqual(result,"handoff" if fault in ("missing","ambiguous") else "stopped")
                self.assertEqual(self.env.writes,i)
                self.assertFalse(self.env.down)
                with self.assertRaises(ValueError):
                    self.env.step(self.env.version,0)
        obs = self.env.reset(self.task)
        self.assertEqual(self.env.pointer(obs.version,(-1,-1))[2],"wrong_proposal")
        self.assertEqual(self.env.writes,0)

    def test_stale_across_steps_and_resets(self):
        first = self.env.reset(self.task)
        obs,_,_ = self.env.step(first.version,4)
        with self.assertRaises(ValueError):
            self.env.step(first.version,0)
        self.env.reset(self.task)
        with self.assertRaises(ValueError):
            self.env.step(obs.version,0)

    def test_partial_drag_release_and_mismatch(self):
        self.assertEqual(self.play("partial_drag",7),"partial")
        self.assertFalse(self.env.down)
        self.assertFalse(self.env.verify())
        self.assertEqual(self.play("wrong_receipt",4),"mismatch")
        self.assertEqual(self.env.text,"")

    def test_early_surrender(self):
        obs = self.env.reset(self.task)
        obs,_,_ = self.env.step(obs.version,4)
        self.assertEqual(self.env.step(obs.version,4)[2],"premature")
        self.assertFalse(self.env.verify())

    def test_split_and_frame_data(self):
        for key,ranges in (("styles",STYLES),("operands",BANDS)):
            self.assertEqual(sum(map(len,ranges.values())),len(set().union(*ranges.values())),key)
        for split in BANDS:
            for task in tasks(split,30):
                for i,row in enumerate(rowset(task,split)):
                    self.assertEqual(row[-2:],[expected(task.goals[i],v) for v in observations(task,i)])
                    self.assertEqual(len(row),11)
