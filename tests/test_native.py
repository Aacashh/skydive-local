import sys
import threading
import unittest
from unittest.mock import Mock, patch

from app.native_plan import desktop_plan, calculate
from training.windows_rl import WindowsReplay, score


class Plans(unittest.TestCase):
    def test_spoken_workflow(self):
        goals = desktop_plan("Calculate 42 times 7, then write the result in Notepad, then draw a house in Paint.")
        self.assertEqual([g.app for g in goals],["Calculator","Notepad","Paint"])
        self.assertEqual(goals[1].title,"Total = 294")

    def test_cross_app(self):
        steps = desktop_plan("Calculate 40 x 9 then write Total {result} in Notepad then draw a house in Paint")
        self.assertEqual([g.app for g in steps],["Calculator","Notepad","Paint"])
        self.assertEqual(steps[1].title,"Total 360")
        self.assertEqual(len(steps[2].payload),5)
        self.assertEqual(len(desktop_plan("Draw a house and a tree")[0].payload),7)
        self.assertEqual(desktop_plan("note Saved {result}",prior="0")[0].title,"Saved 0")
        self.assertEqual(calculate("12-40")[-1],"-28")

    def test_fail_closed(self):
        for text in ("note {result}","calculate 3**2","calculate 123456 * 123456",
                     "open powershell", "not draw house","draw house then submit it",
                     "note hi\tthere", "note hi then delete my notes", "draw a house and click share",
                     "draw house or tree", "note a"*350, "note a;"*6+"note b"):
            with self.subTest(text=text[:40]),self.assertRaises(ValueError):
                desktop_plan(text)

    def test_art_is_scoped(self):
        with patch("app.native_plan.plan",return_value=("Cloud",[{"app":"Notes"}])) as cloud:
            with self.assertRaises(ValueError):
                desktop_plan("note secret then draw a bird","test")
            self.assertEqual(cloud.call_args.args[0],"draw a bird")
            self.assertNotIn("secret",str(cloud.call_args))


    def test_auto_planner(self):
        with patch("app.native_plan.decompose",return_value="calculate 8 * 7 then note Total {result}") as remote:
            desktop_plan("calculate 8 * 7 then note {result}","key")
            for text in ("delete a draft","do not calculate 5","calculate 4**2","note {result}"):
                with self.assertRaises(ValueError):
                    desktop_plan(text,"key")
            remote.assert_not_called()
            routes = set()
            self.assertEqual(desktop_plan("Multiply eight by seven and record the total","key",
                                          routes=routes)[1].title,"Total 56")
            self.assertEqual(routes,{"mistral-5-flash"})
            remote.return_value = "open powershell"
            with self.assertRaises(ValueError):
                desktop_plan("do something","key")

    def test_scoped_art_cache(self):
        from app.native_plan import plan
        with patch("app.native_plan.plan",wraps=plan) as artist:
            desktop_plan("draw a house then draw a house")
            self.assertEqual(artist.call_count,1)
            desktop_plan("draw a house")
            self.assertEqual(artist.call_count,2)

class Replay(unittest.TestCase):
    def test_visual_tasks(self):
        from training.windows_visual_env import VisualTasks
        from PIL import Image
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as d:
            folder = Path(d)
            Image.new("RGB",(100,20)).save(folder/"panel.png")
            rows = [dict(name=str(i),box=[20*i,0,20*i+20,20]) for i in range(5)]
            (folder/"panels.json").write_text(json.dumps({"panel":dict(size=[100,20],items=rows)}))
            env = VisualTasks(folder)
            for case,end in [("late","complete"),("missing","handoff"),("takeover","stopped")]:
                obs = env.reset([("panel","0")],challenge=case)
                while obs:
                    obs,_,result = env.step(env.expected)
                self.assertEqual(result,end)
                with self.assertRaises(ValueError):
                    env.step(1)
            env.reset([("panel","1")],challenge="missing")
            self.assertEqual(env.step(1)[2],"wrong_proposal")

    def test_late_and_interrupted(self):
        env = WindowsReplay()
        self.assertEqual(env.reset([("launch",30),("target",0),("receipt",-2)]),"launch_0")
        self.assertEqual(env.step(80)[0],None)
        self.assertEqual(env.outcome,"hard_stop")
        with self.assertRaises(ValueError):
            env.step(80)

    def test_never_repeat_write(self):
        env = WindowsReplay()
        env.reset([("receipt",-1)])
        for _ in range(5):
            env.step(480)
        self.assertEqual(env.outcome,"handoff")
        self.assertEqual(env.time,2000)

    def test_fixed_score(self):
        outcomes = score({})["outcomes"]
        self.assertEqual(outcomes["verified"],2006)
        self.assertEqual(outcomes["verified"],outcomes["solvable"])


@unittest.skipUnless(sys.platform=="win32","Windows API")
class Native(unittest.TestCase):
    def test_control_marker_tracks_only_while_active(self):
        from app import agent_cursor as agent
        tip = object.__new__(agent.AgentCursor)
        tip.overlay, tip.hwnd = Mock(), 1
        tip.board = tip.layout = None
        with patch.object(agent, "position") as move, \
             patch.object(agent, "metric", side_effect={76:0,77:0,78:800,79:600}.get), \
             patch.object(agent, "cursor", return_value=(799,599)) as read:
            tip.hide()
            tip.refresh()
            read.assert_not_called()
            tip.update("follow", None)
            tip.refresh()
            self.assertEqual(tip.layout, (True, True, True))
            self.assertLessEqual(move.call_args.args[2] + 71, 799 - 40)
            tip.update("aim", (100,100))
            self.assertEqual(tip.layout, (False, False, False))
            self.assertGreaterEqual(move.call_args.args[2] + 14, 100 + 40)
            tip.refresh()
            read.assert_called_once()
            tip.update("follow", None)
            read.side_effect = RuntimeError("Pointer unavailable")
            tip.refresh()
            self.assertFalse(tip.following)
            self.assertTrue(move.call_args.args[-1] & 0x80)  # SWP_HIDEWINDOW

    def test_release_on_cancel(self):
        from app import windows_mouse as m
        mouse = object.__new__(m.Mouse)
        mouse.check = Mock()
        mouse.last = 10,10
        mouse.glide = Mock(side_effect=RuntimeError("cancel"))
        with patch.object(m,"emit") as emit, self.assertRaises(RuntimeError):
            mouse.press([(12,12)])
        self.assertFalse(mouse.down)
        self.assertEqual([c.args[0].data.mouse.flags for c in emit.call_args_list],[2,4])

    def test_editor_receipt(self):
        from app import windows_mouse as m
        mouse = object.__new__(m.Mouse)
        mouse.check = Mock()
        mouse.last = 10,10
        with patch.object(m,"emit") as emit, self.assertRaises(RuntimeError):
            mouse.write("abc",lambda:True,lambda:"z")
        self.assertEqual(emit.call_count,1)

    def test_takeover(self):
        from app import windows_mouse as m
        import time
        mouse = object.__new__(m.Mouse)
        mouse.stop = threading.Event()
        mouse.deadline = time.monotonic()+30
        mouse.bound = (1,"test",())
        mouse.hwnd = 1
        mouse.last = (10,10)
        mouse.down = False
        with patch.object(m,"pressed",return_value=0),patch.object(m,"identity",return_value=mouse.bound), \
             patch.object(m,"cursor",return_value=(11,10)),patch.object(m,"foreground",return_value=1):
            with self.assertRaisesRegex(RuntimeError,"control"):
                mouse.check()

    def test_native_receipts_and_abort(self):
        from app.windows_apps import execute
        goals = desktop_plan("calculate 12 * 7 then note Total {result}")
        stop = threading.Event()
        with patch("app.windows_apps.App") as app:
            app.return_value.calculate.return_value = "84"
            app.return_value.note.return_value = "Total 84"
            execute(goals,stop,lambda *args:None)
            app.return_value.note.assert_called_once_with("Total 84")
            app.reset_mock()
            app.return_value.calculate.side_effect = RuntimeError("wrong digits")
            with self.assertRaises(RuntimeError):
                execute(goals,stop,lambda *args:None)
            app.return_value.note.assert_not_called()
            app.reset_mock()
            stop.set()
            with self.assertRaises(RuntimeError):
                execute(goals,stop,lambda *args:None)
            app.assert_not_called()

    def test_independent_buttons(self):
        from app.windows_apps import App
        app = object.__new__(App)
        app.mouse,app.pointer,app.stop = Mock(),Mock(),Mock()
        app.vision = None
        app.app = "Calculator"
        c = Mock(ControlTypeName="ButtonControl")
        with patch("app.windows_apps.box",return_value=(0,0,100,100)),patch("app.windows_apps.visible",return_value=True), \
             patch("app.windows_apps.u.ControlFromPoint",return_value=c),patch("app.windows_apps.u.ControlsAreSame",return_value=True), \
             patch("app.windows_mouse.emit",side_effect=AssertionError):
            app.click(c)
            c.GetInvokePattern().Invoke.assert_called_once()
            app.mouse.glide.assert_not_called()
            app.mouse.press.assert_not_called()
            app.app = "Notepad"
            app.click(c)
            c.SetFocus.assert_called_once()

    def test_drawing_cursor(self):
        from app.agent_cursor import render_image
        import time
        pointer,stop = Mock(),threading.Event()
        strokes = desktop_plan("draw a line")[0].payload
        image = render_image(strokes,pointer,stop,time.monotonic()+3)
        self.assertNotEqual(image.getpixel((320,200)),(255,255,255))
        self.assertEqual(pointer.call_args.args,("hide",None))
        stop.set()
        with self.assertRaises(RuntimeError):
            render_image(strokes,pointer,stop,time.monotonic()+3)

    def test_cache_requires_new_capture(self):
        from windows_vision import Verifier,options_for
        from PIL import Image
        check = Verifier(threading.Event())
        choices = [(n,(1,1,21,21)) for n in "abcd"]
        check.job = Mock()
        check.answer = Mock(return_value=str(options_for("a",choices)[1]))
        with patch("windows_vision.ImageGrab.grab",return_value=Image.new("RGB",(20,20))) as grab:
            for i in range(2):
                check.verify("a",choices,Mock())
            self.assertEqual(grab.call_count,8)
            self.assertEqual(check.answer.call_count,1)
            grab.return_value = Image.new("RGB",(20,20),"red")
            check.verify("a",choices,Mock())
            self.assertEqual(check.answer.call_count,2)
            check.close()
            self.assertFalse(check.cache)

    def test_visual_veto(self):
        from windows_vision import Verifier
        from PIL import Image
        check = Verifier(threading.Event())
        check.job = Mock()
        check.answer = Mock(return_value="4")
        with patch("windows_vision.ImageGrab.grab",return_value=Image.new("RGB",(20,20))),self.assertRaises(RuntimeError):
            check.verify("Pencil",[(n,(1,1,21,21)) for n in ("Pencil","Eraser","Text","Fill")],Mock())
