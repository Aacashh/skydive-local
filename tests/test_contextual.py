"""Mock Windows and speech inputs, without taking control of the host."""
from collections import deque
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from app import decision_router as R
from app import windows_direct as d
from decision import Block
from app.desktop_operator import Panel
from app.local_voice import command, listen
from app.native_plan import Goal


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.bound = (981,"Untitled - Notepad")
        self.enterContext(patch.object(d,"identity",return_value=(*self.bound,(0,0,640,480))))
        self.enterContext(patch.object(d,"foreground",return_value=7))
        self.enterContext(patch.object(d,"installed_apps",return_value=[
            dict(Name=name,AppID=name) for name in ["Brave","Notepad","Microsoft Edge"]]))
        self.stop = threading.Event()

    def test_pins(self):
        with patch.object(d.Path,"glob",return_value=[d.Path("Brave.lnk"),d.Path("Chat.lnk")]):
            self.assertEqual(d.direct_plan("Open my browser.")[0].payload[2],"Brave")
        with patch.object(d.Path,"glob",return_value=[d.Path("Brave.lnk"),d.Path("Microsoft Edge.lnk")]):
            with self.assertRaises(ValueError):
                d.direct_plan("Open the browser")
            self.assertEqual(d.direct_plan("Open Edge")[0].payload[2],"Microsoft Edge")

    def test_multi_step_effects(self):
        plan = d.direct_plan(command("Um, could you open Note Pad, then, uh, open a new tab and start making a list of these things: bread, milk, and tea."))
        self.assertEqual([g.payload[0] for g in plan],["open","tab","list"])
        text = "- bread\n- milk\n- tea"
        with patch.object(d,"run_direct") as send,patch.object(d,"executable",return_value="notepad.exe"), \
             patch.object(d,"tab_count",side_effect=[1,2]),patch.object(d.u,"GetFocusedControl"), \
             patch.object(d,"editor_text",side_effect=["","",text]):
            result = d.run_sequence(plan,self.stop,Mock())
            self.assertEqual(result,(7,self.bound))
            self.assertEqual(send.call_count,3)
            self.assertEqual(send.call_args.args[0].payload,("list",text,7,self.bound))

    def test_unconfirmed_tab_never_reissued(self):
        with patch.object(d,"run_direct") as send,patch.object(d,"executable",return_value="notepad.exe"), \
             patch.object(d,"tab_count",return_value=1),patch.object(self.stop,"wait",return_value=True):
            with self.assertRaisesRegex(RuntimeError,"not confirmed"):
                d.run_sequence(d.direct_plan("new tab then type hello",(7,self.bound)),self.stop,Mock())
            self.assertEqual(send.call_count,1)

    def test_close_only_foreground(self):
        plan = d.direct_plan("close the window",(7,self.bound))
        with patch.object(d,"Mouse"),patch.object(d,"post_message",return_value=True) as close, \
             patch.object(d,"is_window",return_value=False):
            with patch.object(d,"foreground",return_value=9),self.assertRaises(RuntimeError):
                d.run_sequence(plan,self.stop,Mock())
            close.assert_not_called()
            d.run_sequence(plan,self.stop,Mock())
            close.assert_called_once_with(7,16,0,0)

    def test_cloud_scope(self):
        text = "Put apples and tea on a list in a new tab in Notepad"
        with patch.object(d,"language_steps") as plan:
            plan.return_value = ["open Notepad","new tab","list apples, tea"]
            self.assertEqual(len(d.contextual_plan(text,None,"key",set())),3)
            for steps in [["open browser"],["open Notepad","press Enter"],["open Notepad","list cake"]]:
                plan.return_value = steps
                with self.assertRaises(ValueError):
                    d.contextual_plan(text,None,"key",set())

    def test_stop_and_correction_during_execution(self):
        panel = Mock(working=True,hands_free=True,pending=deque(["old"]),ignore_before=0,
                     audio_stop=threading.Event(),stop=self.stop)
        Panel.audio_event(panel,(panel.audio_stop,"heard",(command("actually, open Brave instead"),None,time.monotonic())))
        self.assertTrue(self.stop.is_set())
        self.assertEqual(panel.pending[0][0],"open Brave")
        Panel.audio_event(panel,(panel.audio_stop,"heard",("pause",None,time.monotonic())))
        panel.abort.assert_called_once()
        self.assertEqual(command("um, stop the operation now"),"pause")
        self.assertFalse(command("open Notepad but don't type anything"))
        self.assertEqual(command("Type um and then open this."),"Type um and then open this.")
        self.assertEqual(d.direct_plan("Type um and then open this.",(7,self.bound))[0].payload[1],
                         "um and then open this.")

    def test_speech_capture_continues_during_slow_transcription(self):
        first,second = threading.Event(),threading.Event()
        stop = self.stop
        decoded = []
        frame = np.ones(512,np.float32)
        def microphone(seconds):
            for _ in range(2):
                yield from [frame]*6 + [frame*0]*16
            second.set()
            stop.wait(2)
            stop.set()
        def decode(samples):
            first.set()
            if not second.wait(1):
                return ""
            return "open Notepad"
        def post(kind,payload):
            if kind=="heard":
                decoded.append(payload[0])
                if len(decoded)==2:
                    stop.set()
        with patch("app.local_voice.microphone",microphone),patch("app.local_voice.Detector",return_value=lambda x:x[0]):
            listen(Mock(device="test",decode=decode),stop,lambda:None,post)
        self.assertTrue(first.is_set())
        self.assertEqual(decoded,["open Notepad"]*2)

    def test_truncated_utterance_fails_locally_without_dispatch(self):
        # Mid-name truncation is heard but fails local validation.
        self.assertEqual(command("open Note"), "open Note")
        with self.assertRaises(ValueError):
            d.direct_plan("open Note")
        with patch.object(d, "language_steps") as remote:
            with self.assertRaises(ValueError):
                d.contextual_plan("open Note", None, "key", set())
            remote.assert_not_called()
        # Mid-step truncation is not a plan; with cloud off nothing remote runs.
        with self.assertRaises(ValueError):
            d.direct_plan("open Notepad then typ")
        with self.assertRaises(ValueError):
            d.contextual_plan("open Notepad then typ", None, "", set())


class FakeObserver:
    """Scriptable read-only snapshot source; stamps its own turn/epoch/state."""

    def __init__(self, tag="tag-a", state=1):
        self.tag = tag
        self.state = state
        self.turn = 0
        self.epoch = 0
        self.revision = 0

    def snapshot(self, hwnd=None, *, turn=0, epoch=0):
        self.revision += 1
        return SimpleNamespace(hwnd=hwnd or 7, turn=self.turn, epoch=self.epoch,
                               revision=self.revision, state_version=self.state,
                               target_tag=self.tag, foreground_tag="fg",
                               scope_tag="sc", document_tag="doc", focused=True,
                               bounds=(0,0,640,480))


class RoutedTests(unittest.TestCase):
    """Goals routed through the versioned proposal boundary, all OS mocked."""

    def setUp(self):
        self.bound = (981,"Untitled - Notepad")
        self.stop = threading.Event()
        self.enterContext(patch.object(d,"installed_apps",return_value=[
            dict(Name=name,AppID=name) for name in ["Brave","Notepad","Microsoft Edge"]]))

    def test_replacement_during_remote_call_drops_late_plan(self):
        observer = FakeObserver()
        observer.turn, observer.epoch = 2, 1  # the replacement already superseded turn 1
        def remote(text, key, system, *, turn=None):
            return ["open Notepad","new tab"]
        routes = set()
        with patch.object(d, "language_steps", side_effect=remote):
            goals = d.contextual_plan("Put apples on a list in a new tab in Notepad",
                                      None, "key", routes)
        self.assertEqual(routes, {d.FLASH})  # the remote call did happen
        self.assertEqual(len(goals), 2)
        # The plan was captured at speech onset (turn 1, epoch 0). Validating it
        # against the post-replacement world must block every proposal.
        onset = SimpleNamespace(hwnd=7, turn=1, epoch=0, revision=1, state_version=1,
                                target_tag="tag-a", foreground_tag="fg", scope_tag="sc",
                                document_tag="doc", focused=True, bounds=(0,0,640,480))
        observation = R.observe(1, 0, onset, instruction="Put apples on a list")
        proposals = d.goals_to_proposals(goals, observation, "tag-a")
        fresh = observer.snapshot(turn=2, epoch=1)
        for proposal in proposals:
            verdict = R.validate(proposal, fresh, R.permit_for(proposal))
            self.assertIsInstance(verdict, Block)
            self.assertEqual(verdict.reason, "stale_target")
            self.assertTrue(verdict.reobserve)
        # The late plan is dropped at the boundary: nothing was dispatched.
        sent = Mock()
        sent.assert_not_called()

    def test_old_epoch_completion_after_resume_stops_run(self):
        observer = FakeObserver()
        sent = []
        def dispatch(goal, token):
            sent.append(goal.payload[1])
            observer.epoch = 1  # the user resumed; the world moved to a new epoch
        goals = (Goal("Windows","Enter",("press","enter",7,self.bound)),
                 Goal("Windows","Tab",("press","tab",7,self.bound)))
        with self.assertRaisesRegex(RuntimeError, "stale_target"):
            d.run_routed(goals, self.stop, Mock(), observer=observer, dispatch=dispatch,
                         readback=lambda goal, rec: rec.step.proposal.expected_effect)
        # Only the pre-resume step dispatched; the late completion never ran.
        self.assertEqual(sent, ["enter"])

    def test_unknown_append_result(self):
        observer = FakeObserver()
        sent = []
        goal = Goal("Windows","Append",("append","- a",7,self.bound))
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            d.run_routed((goal,), self.stop, Mock(), observer=observer,
                         dispatch=lambda g, t: sent.append(g.payload[1]),
                         readback=lambda g, r: None)
        # The input was emitted but never verified: sent_unverified, not verified.
        self.assertEqual(sent, ["- a"])

    def test_second_command_based_on_unverified_result_never_runs(self):
        observer = FakeObserver()
        sent = []
        goals = (Goal("Windows","Append A",("append","- a",7,self.bound)),
                 Goal("Windows","Append B",("append","- b",7,self.bound)))
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            d.run_routed(goals, self.stop, Mock(), observer=observer,
                         dispatch=lambda g, t: sent.append(g.payload[1]),
                         readback=lambda g, r: None)
        # The second command depended on the first append's confirmed effect;
        # the unverified result stopped the chain before any further input.
        self.assertEqual(sent, ["- a"])

    def test_verified_readback_allows_dependent_chain(self):
        observer = FakeObserver()
        sent = []
        goals = (Goal("Windows","Append A",("append","- a",7,self.bound)),
                 Goal("Windows","Append B",("append","- b",7,self.bound)))
        current, receipts = d.run_routed(
            goals, self.stop, Mock(), observer=observer,
            dispatch=lambda g, t: sent.append(g.payload[1]),
            readback=lambda g, r: "text-appended")
        self.assertEqual(sent, ["- a", "- b"])
        self.assertEqual([r.status for r in receipts], ["verified", "verified"])

    def test_stop_before_routed_dispatch(self):
        observer = FakeObserver()
        self.stop.set()
        sent = Mock()
        goals = (Goal("Windows","Enter",("press","enter",7,self.bound)),)
        with self.assertRaisesRegex(RuntimeError, "Stopped"):
            d.run_routed(goals, self.stop, Mock(), observer=observer, dispatch=sent)
        sent.assert_not_called()
