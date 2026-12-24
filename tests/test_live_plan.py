"""Replay live transcripts with synthetic UIA nodes. Never send host input."""
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
from threading import Event
from concurrent.futures import Future
from dataclasses import replace
from app.conversation import Session,Speech,Utterances
from app import interface as ui
from app import live_plan as plan
from app import windows_direct as direct
from tests.test_contextual import FakeObserver

WINDOW = (7,(42,"Untitled - Notepad"))
CLIP = Speech(1,(7,42,100,8),(20,20))
ROW = ui.Control((1,),"item","Ria",(0,0,50,50))


class Replay(unittest.TestCase):
    def test_partial_and_repair(self):
        for name in ("Notepad","Files","Calculator"):
            u = Utterances()
            self.assertFalse(u.accept("Open.",WINDOW,CLIP,1))
            self.assertEqual(u.accept(name+".",WINDOW,Speech(2,None),3),"Open "+name)
            self.assertEqual(u.sources,(1,3))
            self.assertEqual(u.accept(f"{name}, open {name}.",WINDOW,CLIP,4),"open "+name)

    def test_no_stale_join(self):
        for target,onset,word in [(None,2,"Notepad"),(WINDOW,8,"Notepad"),
                                  (WINDOW,2,"never mind"),(WINDOW,2,"open Word")]:
            u = Utterances()
            u.accept("Open",WINDOW,CLIP,1)
            self.assertEqual(u.accept(word,target,Speech(onset,None),9),word)
            self.assertIsNone(u.pending)

    def test_list_replay(self):
        s = Session()
        s.window_title = WINDOW[1][1]
        def say(text):
            d = s.resolve(text,CLIP,2)
            if d.edit:
                s.dispatched()
                s.settle(True)
            return d
        self.assertIn("Suggestions",say("All right, let's start a list now. Can you suggest a PC?").message)
        self.assertIsNone(s.active)
        self.assertEqual(say("Let's start a list of all of the ingredients which I want.").edit.after,"")
        self.assertEqual(s.active.label,"ingredients")
        self.assertFalse(say("Starting with weed flow. Starting noting it down in the Notepad, please.").edit)
        self.assertEqual(say("Start a new list in the open Notepad.").edit.after,"")
        d = say("Make the title of the list, ingredients and then start a bullet points.")
        self.assertEqual(d.edit.after,"ingredients")
        self.assertFalse(say("Below.").edit)
        self.assertEqual(say("Sugar").edit.after,"ingredients\n- Sugar")
        self.assertEqual(say("Actually, honey").edit.after,"ingredients\n- honey")
        self.assertFalse(say("Start typing a new message. Hello, everyone.").command)
        self.assertEqual(say("Show draft").message,"Hello, everyone.")
        say("Never mind.")
        self.assertEqual(s.message_draft,"")

    def test_blocked_formatting(self):
        s = Session()
        s.resolve("Create a list",CLIP,1)
        s.settle(False)
        d = s.resolve("Make the title of the list, ingredients and then start a bullet points.",CLIP,2)
        self.assertFalse(d.edit or d.command)
        self.assertTrue(s.active.blocked)


class Grounding(unittest.TestCase):
    def setUp(self):
        self.target = (7,(42,"WhatsApp"))
        self.enterContext(patch.object(plan,"foreground",return_value=7))
        self.enterContext(patch.object(plan,"identity",return_value=self.target[1]))
        self.enterContext(patch.object(plan,"pointed_scroll",return_value=None))
        self.scan = self.enterContext(patch.object(plan,"inspect",return_value={ROW.uid:(ROW,None)}))

    def route(self,text,speech=CLIP):
        return plan.route(text,self.target,speech,FakeObserver().snapshot(),Event(),None)[0]

    def test_chat_and_ambiguity(self):
        self.assertEqual(self.route("WhatsApp, start a new chat with Ria.").payload[1].node,ROW)
        with self.assertRaises(ValueError):
            self.route("Open chat with Rio")
        self.scan.return_value[(2,)] = (replace(ROW,uid=(2,)),None)
        with self.assertRaisesRegex(ValueError,"Several"):
            self.route("open chat with Ria")

    def test_browser(self):
        with patch.object(plan,"executable",return_value="brave.exe"):
            self.assertEqual(self.route("In another tab, can you open Instagram for me?").payload[:2],
                             ("browser_visit","https://instagram.com"))
        self.assertEqual(self.route("Go to Twitter").payload[:2],("visit","https://x.com"))
        self.assertEqual(self.route("Open x.com").payload[:2],("visit","https://x.com"))

    def test_pointer_identity(self):
        future = Future()
        future.set_result(((ROW.uid,"old"),))
        with self.assertRaises(plan.Reply):
            self.route("Open this item",replace(CLIP,pointed=future))
        self.assertEqual(self.route("Open this item").payload[1].node,ROW)

    def test_refuse_embedded_or_risky_actions(self):
        with self.assertRaises(ValueError):
            ui.choose([replace(ROW,name="Delete account")],"",ui.NAV,(20,20))
        with self.assertRaises(ValueError):
            ui.choose([replace(ROW,role="button")],"",ui.NAV,(20,20))

    def test_reacquire_rejects_replaced_row(self):
        ref = self.route("Open this item").payload[1]
        with patch.object(ui,"WindowObserver",return_value=FakeObserver()), \
             patch.object(ui,"foreground",return_value=7), \
             patch.object(ui,"inspect",return_value={ROW.uid:(replace(ROW,name="Other"),None)}), \
             patch.object(ui,"Mouse") as mouse:
            with self.assertRaisesRegex(RuntimeError,"changed"):
                ui.apply(ref,7,Event())
            mouse.assert_not_called()

    def test_scroll_with_context(self):
        listbox = replace(ROW,role="list",scroll=5,name="Chats")
        self.scan.return_value = {ROW.uid:(listbox,None)}
        self.assertEqual(self.route("Slow down on charts.").payload[1].direction,"down")
        self.assertTrue(self.route("Scroll down a little bit").payload[1].small)
        self.scan.return_value = {ROW.uid:(replace(listbox,name="Charts"),None)}
        with self.assertRaises(plan.Reply):
            self.route("Slow down on charts.")

    def test_scroll_verification(self):
        control = Mock()
        view = replace(ROW,role="list",scroll=5)
        control.GetPattern.return_value.VerticalScrollPercent = 10
        with patch.object(ui,"WindowObserver",return_value=FakeObserver()), \
             patch.object(ui,"foreground",return_value=7),patch.object(ui,"Mouse"), \
             patch.object(ui,"inspect",return_value={ROW.uid:(view,control)}):
            ui.apply(ui.Reference("tag-a",view,"down",True),7,Event())
            control.GetPattern.return_value.Scroll.assert_called_once()

    def test_no_partial_target_match(self):
        for utterance in ("Show Rio","Show Ria and send it","Show Ri"):
            with self.assertRaises(ValueError):
                self.route(utterance)

    def test_label_to_routed_boundary(self):
        self.assertEqual(self.route("Show Ria").payload[1].node,ROW)
        goal = self.route("Show the row called Ria")
        self.assertEqual(goal.payload[1].node,ROW)
        _,receipts = direct.run_routed([goal],Event(),Mock(),observer=FakeObserver(),dispatch=Mock())
        self.assertEqual(receipts[0].status,"unknown")
