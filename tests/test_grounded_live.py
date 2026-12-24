"""Replay speech through Live with synthetic accessibility trees and no host input."""
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.conversation import Session, Speech
from app import interface as ui
from app import live_plan
from tests.test_contextual import FakeObserver


def control(i, role, name="", children=(), scroll=None):
    box = SimpleNamespace(left=0, top=i, right=400, bottom=500)
    return SimpleNamespace(ControlTypeName=role+"Control", Name=name, IsOffscreen=False,
        IsPassword=False, IsEnabled=True, HasKeyboardFocus=False, GetRuntimeId=lambda:[i],
        BoundingRectangle=box, GetChildren=lambda:children, GetPattern=lambda _:scroll)


class LiveCases(TestCase):
    def setUp(self):
        self.stop = Event()
        self.target = (7,(42,"Demo"))
        self.speech = Speech(1,None,(20,20))
        self.root = self.enterContext(patch.object(ui.u,"ControlFromHandle"))
        self.hit = self.enterContext(patch.object(ui.u,"ControlFromPoint",return_value=None))
        for module in (ui, live_plan):
            self.enterContext(patch.object(module,"foreground",return_value=7))
        self.enterContext(patch.object(live_plan,"identity",side_effect=lambda _:self.target[1]))
        self.enterContext(patch.object(ui,"WindowObserver",return_value=FakeObserver()))

    def plan(self, text, *children):
        self.root.return_value = control(0,"Window",children=children)
        decision = Session().resolve(text,self.speech,2)
        self.assertTrue(decision.command,decision.message)
        goals = live_plan.route(decision.command,self.target,self.speech,
                                FakeObserver().snapshot(),self.stop,None)
        self.assertTrue(goals)
        return goals[0].payload[1]

    def test_deep_feed_scroll(self):
        pattern = Mock(VerticallyScrollable=True,VerticalScrollPercent=12)
        feed = control(1,"Document","Feed",scroll=pattern)
        for i in range(30):
            feed = control(i+2,"Custom",children=[feed])
        ref = self.plan("Scroll down a little bit.",feed)
        self.assertTrue(ref.small)
        pattern.Scroll.side_effect = lambda *a,**k: setattr(pattern,"VerticalScrollPercent",13)
        with patch.object(ui,"Mouse"):
            ui.apply(ref,7,self.stop)
        pattern.Scroll.assert_called_once_with(ui.u.ScrollAmount.NoAmount,
                                                ui.u.ScrollAmount.SmallIncrement,waitTime=0)

    def test_duplicate_ids(self):
        dup = control(2,"Text","Timestamp")
        item = control(1,"ListItem","Ria, yesterday")
        self.target = (7,(42,"Messages"))
        self.assertEqual(self.plan("Go to the chat, Ria.",dup,dup,item).node.uid,(1,))
        with self.assertRaises((ValueError,RuntimeError)):
            self.plan("Go to the chat, Ria.",item,control(1,"Text","Timestamp"))
        with self.assertRaises(RuntimeError):
            ui.inspect(7,self.stop)  # Form reads remain strict.

    def test_tab_and_repetition(self):
        tab = control(1,"TabItem","Mentions")
        self.assertEqual(self.plan("Switch to the mentions tab.",tab).node.uid,(1,))
        self.assertEqual(self.plan("Go to, go to Mentions.",tab).node.uid,(1,))

    def test_stories(self):
        own = control(1,"Button","Your story")
        a = control(2,"Button","View Ria's story")
        b = control(3,"Hyperlink","Sam’s story, unseen")
        self.assertEqual(self.plan("Open someone's story.",own,b,a).node.uid,(2,))
        self.assertEqual(self.plan("Open Sam's story.",own,a,b).node.uid,(3,))
        with self.assertRaises((ValueError,live_plan.Reply)):
            self.plan("Open someone's story.",own,control(4,"Button","Create story"))
        with self.assertRaises((ValueError,live_plan.Reply)):
            self.plan("Open Ria's story.",a,control(5,"Button","Ria's story"))

    def test_device_scope_and_stale_parent(self):
        self.target = (7,(42,"Bluetooth & devices"))
        def card(i, name):
            return control(i,"Group",name,[control(i+1,"Button","Connect")])
        text = "Try connecting with the JBL speaker you can see."
        ref = self.plan(text,card(1,"Demo's JBL"),card(3,"Buds"))
        self.assertEqual(ref.node.uid,(2,))
        self.root.return_value = control(0,"Window",children=[card(1,"Other")])
        with patch.object(ui,"Mouse") as mouse, self.assertRaises(RuntimeError):
            ui.apply(ref,7,self.stop)
        mouse.assert_not_called()
        with self.assertRaises((ValueError,live_plan.Reply)):
            self.plan(text,card(1,"JBL A"),card(3,"JBL B"))
        with self.assertRaises((ValueError,live_plan.Reply)):
            self.plan("Try connecting with Akashi VL.",card(1,"Demo's JBL"))

    def test_pointed_scroll_skips_unrelated_tree_and_rechecks(self):
        pattern = Mock(VerticallyScrollable=True,VerticalScrollPercent=35)
        node = control(1,"Document","Long page",scroll=pattern)
        node.NativeWindowHandle = 7
        self.hit.return_value = node
        ref = self.plan("Scroll up slightly.")
        self.root.assert_not_called()
        self.assertEqual((ref.pointer,ref.small,ref.direction),((20,20),True,"up"))
        self.hit.return_value = None
        with self.assertRaises(RuntimeError):
            ui.apply(ref,7,self.stop)
        pattern.Scroll.assert_not_called()

    def test_advisor_only_proposes_after_recheck(self):
        from app.wayfind_advisor import shortlist
        model = Mock(size="Trained")
        self.root.return_value = control(0,"Window",children=[
            control(1,"Button","Library"),control(2,"Button","Delete")])
        model.rank.side_effect = lambda q,title,nodes,stop: shortlist(q,title,nodes)[1][0]
        with self.assertRaisesRegex(live_plan.Reply,"Click the button called Library"):
            live_plan.route("Find my saved books",self.target,self.speech,
                            FakeObserver().snapshot(),self.stop,None,suggestions=model)
        self.assertEqual(self.root.call_count,2)
        self.hit.assert_not_called()

    def test_crowded_view_keeps_relevant_speakable_choices(self):
        from app.wayfind_advisor import shortlist
        labels = ["Music library","Music preferences","Delete music","Long"*30,
                  *["Article "+str(i) for i in range(18)]]
        nodes = [ui.Control((i,),"link",name,(0,i*24,100,i*24+24))
                 for i,name in enumerate(labels)]
        prompt, allowed = shortlist("Find the music section","Demo",nodes)
        self.assertEqual([n.name for n in allowed],labels[:2])
        self.assertNotIn("Delete music",prompt)
        self.assertIsNone(shortlist("Find an article","Demo",nodes))
        self.assertIsNone(shortlist("Go to library","Demo",nodes + [
            ui.Control((33,),"link","Music library",(0,0,100,20))]))
