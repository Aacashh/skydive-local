"""Regression tests on synthetic UIA controls. Never dispatch host input."""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app import creative
from app import interface as ui
from app import live_forms as forms
from app import live_plan
from app import windows_direct as direct
from app.windows_apps import App
from app.conversation import Session, Speech, Utterances
from app.local_suggestions import LocalSuggestions
from tests.test_contextual import FakeObserver


class Field:
    IsPassword = IsOffscreen = False
    IsEnabled = True

    def __init__(self, i, label):
        self.uid = (i,)
        self.Name = label
        self.pattern = SimpleNamespace(IsReadOnly=False, Value="", SetValue=Mock(side_effect=self.write))

    def write(self, value, waitTime):
        self.pattern.Value = value
        return True

    def GetRuntimeId(self):
        return self.uid

    def GetValuePattern(self):
        return self.pattern


class Forms(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.target = (7,(42,"Store"))
        self.scan = {}
        self.add(1,"group","Shipping")
        self.add(2,"group","Billing")
        self.add(3,"group","Profile")
        self.add(4,"text","Email: ada@example.test",3)
        self.add(5,"field","Email address",1)
        self.add(6,"field","Email",2)
        self.add(7,"field","City",1)
        self.add(8,"text","City: Lyon",3)
        self.add(9,"text","City: Decoy",2)
        self.enterContext(patch.object(ui,"inspect",return_value=self.scan))
        for module in (forms,live_plan,direct):
            self.enterContext(patch.object(module,"foreground",return_value=7))
        for module in (live_plan,direct):
            self.enterContext(patch.object(module,"identity",return_value=self.target[1]))
        for module in (forms,direct):
            self.enterContext(patch.object(module,"WindowObserver",FakeObserver))

    def add(self,i,role,name,parent=0):
        n = ui.Control((i,),role,name if role!="field" else "",(0,0,60,30),parent=(parent,))
        self.scan[(i,)] = (n,Field(i,name) if role=="field" else None)

    def plan(self,text="Fill the form in Shipping from Profile"):
        speech = Speech(1,None)
        request = Session().resolve(text,speech,2).command
        return live_plan.route(request,self.target,speech,FakeObserver().snapshot(),self.stop,None)

    def run_plan(self,goals):
        return direct.run_routed(goals,self.stop,Mock(),approved_targets={0:"tag-a",1:"tag-a"})[1]

    def test_whole_form_readback(self):
        goals = self.plan()
        self.assertEqual(len(goals),2)
        self.assertNotIn("ada@",repr(goals))
        self.assertEqual([r.status for r in self.run_plan(goals)],["verified","verified"])
        self.assertEqual([self.scan[(i,)][1].pattern.Value for i in (5,6,7)],
                         ["ada@example.test","","Lyon"])

    def test_source_expires_on_next_turn_window_or_timeout(self):
        turns = Utterances()
        for speech,window,expected in ((Speech(5,None,instance=10),self.target,True),
                (Speech(21,None,instance=10),self.target,False),
                (Speech(5,None,instance=11),self.target,False),
                (Speech(5,None,instance=10),(8,(42,"Other")),False)):
            self.assertFalse(turns.accept("Use Profile for this form", self.target,
                                          Speech(1,None,instance=10),2))
            joined = turns.accept("Fill city in Shipping",window,speech,speech.onset+1)
            self.assertEqual(joined.endswith(" from Profile"),expected)
            self.assertIsNone(turns.form_source)

    def test_missing_or_duplicate_evidence(self):
        for request in ("Fill email from Profile", "Fill city from Other", "Fill password from Profile",
                        "Fill email in Shipping from Profile then submit"):
            with self.assertRaises(ValueError):
                self.plan(request)
        self.add(10,"text","City: Berlin",3)
        with self.assertRaises(ValueError):
            self.plan()
        self.assertEqual(len(self.plan("Fill email in Shipping from Profile")),1)

    def test_changed_source_target_or_stop_blocks_dispatch(self):
        goals = self.plan()
        field = self.scan[(5,)][1]
        self.add(4,"text","Email: new@example.test",3)
        with self.assertRaises(RuntimeError):
            self.run_plan(goals)
        goals = self.plan()
        field.pattern.Value = "existing"
        with self.assertRaises(RuntimeError):
            self.run_plan(goals)
        field.pattern.Value = ""
        field.IsPassword = True
        with self.assertRaises(ValueError):
            self.run_plan(goals)
        self.stop.set()
        with self.assertRaises(RuntimeError):
            self.run_plan(goals)
        field.pattern.SetValue.assert_not_called()

    def test_no_second_field_after_unconfirmed_write(self):
        goals = self.plan()
        self.scan[(5,)][1].pattern.SetValue = Mock(return_value=True)
        def check(fn,stop,msg):
            if not fn():
                raise RuntimeError(msg)
        with patch.object(direct,"observe",check), self.assertRaisesRegex(RuntimeError,"readback"):
            self.run_plan(goals)
        self.scan[(7,)][1].pattern.SetValue.assert_not_called()


class Creative(unittest.TestCase):
    def model(self,content):
        m = LocalSuggestions.__new__(LocalSuggestions)
        m.shutdown,m.ready = Event(),Event()
        m.ready.set()
        m.report = Mock()
        m.call = Mock(return_value={"choices":[{"finish_reason":"stop","message":{"content":content}}]})
        return m

    def test_sunflower_and_script_injection(self):
        speech = Speech(1,None)
        command = Session().resolve("How about you draw me a sunflower?",speech,1).command
        m = self.model('{"chunks":["yellow petals 320 135 45","brown circle 320 135 45",'
                       '"green line 320 225 320 350"]}')
        goal, = live_plan.route(command,None,speech,None,Event(),None,suggestions=m)
        self.assertEqual((goal.app,len(goal.payload)),("Paint",12))
        for content in ('{"chunks":["green line 1 50 90 100","blue circle 30 40 7"]}',
                        '{"chunks":["blue circle 80 80 20","open cmd"]}',
                        '{"chunks":["a","b"],"click":true}'):
            with self.assertRaises(ValueError):
                creative.compile_chunks("drawing",content)

    def test_literal_vs_creative_and_late_completion(self):
        self.assertFalse(creative.intent('Write "a poem"'))
        self.assertEqual(creative.intent("Write a short poem about tea"),"writing")
        m = self.model('{"chunks":["blue hills","still sea"]}')
        g = m.create("writing","Compose a poem about the coast", Event())
        self.assertEqual(g.payload, ("blue hills still sea",("blue hills","still sea")))
        with self.assertRaises(ValueError):
            m.create("writing","Compose a poem then send it",Event())
        stop = Event()
        def delayed(*args,**kwargs):
            stop.set()
            return m.call.return_value
        m.call.side_effect = delayed
        with self.assertRaisesRegex(ValueError,"stopped"):
            m.create("writing","Write a story",stop)

    def test_chunk_boundary(self):
        app = App.__new__(App)
        app.stop = Event()
        editor = Mock(HasKeyboardFocus=True)
        text = ""
        editor.GetTextPattern.return_value.DocumentRange.GetText.side_effect = lambda n:text
        app.find,app.click,app.mouse = Mock(return_value=editor),Mock(),Mock()
        def write(value,focused,read):
            nonlocal text
            self.assertEqual(read(),"")
            text += value
            self.assertEqual(read(),value)
        app.mouse.write.side_effect = write
        self.assertEqual(app.note("blue sky",("blue","sky")),"blue sky")
        self.assertEqual(app.mouse.write.call_count,2)

    def test_log_regressions(self):
        node = ui.Control((1,),"item","Network & Internet",(1,2,3,4))
        self.assertEqual(ui.choose([node],"network and internet",ui.NAV),node)
        with self.assertRaises(ValueError):
            ui.choose([node,replace(node,uid=(2,),name="Network and Internet")],
                      "network and internet",ui.NAV)
        with self.assertRaisesRegex(live_plan.Reply,"Brave"):
            live_plan.route("Open brew browser",None,None,None,Event(),None)
        self.assertFalse(Session().resolve("I'll set the title of the list to groceries.",
                                           Speech(0,None),1).edit)
