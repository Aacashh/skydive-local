"""No host input. Mock only the UIA snapshot and local completion transport."""
from threading import Event
import unittest
from unittest.mock import Mock, patch

from app.conversation import Session, Speech, Utterances
from app.interface import Control
from app import live_plan
from app.local_suggestions import LocalSuggestions
from tests.test_contextual import FakeObserver


class LiveSuggestions(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.target = (7,(42,"Demo"))
        self.model = LocalSuggestions.__new__(LocalSuggestions)
        self.model.shutdown = Event()
        self.model.ready = Event()
        self.model.ready.set()
        self.model.report = Mock()
        self.model.call = Mock(return_value={"choices":[{"message":{"content":"B"}}]})
        self.enterContext(patch.object(live_plan,"foreground",return_value=7))
        self.enterContext(patch.object(live_plan,"identity",return_value=self.target[1]))
        self.scan = self.enterContext(patch.object(live_plan,"inspect"))
        self.nodes = {(i,):(Control((i,),"link",name,(0,24,90,48)),None)
                      for i,name in enumerate(("Inbox","Sent","Delete"))}
        self.scan.return_value = self.nodes

    def route(self, text):
        return live_plan.route(text,self.target,Speech(1,None),FakeObserver().snapshot(),
                               self.stop,None,suggestions=self.model)

    def test_realistic_question_then_exact_command(self):
        d = Session().resolve("Where can I read the messages I sent?",Speech(1,None),2)
        with self.assertRaisesRegex(live_plan.Reply,"Show Sent"):
            self.route(d.command)
        self.assertNotIn("Delete",str(self.model.call.call_args))
        self.assertEqual(self.route("Show Sent")[0].payload[1].node.name,"Sent")
        self.model.call.assert_called_once()

    def test_deterministic_commands_and_questions(self):
        self.assertIsNone(self.route("Open Notepad"))
        self.assertIsNone(self.route("Type something"))
        self.assertIsNone(self.route("Don't show anything"))
        with self.assertRaises(live_plan.Reply):
            self.route("Where can I Inbox?")
        self.model.call.assert_not_called()

    def test_unavailable_timeout_and_abstention(self):
        self.model.ready.clear()
        with self.assertRaises(live_plan.Reply):
            self.route("Show outgoing mail")
        self.model.call.assert_not_called()
        self.model.ready.set()
        for value in ("X","Z","B text",None):
            self.model.call.return_value={"choices":[{"message":{"content":value}}]}
            with self.assertRaisesRegex(live_plan.Reply,"unique"):
                self.route("Show outgoing mail")
        self.model.call.side_effect=TimeoutError
        with self.assertRaisesRegex(live_plan.Reply,"unique"):
            self.route("Show outgoing mail")

    def test_new_snapshot_and_stop(self):
        self.scan.side_effect=[self.nodes,{}]
        with self.assertRaisesRegex(live_plan.Reply,"changed"):
            self.route("Show outgoing mail")
        self.scan.side_effect=None
        def interrupt(*args,**kwargs):
            self.stop.set()
            return {"choices":[{"message":{"content":"B"}}]}
        self.model.call.side_effect=interrupt
        with self.assertRaisesRegex(live_plan.Reply,"unique"):
            self.route("Show outgoing mail")

    def test_no_truncation_or_guessing(self):
        for labels in (["Inbox","Sent","Sent"],["Inbox","Sent"]*5):
            self.assertIsNone(self.model.suggest("outgoing mail",labels,self.stop))
        self.model.call.assert_called_once()
        self.nodes[(3,)]=(Control((3,),"link","Sent",(0,48,90,72)),None)
        with self.assertRaisesRegex(ValueError,"Several matches"):
            self.route("Show Sent")
        self.model.call.assert_called_once()

    def test_split_and_cancel(self):
        joins=Utterances()
        self.assertFalse(joins.accept("Show",self.target,Speech(1,None),2))
        self.assertEqual(joins.accept("my upcoming meetings",self.target,Speech(3,None),4),
                         "Show my upcoming meetings")
        self.assertFalse(joins.accept("Find",self.target,Speech(5,None),6))
        self.assertEqual(joins.accept("Never mind",self.target,Speech(7,None),8),"Never mind")
