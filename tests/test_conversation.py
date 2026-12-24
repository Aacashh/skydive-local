"""Replay final speech and simulated native edits. No live input or ASR service."""
from collections import deque
import queue
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from app.conversation import Edit, Session, Speech
from app.desktop_operator import Panel
from app import local_voice
from app import windows_collection as adapter


EDITOR = (7, 42, 100, 8)
OTHER = (7, 42, 100, 9)
START = "Start making a list of ingredients for me, starting with wheat, flour."


class Turns(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.t = 0

    def say(self, text, editor=EDITOR, result=True):
        self.t += 2
        d = self.s.resolve(text, Speech(self.t-1, editor), self.t)
        if d.edit:
            self.s.dispatched()
            d.edit.attempted.set()
            self.s.settle(result)
        return d

    def test_trace_and_correction(self):
        self.assertFalse(self.say("Sugar.").edit)
        self.assertEqual(self.say(START).edit.after, "- wheat\n- flour")
        self.assertEqual(self.s.active.label, "ingredients")
        added = self.say("Sugar.").edit
        self.assertEqual(added.after, "- wheat\n- flour\n- Sugar")
        self.assertFalse(self.say("Sugar.").edit)
        self.assertIn("Add again", self.s.status())
        fixed = self.say("Actually, brown sugar.").edit
        self.assertEqual(fixed.before, added.after)
        self.assertEqual(fixed.replace_last, "Sugar")
        self.assertEqual(fixed.after, "- wheat\n- flour\n- brown sugar")
        self.say("Done.")
        self.assertFalse(self.say("Sugar.").edit)
        self.assertFalse(self.say("Resume list").edit)

    def test_delivery_vs_repeat(self):
        self.assertTrue(self.s.received(1, Speech(0, EDITOR), 5, "a"))
        self.assertFalse(self.s.received(1.1, Speech(0, EDITOR), 5, "a"))
        self.assertFalse(self.s.received(1, Speech(0, EDITOR), 6))
        self.assertTrue(self.s.received(2, Speech(1, EDITOR), 7))
        self.say("Create a grocery list with sugar")
        self.assertFalse(self.say("sugar").edit)
        self.assertFalse(self.say("no").edit)
        self.assertFalse(self.say("sugar").edit)
        self.assertEqual(self.say("yes").edit.after, "- sugar\n- sugar")
        self.assertEqual(self.say("add another sugar").edit.after.count("sugar"), 3)

    def test_format_survives_suspension(self):
        self.say("Start a numbered shopping list for me, starting with apples")
        self.say("Open Instagram")
        self.assertFalse(self.say("add milk").command)
        self.say("Resume list")
        self.assertEqual(self.say("pears").edit.after, "1. apples\n2. pears")
        self.assertEqual(self.say("actually, bananas").edit.after, "1. apples\n2. bananas")

    def test_suspension_resume_and_stale(self):
        self.say(START)
        self.assertEqual(self.say("Open Instagram").command, "Open Instagram")
        self.assertFalse(self.say("Sugar", OTHER).edit)
        self.assertFalse(self.say("Resume list", OTHER).edit)
        self.assertFalse(self.say("Sugar", OTHER).edit)
        self.assertEqual(self.say("Resume list").edit.after, "- wheat\n- flour")
        self.t += 46
        self.assertFalse(self.say("Sugar").edit)
        self.say("Resume list")
        self.assertFalse(self.say("Sugar", OTHER).edit)
        self.assertFalse(self.say("Sugar").edit)

    def test_no_editor_requires_explicit_resume(self):
        self.assertFalse(self.say(START, None).edit)
        self.assertFalse(self.say("Sugar").edit)
        self.assertEqual(self.say("Resume list").edit.after, "- wheat\n- flour\n- Sugar")

    def test_ambiguous_dispatch_keeps_draft(self):
        first = self.say(START, result=False).edit
        self.assertFalse(self.say("Sugar").edit)
        self.assertFalse(self.say("Sugar").edit)
        reconcile = self.say("Resume list").edit
        self.assertTrue(reconcile.reconcile)
        self.assertEqual(first.operation, reconcile.operation)
        self.assertEqual(reconcile.after, first.after)
        self.assertTrue(self.s.active.blocked)
        self.assertEqual(self.say("Resume list").edit.after.count("Sugar"), 1)

    def test_preflight_failure_does_not_claim_user_text(self):
        self.s.resolve(START, Speech(0, EDITOR), 1)
        self.s.dispatched()
        self.s.settle(False)
        self.assertIsNone(self.s.active.pending)
        self.assertFalse(self.say("Resume list").edit.reconcile)

    def test_withdrawal_does_not_repeat_pending(self):
        self.say(START)
        self.say("Sugar", result=False)
        self.say("Never mind.")
        self.assertFalse(self.say("Salt").edit)
        resume = self.say("Resume list").edit
        self.assertEqual(resume.before, resume.after)
        self.assertNotIn("Sugar", resume.after)

    def test_no_action(self):
        self.say("Start a list of ingredients")
        for text in ("thank you", "don't open that", "are you there?", "I might go",
                     "Open this chat, nevermind", "stop", "do not add milk"):
            self.assertFalse(self.say(text).edit)
        self.assertFalse(self.say("In another tab, can you open Instagram for me?").edit)
        self.assertIsNone(self.s.active)

    def test_collection_stack(self):
        self.say("Start a list of ingredients")
        self.say("Sugar")
        self.say("pause list")
        self.say("Create a list of books", OTHER)
        self.say("Dune", OTHER)
        self.say("Done")
        self.assertEqual(self.say("Resume list").edit.after, "- Sugar")


class Live(unittest.TestCase):
    def test_stream_starts_before_endpoint_and_only_returns_final(self):
        import json
        engine = object.__new__(local_voice.VoxtralVoice)
        engine.stop, engine.key = threading.Event(), "fixture"
        sent = threading.Event()
        def observe(payload):
            if json.loads(payload)["type"] == "input_audio.append":
                sent.set()
        with patch("websockets.sync.client.connect") as connect:
            socket = connect.return_value.__enter__.return_value
            socket.send.side_effect = observe
            socket.recv.side_effect = ['{"type":"session.created"}','{"type":"session.updated"}',
                '{"type":"transcription.text.delta","text":"Open"}',TimeoutError(),
                '{"type":"transcription.done","text":"Sugar."}']
            stream = local_voice.StreamingTurn(engine)
            stream.push(np.ones(2048, np.float32))
            self.assertTrue(sent.wait(2))
            self.assertFalse(stream.result.done())
            stream.frames.put(None)
            heard = []
            engine.decode(stream, report=lambda raw, why: heard.append(raw))
            self.assertEqual(heard, ["Sugar."])

    def test_raw_asr_fragment_reaches_queue(self):
        stop = threading.Event()
        frame = np.ones(512, np.float32)
        speech = Speech(1, EDITOR)
        def blocks(seconds):
            yield from [frame]*6 + [frame*0]*16
            stop.wait(2)
            stop.set()
        def decode(samples, report):
            return local_voice.transcript("Sugar.", report)
        heard = []
        def post(kind, data):
            if kind == "heard":
                heard.append(data)
                stop.set()
        with patch.object(local_voice, "microphone", blocks), \
             patch.object(local_voice, "Detector", return_value=lambda x:x[0]):
            local_voice.listen(Mock(device="test", decode=decode), stop,
                               lambda: (7, speech), post, conversational=True)
        self.assertEqual(heard[0][0], "Sugar.")
        self.assertEqual(heard[0][-1], speech)

    def test_overlapping_panel_turns(self):
        app = Panel.__new__(Panel)
        app.__dict__.update(session=Session(), pending=deque(), ignore_before=0,
            working=False, hands_free=True, closing=False, killed=threading.Event(),
            audio_stop=threading.Event(), stop=threading.Event(), events=queue.Queue(),
            last=Mock(), request=Mock(), status=Mock(), controls=Mock(), root=Mock(),
            voice=Mock(), pointer=Mock(), clear=Mock(), preview=None, busy=True, turn=None)
        edits = []
        def prepare(turn, edit):
            app.working = True
            app.session.dispatched()
            edits.append(edit)
        app.prepare = prepare
        now = time.monotonic()
        for text, end in [(START, now-5), ("Sugar.", now-3), ("Sugar.", now-3)]:
            app.audio_event((app.audio_stop, "heard", (text, None, end, None, Speech(end-1, EDITOR))))
        self.assertEqual(len(edits), 1)
        self.assertEqual(len(app.pending), 1)
        app.events.put(("direct_done", (None, "verified")))
        app.poll()
        self.assertEqual(len(edits), 2)
        self.assertEqual(edits[1].before, edits[0].after)
        self.assertEqual(edits[1].after, "- wheat\n- flour\n- Sugar")


class Adapter(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(adapter,"current_target",return_value=(7,(42,"Editor"))))
        self.mouse = self.enterContext(patch.object(adapter,"Mouse")).return_value
        self.field = self.enterContext(patch.object(adapter.u,"GetFocusedControl")).return_value
        self.field.NativeWindowHandle = 8
        self.pattern = self.field.GetTextPattern.return_value
        self.span = self.pattern.DocumentRange
        self.read = self.enterContext(patch.object(adapter,"read"))
        self.emit = self.enterContext(patch.object(adapter,"emit"))
        self.stop = threading.Event()

    def test_guarded_correction(self):
        self.read.side_effect = ["- Sugar", "- Sugar", "- brown sugar"]
        selected = self.span.FindText.return_value
        selected.GetText.return_value = "Sugar"
        self.pattern.GetSelection.return_value = [selected]
        adapter.apply_edit(Edit(1,EDITOR,"- Sugar","- brown sugar","Sugar"),self.stop)
        self.span.FindText.assert_called_once_with("Sugar", True, False)
        self.emit.assert_called_once()
        self.assertEqual(len(self.emit.call_args.args), 2*len("brown sugar"))

    def test_manual_edit_or_partial_write(self):
        self.read.return_value = "- Sug"
        with self.assertRaisesRegex(RuntimeError, "changed"):
            adapter.apply_edit(Edit(1,EDITOR,"","- Sugar",reconcile=True),self.stop)
        self.emit.assert_not_called()

    def test_late_commit_is_read_only(self):
        self.read.return_value = "- Sugar"
        adapter.apply_edit(Edit(1,EDITOR,"","- Sugar",reconcile=True),self.stop)
        self.emit.assert_not_called()
        with self.assertRaises(RuntimeError):
            adapter.apply_edit(Edit(2,EDITOR,"","- Sugar"),self.stop)

    def test_selection_change(self):
        self.read.return_value = "- Sugar"
        self.pattern.GetSelection.return_value = []
        with self.assertRaisesRegex(RuntimeError,"selection changed"):
            adapter.apply_edit(Edit(1,EDITOR,"- Sugar","- Sugar\n- salt"),self.stop)
        self.emit.assert_not_called()
