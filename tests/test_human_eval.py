"""Local voice regression checks with no live microphone or desktop actuators."""
from pathlib import Path
from types import SimpleNamespace
from threading import Event
from app import windows_direct as direct
from unittest import TestCase
from unittest.mock import Mock, patch
import json

import numpy as np

from app.conversation import Session, Speech, Utterances
from tools import human_eval
from tools.human_score import distance, words
from app.local_voice import LocalVoice
from tools.navigation_eval import predict


class HumanReplay(TestCase):
    def test_cases(self):
        for case in json.loads((Path(__file__).resolve().parents[1] / "navigation_cases.json").read_text()):
            with self.subTest(text=case["text"]), patch("app.windows_direct.run_direct") as act:
                self.assertEqual(predict(case["text"],case),case["expected"])
                act.assert_not_called()

    def test_logged_fragment(self):
        d = Session().resolve("to X dot com.",Speech(1,None),2)
        self.assertTrue(d.command)
        self.assertIn("exact website",Session().resolve("Odox.com",Speech(1,None),2).message)

    def test_split_contact(self):
        for delay,window,expected in [(1,7,"start a new chat with Arjun"),(5,7,"Arjun"),(1,8,"Arjun")]:
            u = Utterances()
            self.assertFalse(u.accept("Okay, start a new chat with.",7,Speech(1,None),2))
            self.assertEqual(u.accept("Arjun",window,Speech(2+delay,None),4),expected)

    def test_repetitive_hallucination(self):
        engine = LocalVoice.__new__(LocalVoice)
        engine.hotwords = "scroll down"
        engine.model = Mock()
        part = SimpleNamespace(text="scroll down, "*8,avg_logprob=-.2,no_speech_prob=.01)
        engine.model.transcribe.return_value = ([part],None)
        report = Mock()
        self.assertFalse(engine.decode(np.zeros(512),report=report))
        self.assertIn("Repetitive",report.call_args.args[1])
        part.text = "Scroll down."
        self.assertEqual(engine.decode(np.zeros(512)),part.text)

    def test_focus_error_distinguishes_an_ambiguous_launch(self):
        def timeout(poll, stop, message, seconds):
            self.assertIsNone(poll())
            raise RuntimeError(message)

        goal = direct.Goal("Windows","Open Brave",("open","id","Brave"))
        with patch.object(direct,"app_windows",side_effect=[set(),{2,3}]), \
             patch.object(direct,"foreground",return_value=1), \
             patch.object(direct,"app_binding",return_value=None), \
             patch.object(direct.time,"monotonic",side_effect=[0,1,1]), \
             patch.object(direct,"run_direct"), patch.object(direct,"activate") as activate:
            with self.assertRaisesRegex(RuntimeError,"2 matching windows"):
                direct.launch_verified(goal,"brave.exe",Event(),timeout)
            activate.assert_not_called()

    def test_scores(self):
        self.assertEqual(words("Okay, X.com."),words("OK x dot com"))
        self.assertEqual(distance(words("open Brave browser"),words("Open browser")),1)
        self.assertEqual(distance(words("open chat"),words("open chart now")),2)
        self.assertEqual(distance(words("go to Twitter"),[]),3)

    def test_human_eval_models_and_dynamic_context(self):
        self.assertIn("desktop_cpu", human_eval.MODELS)
        self.assertIn("parakeet", human_eval.MODELS)
        # App-less clip controls do NOT leak into the next clip.
        terms, app = human_eval.context_terms_for_clip(
            {"controls": [["tab", "Explore"], ["link", "Explore"]]},
            [],
            None,
        )
        self.assertEqual((terms, app), (["Explore"], None))
        terms, app = human_eval.context_terms_for_clip({}, terms, app)
        self.assertEqual((terms, app), ([], None))
        # App-scoped context persists across same-app / omitted-app clips and resets on app change.
        terms, app = human_eval.context_terms_for_clip(
            {"app": "WhatsApp", "controls": [["button", "All chats"], ["item", "Ria"]]},
            [],
            None,
        )
        self.assertEqual((terms, app), (["WhatsApp", "All chats", "Ria"], "WhatsApp"))
        terms, app = human_eval.context_terms_for_clip(
            {"app": "WhatsApp", "controls": [["item", "ria"], ["item", "Arjun"]]},
            terms,
            app,
        )
        self.assertEqual((terms, app), (["WhatsApp", "All chats", "Ria", "Arjun"], "WhatsApp"))
        terms, app = human_eval.context_terms_for_clip({}, terms, app)
        self.assertEqual((terms, app), (["WhatsApp", "All chats", "Ria", "Arjun"], "WhatsApp"))
        terms, app = human_eval.context_terms_for_clip(
            {"app": "Notepad", "controls": [["edit", "Editor"]]},
            terms,
            app,
        )
        self.assertEqual((terms, app), (["Notepad", "Editor"], "Notepad"))
