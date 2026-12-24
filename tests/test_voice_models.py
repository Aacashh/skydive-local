"""No live microphone, provider calls, global hotkeys or host actions."""
from pathlib import Path
from threading import Event
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, MagicMock, patch

import numpy as np
from app.desktop_operator import Panel
from app.live_history import SessionLog
from app.local_voice import StreamingTurn
from app.voice_models import CHOICES, MOON, BATCH, COHERE, QWEN, TransformersVoice, load_voice


class VoiceTests(unittest.TestCase):
    def test_cohere(self):
        self.assertIn(COHERE, CHOICES)
        voice = TransformersVoice.__new__(TransformersVoice)
        voice.name = COHERE
        voice.processor = MagicMock()
        voice.model = MagicMock()
        audio = np.zeros(16000, dtype=np.float32)
        request = voice.processor.apply_transcription_request
        request.return_value.to.return_value = {"audio_chunk_index": [0]}
        voice.processor.decode.return_value = ["Open Notepad"]
        report = Mock()
        self.assertEqual(voice.decode(audio, report=report), "Open Notepad")
        request.assert_called_once_with(audio, language="en")
        voice.processor.decode.assert_called_once_with(
            voice.model.generate.return_value, skip_special_tokens=True, audio_chunk_index=[0])
        report.assert_called_once_with("Open Notepad", "")

    def test_qwen_strips_prompt(self):
        for name in QWEN:
            with self.subTest(name=name):
                self.assertIn(name, CHOICES)
                voice = TransformersVoice.__new__(TransformersVoice)
                voice.name = name
                voice.processor = MagicMock()
                voice.model = MagicMock()
                request = voice.processor.apply_transcription_request
                request.return_value.to.return_value = {"input_ids": np.array([[1, 2]])}
                voice.model.generate.return_value = np.array([[1, 2, 3, 4]])
                voice.processor.decode.return_value = ["Open Notepad"]
                self.assertEqual(voice.decode(np.zeros(16000)), "Open Notepad")
                np.testing.assert_array_equal(voice.processor.decode.call_args.args[0], [[3, 4]])

    def test_batch(self):
        stop = Event()
        with patch("app.voice_models.vad"), patch("app.mistral_voice.configured_key",return_value="fixture"), \
             patch("app.mistral_voice.transcribe", return_value="Open Notepad") as api:
            audio = np.ones(512)
            self.assertEqual(load_voice(BATCH,stop).decode(audio),"Open Notepad")
            api.assert_called_once_with(audio,"fixture",stop)

    def test_revised_partial_never_committed(self):
        class Voice:
            streaming = True
            stop = Event()
            def stream(self,blocks,preview):
                preview("Open")
                preview("Open calendar")
                list(blocks)
                return "Open mail"
        events=[]
        stream=StreamingTurn(Voice(),lambda k,v:events.append(v))
        stream.push(np.zeros(512))
        stream.frames.put(None)
        self.assertEqual(stream.result.result(2),"Open mail")
        self.assertEqual(events,["Open","Open calendar"])

    def test_live_switch(self):
        self.check_live_switch(False)

    def test_trained_live_switch(self):
        self.check_live_switch(True)

    def check_live_switch(self, use_trained):
        # Start hidden with a synthetic capture worker, then change models across F8.
        root = tk.Tk()
        root.withdraw()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(root.destroy)
        self.enterContext(patch("app.activity_window.SessionLog",lambda:SessionLog(Path(tmp))))
        for name in ("app.desktop_operator.EmergencyKey","app.desktop_operator.AgentCursor",
                     "app.windows_direct.installed_apps","app.desktop_operator.configured_key"):
            self.enterContext(patch(name,return_value=MagicMock() if "key" not in name else ""))
        started=Event()
        order=[]
        def load(name,stop):
            order.append(("load",name))
            return Mock(device=name,close=lambda:order.append(("close",name)))
        def listen(engine,stop,*args,**kwargs):
            started.set()
            stop.wait(4)
        self.enterContext(patch("app.desktop_operator.load_voice",load))
        self.enterContext(patch("app.desktop_operator.listen",listen))
        base = self.enterContext(patch("app.local_suggestions.LocalSuggestions"))
        trained = self.enterContext(patch("app.wayfind_advisor.Advisor"))
        panel=Panel(root,debug=True,trained=use_trained)
        panel.activity.win.withdraw()
        self.assertTrue(started.wait(2))
        (trained if use_trained else base).assert_called_once()
        (base if use_trained else trained).assert_not_called()
        self.assertEqual(panel.voice_name.get(),CHOICES[0])
        panel.speak()
        started.clear()
        panel.policy_name.set("Rules only")
        panel.voice_name.set(CHOICES[1])
        panel.speak()
        self.assertTrue(started.wait(2))
        panel.speak()
        panel.audio_thread.join(3)
        self.assertEqual(order,[(op,name) for name in CHOICES[:2] for op in ("load","close")])
        self.assertEqual(str(panel.selectors[0]["state"]),"readonly")
        panel.activity.win.destroy()
        data=panel.activity.history.path.read_text(encoding="utf8")
        self.assertIn("Session peak RAM",data)
        self.assertIn("released",data)
