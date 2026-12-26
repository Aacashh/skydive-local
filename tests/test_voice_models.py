"""No live microphone, provider calls, global hotkeys or host actions."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, MagicMock, patch

import numpy as np
from app.desktop_operator import Panel
from app.live_history import SessionLog
from app.local_voice import StreamingTurn
from app.voice_models import (
    BATCH,
    CHOICES,
    COHERE,
    DESKTOP,
    DESKTOP_CPU,
    MOON,
    PARAKEET,
    QWEN,
    LocalWorker,
    ParakeetVoice,
    TransformersVoice,
    _local_worker,
    load_voice,
)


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

    def test_new_cpu_choices_and_parakeet_hint(self):
        self.assertIn(DESKTOP_CPU, CHOICES)
        self.assertIn(PARAKEET, CHOICES)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "assets/parakeet-tdt-0.6b-v2-int8"):
                ParakeetVoice(Path(tmp))

    def test_parakeet_loads_with_sherpa_onnx(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fname in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (root / fname).write_bytes(b"ok")
            stream = MagicMock()
            stream.result = SimpleNamespace(text="open Notepad")
            rec = MagicMock()
            rec.create_stream.return_value = stream
            from_transducer = Mock(return_value=rec)
            fake_sherpa = SimpleNamespace(OfflineRecognizer=SimpleNamespace(from_transducer=from_transducer))
            with patch.dict("sys.modules", {"sherpa_onnx": fake_sherpa}), patch("app.voice_models.vad"):
                voice = ParakeetVoice(root)
            self.assertEqual(voice.device, PARAKEET)
            kwargs = from_transducer.call_args.kwargs
            self.assertEqual(kwargs["model_type"], "nemo_transducer")
            self.assertEqual(kwargs["provider"], "cpu")
            self.assertEqual(voice.decode(np.zeros(512, np.float32)), "open Notepad")

    def test_transformers_voice_uses_fp16_on_cuda_and_guards_vram(self):
        fake_torch = SimpleNamespace(
            float16="fp16",
            cuda=SimpleNamespace(is_available=lambda: True),
        )
        fake_model = MagicMock()
        fake_model.to.return_value.eval.return_value = fake_model
        from_pretrained_model = Mock(return_value=fake_model)
        fake_tf = SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=MagicMock())),
            AutoModelForSpeechSeq2Seq=SimpleNamespace(from_pretrained=from_pretrained_model),
        )
        with patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_tf}), \
             patch("app.voice_models.query_vram_mib", return_value=(6144, 1000, 5144)):
            v = TransformersVoice(COHERE, device="auto")
            self.assertTrue(v.device.endswith("CUDA"))
            self.assertEqual(from_pretrained_model.call_args.kwargs.get("dtype"), "fp16")

        from_pretrained_model.reset_mock()
        with patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_tf}), \
             patch("app.voice_models.query_vram_mib", return_value=(6144, 5000, 1144)):
            v_low = TransformersVoice(COHERE, device="auto")
            self.assertTrue(v_low.device.endswith("CPU"))
            self.assertNotIn("dtype", from_pretrained_model.call_args.kwargs)

    def test_local_worker_protocol_context_and_cpu_timeout(self):
        from multiprocessing import Pipe
        parent, child = Pipe()
        fake_voice = Mock(device="CPU")
        fake_voice.decode.side_effect = lambda data, report=None: report("Arjun", "")
        with patch("app.voice_models.LocalVoice", return_value=fake_voice) as lv:
            import threading
            t = threading.Thread(target=_local_worker, args=(child, DESKTOP_CPU, "auto"))
            t.start()
            self.assertEqual(parent.recv(), "Whisper Small desktop · CPU")
            lv.assert_called_once_with(desktop=True, device="cpu")
            parent.send(("context", ("WhatsApp", "Ria")))
            parent.send(("decode", np.zeros(160, np.float32)))
            self.assertEqual(parent.recv(), ("Arjun", ""))
            fake_voice.update_context.assert_called_once_with(("WhatsApp", "Ria"))
            parent.send(None)
            t.join(2)
            parent.close()

        worker = LocalWorker.__new__(LocalWorker)
        worker.name = DESKTOP_CPU
        worker.is_cpu = True
        worker.process = Mock()
        worker.process.is_alive.return_value = True
        worker.pipe = Mock()
        worker.pipe.closed = False
        worker.pipe.poll.return_value = True
        worker.pipe.recv.return_value = ("Open Notepad", "")
        worker.update_context(["All chats", "Ria", "ria"])
        worker.pipe.send.assert_called_with(("context", ("All chats", "Ria")))
        # Duplicate context is skipped (no IPC flood)
        worker.pipe.send.reset_mock()
        worker.update_context(["All chats", "Ria"])
        worker.pipe.send.assert_not_called()
        # Concurrent context + decode calls are serialized by _send_lock
        import threading
        lock = worker._pipe_lock()
        acquired = threading.Event()
        sent_after_release = threading.Event()
        worker.pipe.send.side_effect = lambda msg: sent_after_release.set()
        lock.acquire()
        t_ctx = threading.Thread(target=lambda: (acquired.set(), worker.update_context(["Arjun"])))
        t_ctx.start()
        acquired.wait(1)
        self.assertFalse(sent_after_release.wait(0.05))
        lock.release()
        t_ctx.join(1)
        self.assertTrue(sent_after_release.is_set())
        worker.pipe.send.side_effect = None
        self.assertEqual(worker.decode(np.zeros(160, np.float32)), "Open Notepad")
        worker.pipe.poll.assert_called_once_with(25)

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
        def load(name, stop, *, device="auto"):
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
        self.assertEqual(panel.voice_name.get(),DESKTOP)
        panel.speak()
        started.clear()
        panel.policy_name.set("Rules only")
        panel.voice_name.set(CHOICES[1])
        panel.speak()
        self.assertTrue(started.wait(2))
        panel.speak()
        panel.audio_thread.join(3)
        self.assertEqual(order,[(op,name) for name in (DESKTOP,CHOICES[1]) for op in ("load","close")])
        self.assertEqual(str(panel.selectors[0]["state"]),"readonly")
        panel.activity.win.destroy()
        data=panel.activity.history.path.read_text(encoding="utf8")
        self.assertIn("Session peak RAM",data)
        self.assertIn("released",data)
