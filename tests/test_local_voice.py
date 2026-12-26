import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import numpy as np

from app.local_voice import (
    BASE_DESKTOP_HOTWORDS,
    LocalVoice,
    capture,
    command,
    preprocess_audio,
    sanitize_context_terms,
)
from app import pipeline


class VoiceLoopTests(unittest.TestCase):
    def test_partial_pause_is_not_an_agent_stop(self):
        from app.local_voice import StreamingTurn, transcript
        from app.mistral_realtime import detect_barge_in
        class Engine:
            streaming = True
            stop = threading.Event()
            def stream(self, blocks, preview):
                for partial in ("Pause", "Pause the", "Pause the vi", "Pause the video"):
                    preview(partial)
                return "Pause the video."
        events = []
        turn = StreamingTurn(Engine(), lambda kind, data: events.append(kind))
        turn.run()
        self.assertNotIn("emergency_pause", events)
        for text in ("Pause the video.", "Stop the YouTube video", "Pause playback", "Pause YouTube"):
            self.assertEqual(transcript(text, None, raw_mode=True), text)
            self.assertEqual(detect_barge_in(text), "")
        for text in ("Pause", "Stop", "Pause listening", "Stop the agent", "Cancel"):
            self.assertEqual(command(text), "pause")
        self.assertEqual(detect_barge_in("Pause the", partial=True), "")
        self.assertEqual(detect_barge_in("Pause listening", partial=True), "pause")

    def test_filter(self):
        self.assertEqual(command("Could you open Note Pad?"), "open Notepad?")
        self.assertEqual(command("Pause listening."), "pause")
        for phrase in ("thank you", "I might open Notepad", "don't click Save", ""):
            self.assertFalse(command(phrase))

    def test_turn(self):
        frame = np.ones(512, np.float32)
        blocks = [frame]*20 + [frame*0]*24
        samples, target = capture(blocks,lambda x:x[0],lambda:5,lambda msg:None,threading.Event())
        self.assertEqual(target,5)
        self.assertEqual(len(samples),44*512)

    def test_silence_cancellation_and_long_turn(self):
        frame = np.ones(512,np.float32)
        stop = threading.Event()
        for blocks in ([frame*0]*100,[frame]*680,[frame]*6+[frame*0]*23):
            self.assertIsNone(capture(blocks,lambda x:x[0],lambda:1,lambda msg:None,stop))
        stop.set()
        self.assertIsNone(capture([frame]*30,lambda x:x[0],self.fail,self.fail,stop))

    def test_truncated_utterance_never_becomes_a_command(self):
        # Mid-verb and bare-verb truncations are filtered before planning.
        for phrase in ("ope", "open", "open ", "type", "calc", "press"):
            self.assertEqual(command(phrase), "")
        # A clip cut off mid-word, without endpointing silence, yields no command.
        frame = np.ones(512,np.float32)
        stop = threading.Event()
        self.assertIsNone(capture([frame]*10,lambda x:x[0],lambda:1,lambda msg:None,stop))
        # Mid-name truncation is heard, but local planning must reject it
        # (covered in test_contextual); it never reaches dispatch from here.
        self.assertEqual(command("open Note"), "open Note")


class PreprocessAndContextTests(unittest.TestCase):
    def test_preprocess_audio_normalizes_quiet_and_pads(self):
        t = np.arange(1600, dtype=np.float32) / 16000.0
        quiet = (0.02 * np.sin(2 * np.pi * 440 * t) + 0.05).astype(np.float32)
        out = preprocess_audio(quiet, rate=16000, pad_ms=250)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(len(out), 1600 + 2 * 4000)
        body = out[4000:-4000]
        self.assertAlmostEqual(float(np.mean(body)), 0.0, places=4)
        # Gain clamped at 4.0x
        orig_rms = float(np.sqrt(np.mean((quiet - np.mean(quiet)) ** 2)))
        new_rms = float(np.sqrt(np.mean(body ** 2)))
        self.assertAlmostEqual(new_rms / orig_rms, 4.0, places=2)
        self.assertTrue(np.all(out[:4000] == 0.0))
        self.assertTrue(np.all(out[-4000:] == 0.0))

    def test_preprocess_audio_peak_ceiling_and_no_attenuation(self):
        spike = np.zeros(1600, dtype=np.float32)
        spike[100] = 0.5
        out = preprocess_audio(spike, pad_ms=0)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.9501)

        t = np.arange(1600, dtype=np.float32) / 16000.0
        loud = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out_loud = preprocess_audio(loud, pad_ms=0)
        self.assertAlmostEqual(float(np.max(np.abs(out_loud))), 0.5, places=4)

        zeros = np.zeros(512, dtype=np.float32)
        out_zeros = preprocess_audio(zeros, rate=16000, pad_ms=250)
        self.assertEqual(len(out_zeros), 8512)
        self.assertTrue(np.all(out_zeros == 0.0))

    def test_sanitize_context_terms(self):
        raw = [
            "Ria",
            "ria",
            "A",
            "  All   chats, ",
            "bad\x00term",
            "x" * 33,
            *[f"Item{i}" for i in range(20)],
        ]
        cleaned = sanitize_context_terms(raw)
        self.assertEqual(cleaned[0], "Ria")
        self.assertEqual(cleaned[1], "All chats")
        self.assertEqual(len(cleaned), 16)
        self.assertNotIn("A", cleaned)
        self.assertNotIn("bad\x00term", cleaned)

    def test_local_voice_cpu_skips_cuda_and_uses_beam_3(self):
        fake_whisper = Mock()
        fake_vad = Mock(return_value=SimpleNamespace(session=Mock()))
        with patch.dict("sys.modules", {
            "faster_whisper": SimpleNamespace(WhisperModel=fake_whisper),
            "faster_whisper.vad": SimpleNamespace(get_vad_model=fake_vad),
        }), patch("pathlib.Path.is_file", side_effect=AssertionError("must not probe cublas on cpu")):
            voice = LocalVoice(desktop=True, device="cpu", cpu_threads=6)
        self.assertEqual(voice.device, "CPU")
        self.assertEqual(voice.beam_size, 3)
        self.assertEqual(voice.hotwords, BASE_DESKTOP_HOTWORDS)
        fake_whisper.assert_called_once_with(
            "small", device="cpu", compute_type="int8", cpu_threads=6, local_files_only=True
        )

    def test_local_voice_update_context_and_decode_gate(self):
        engine = LocalVoice.__new__(LocalVoice)
        engine.hotwords = BASE_DESKTOP_HOTWORDS
        engine._dynamic_terms = ()
        engine.beam_size = 3
        engine.model = Mock()
        engine.update_context(["WhatsApp", "All chats", "Ria", "Arjun", "ria"])
        hw = engine._effective_hotwords()
        self.assertIn("All chats", hw)
        self.assertIn("Ria", hw)
        self.assertIn("Arjun", hw)
        self.assertEqual(hw.lower().count("whatsapp"), 1)

        t = np.arange(1600, dtype=np.float32) / 16000.0
        voiced = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        # Valid short name with nsp=0.03 and avg_logprob=-1.02 MUST pass!
        seg_arjun = SimpleNamespace(text="Arjun", avg_logprob=-1.02, no_speech_prob=0.03, compression_ratio=0.8)
        engine.model.transcribe.return_value = ([seg_arjun], None)
        report = Mock()
        engine.decode(voiced, report=report)
        report.assert_called_once_with("Arjun", "No supported command")
        kwargs = engine.model.transcribe.call_args.kwargs
        self.assertEqual(kwargs["condition_on_previous_text"], False)
        self.assertEqual(kwargs["temperature"], (0.0, 0.2))
        self.assertNotIn("no_repeat_ngram_size", kwargs)
        self.assertEqual(kwargs["beam_size"], 3)

        # High compression_ratio loop -> rejected
        seg_loop = SimpleNamespace(text="scroll down", avg_logprob=-0.2, no_speech_prob=0.1, compression_ratio=3.1)
        engine.model.transcribe.return_value = ([seg_loop], None)
        report.reset_mock()
        self.assertEqual(engine.decode(voiced, report=report), "")
        self.assertIn("Repetitive", report.call_args.args[1])

        # Very high no_speech_prob -> rejected
        seg_sil = SimpleNamespace(text="thanks", avg_logprob=-0.5, no_speech_prob=0.90, compression_ratio=1.0)
        engine.model.transcribe.return_value = ([seg_sil], None)
        report.reset_mock()
        self.assertEqual(engine.decode(voiced, report=report), "")
        self.assertIn("silence", report.call_args.args[1])

        # Combined moderate nsp + very low logprob -> rejected
        seg_low = SimpleNamespace(text="hmm", avg_logprob=-1.25, no_speech_prob=0.70, compression_ratio=1.0)
        engine.model.transcribe.return_value = ([seg_low], None)
        report.reset_mock()
        self.assertEqual(engine.decode(voiced, report=report), "")
        self.assertIn("Low confidence", report.call_args.args[1])

        # Very quiet audio (pre-norm RMS < 0.008) -> rejected as background noise
        quiet = (0.003 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        seg_quiet = SimpleNamespace(text="next tab", avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.0)
        engine.model.transcribe.return_value = ([seg_quiet], None)
        report.reset_mock()
        self.assertEqual(engine.decode(quiet, report=report), "")
        self.assertEqual(report.call_args.args[1], "Background noise ignored")

        # Multi-clause hotword-echo hallucination on low confidence -> rejected
        seg_echo = SimpleNamespace(
            text="the video, resume the video, next tab, go back",
            avg_logprob=-0.70,
            no_speech_prob=0.20,
            compression_ratio=1.1,
        )
        engine.model.transcribe.return_value = ([seg_echo], None)
        report.reset_mock()
        self.assertEqual(engine.decode(voiced, report=report), "")
        self.assertEqual(report.call_args.args[1], "Background noise ignored")

        # Normal single commands and 2-clause repeats MUST stay 100% accepted
        for phrase in ("next tab", "go back", "scroll down", "scroll down, scroll down"):
            seg_ok = SimpleNamespace(text=phrase, avg_logprob=-0.70, no_speech_prob=0.20, compression_ratio=1.0)
            engine.model.transcribe.return_value = ([seg_ok], None)
            report.reset_mock()
            engine.decode(voiced, report=report)
            self.assertNotEqual(report.call_args.args[1], "Background noise ignored", phrase)


class PipelineAudioTests(unittest.TestCase):
    def test_resample_anti_aliasing_av_and_sinc(self):
        sr = 48000
        t = np.arange(sr // 2, dtype=np.float32) / sr
        tone_18k = np.sin(2 * np.pi * 18000 * t).astype(np.float32)

        out_av = pipeline.resample(tone_18k, sr)
        rms_av = float(np.sqrt(np.mean(out_av[100:-100] ** 2)))
        self.assertLess(rms_av, 0.05)

        out_sinc = pipeline._resample_sinc(tone_18k, sr, pipeline.RATE)
        rms_sinc = float(np.sqrt(np.mean(out_sinc[100:-100] ** 2)))
        self.assertLess(rms_sinc, 0.05)

        tone_1k = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        out_1k = pipeline.resample(tone_1k, sr)
        rms_1k = float(np.sqrt(np.mean(out_1k[100:-100] ** 2)))
        self.assertGreater(rms_1k, 0.6)

    def test_streaming_resampler_no_chunk_boundary_clicks(self):
        sr = 48000
        block_size = sr // 50  # 20 ms = 960 samples
        t = np.arange(sr // 2, dtype=np.float32) / sr
        sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        whole = pipeline.resample(sine, sr)
        whole_d2 = float(np.max(np.abs(np.diff(whole[100:-100], 2))))

        resampler = pipeline._StreamingResampler(sr, pipeline.RATE)
        streamed = np.concatenate([
            resampler.process(sine[i:i + block_size])
            for i in range(0, len(sine), block_size)
        ])
        streamed_d2 = float(np.max(np.abs(np.diff(streamed[100:-100], 2))))
        self.assertLessEqual(streamed_d2, whole_d2 * 1.15)

    def test_microphone_tolerates_isolated_overflows(self):
        block = np.zeros((320, 1), dtype=np.float32)
        flags = [False, True, True, True, True, False, True, True, True, True, True]
        reads = iter([(block, ov) for ov in flags])

        class FakeStream:
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def read(self, n):
                return next(reads)

        fake_sd = SimpleNamespace(
            PortAudioError=RuntimeError,
            check_input_settings=lambda **kw: None,
            InputStream=lambda **kw: FakeStream(),
        )
        with patch.dict("sys.modules", {"sounddevice": fake_sd}):
            gen = pipeline.microphone(len(flags) / 50.0)
            self.assertEqual(len(next(gen)), 320)
            self.assertEqual(len(next(gen)), 320)
            with self.assertRaisesRegex(RuntimeError, "overran"):
                next(gen)
