import threading
import unittest
import numpy as np
from app.local_voice import capture, command


class VoiceLoopTests(unittest.TestCase):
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
