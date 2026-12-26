import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from app.live_history import SessionLog


class HistoryTests(unittest.TestCase):
    @patch("app.live_history.Board", side_effect=OSError)
    def test_sessions(self, board):
        with tempfile.TemporaryDirectory() as tmp:
            sessions = []
            for i in range(2):
                history = SessionLog(Path(tmp))
                for j in range(510):
                    history.queue.put(("12:34", "Speech", f"café {i} {j}", "turn-3"))
                history.close()
                sessions.append(history.path)
                rows = history.path.read_text(encoding="utf-8").splitlines()
                self.assertTrue(rows[-2].startswith("Session peak RAM"))
                self.assertEqual([r.split("  |  RAM")[0] for r in rows if r.startswith("12:34")],
                                 [f"12:34 #3  Speech  café {i} {j}  |  GPU VRAM unavailable" for j in range(510)])
                self.assertIn("unavailable",history.vram)
            self.assertNotEqual(*sessions)

    @patch("app.live_history.Board")
    def test_disk_failure(self, board):
        board.return_value.read.return_value = (300 << 20, 6144 << 20)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"file"
            folder.touch()
            history = SessionLog(folder)
            history.close()
            self.assertEqual(history.status,"Log unavailable")
            board.return_value.close.assert_called_once()


    @patch("app.live_history.SAMPLE_INTERVAL_S", 0.05)
    @patch("app.live_history.Board")
    def test_peak_between_events(self, board):
        from threading import Event
        spike = Event()
        values = iter([300, 2000, 4500, 1500, 400])
        def read():
            used = next(values, 400)
            if used == 4500:
                spike.set()
            return used << 20, 6144 << 20
        board.return_value.read.side_effect = read
        with tempfile.TemporaryDirectory() as tmp:
            import time as _time
            history = SessionLog(Path(tmp))
            try:
                _time.sleep(0.07)
                history.queue.put(("12:00", "Route", "start", "turn-1"))
                self.assertTrue(spike.wait(3))
                _time.sleep(0.07)
                history.queue.put(("12:01", "Result", "done", "turn-1"))
            finally:
                history.close()
            rows = history.path.read_text(encoding="utf-8").splitlines()
            events = [r.split(" (")[0] for r in rows]
            self.assertTrue(any(e.startswith("12:00 #1  Route  start  |  GPU VRAM  ") for e in events))
            self.assertTrue(any(e.startswith("12:01 #1  Result  done  |  GPU VRAM  ") for e in events))
            self.assertTrue(rows[-1].startswith("Session peak GPU VRAM  4,500 / 6,144 MiB at "))
            board.return_value.close.assert_called_once()
