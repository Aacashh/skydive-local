import os
import tkinter as tk
import unittest
from unittest.mock import patch

from app.desktop_operator import Panel
from app.local_voice import transcript


class ActivityTests(unittest.TestCase):
    def test_copy_full_session(self):
        from unittest.mock import MagicMock
        from app.activity_window import Activity
        dock = Activity.__new__(Activity)
        dock.win = MagicMock()
        dock.log = MagicMock()
        dock.log.yview.return_value = (0, 1)
        dock.log.index.return_value = "502.0"
        dock.copy_button = MagicMock()
        dock.entries = []
        dock.copy_reset = None
        for i in range(510):
            dock.add("12:00", "Tool", str(i), "turn-3")
        dock.copy_logs()
        dock.win.clipboard_append.assert_called_once_with(
            "".join(f"12:00 #3  Tool  {i}\n" for i in range(510)))
        dock.clear()
        dock.copy_logs()
        dock.win.clipboard_clear.assert_called_once()

    def test_filter(self):
        rows = []
        self.assertEqual(transcript("Please do not close the window", lambda *a: rows.append(a)), "")
        self.assertEqual(rows, [("Please do not close the window", "No supported command")])

    @unittest.skipUnless(os.getenv("DIVE_TEST_HOTKEY") == "1", "needs interactive desktop and free hotkeys")
    def test_panel_hotkey(self):
        # Interactive Windows test, no microphone, input injection or cloud.
        root = tk.Tk()
        with patch.object(Panel, "start_audio"), patch("app.windows_direct.installed_apps"):
            app = Panel(root, debug=True)
            try:
                root.update()
                turn = app.trace.begin_turn()
                with turn.span("provider"):
                    app.log("Speech", "Open Notepad", turn)
                app.poll()
                dock = app.activity
                self.assertIn("Mistral request", dock.log.get("1.0", "end"))
                if root.overrideredirect():
                    root.withdraw()
                else:
                    root.iconify()
                root.update()
                self.assertTrue(dock.win.winfo_viewable())
                for i in range(510):
                    dock.add("12:00", "Tool", str(i), turn.id)
                self.assertEqual(int(dock.log.index("end-1c").split(".")[0]), 501)
                dock.clear()
                self.assertFalse(dock.log.get("1.0","end-1c"))
                app.hotkeys.test_message()
                self.assertTrue(app.killed.wait(1))
                self.assertTrue(app.stop.is_set() and app.audio_stop.is_set())
            finally:
                app.hotkeys.__exit__()
                root.destroy()
