"""Manual speech regression. No real input, network, or contact data."""
import threading
import unittest
from unittest.mock import patch, Mock

from app.local_voice import command
from app.native_plan import desktop_plan
from app import windows_direct as d
from app import selection_restore as sr


class Navigation(unittest.TestCase):
    def setUp(self):
        self.apps = [dict(Name=n, AppID=n) for n in
                     ("Notepad", "WhatsApp", "Google Antigravity", "Paint", "Paint 3D")]
        self.enterContext(patch.object(d, "installed_apps", return_value=self.apps))
        self.target = (7, (981, "WhatsApp"))
        self.enterContext(patch.object(d, "identity", return_value=(*self.target[1], (0,0,640,480))))
        self.exe = self.enterContext(patch.object(d, "executable", return_value="whatsapp.exe"))

    def plan(self, phrase):
        return d.contextual_plan(command(phrase), self.target, "", set())[0].payload

    def test_names(self):
        for phrase, app in [("Can you please open the notepad?", "Notepad"),
                            ("Open what's up.", "WhatsApp"), ("open whatsap", "WhatsApp"),
                            ("open antigravity.", "Google Antigravity"), ("open Paint", "Paint")]:
            self.assertEqual(self.plan(phrase)[2], app)
        self.apps.append(dict(Name="Antigravity Tools", AppID="tool"))
        for phrase in ("open Antigravity", "Open Note", "open note birds", "open whats"):
            with self.assertRaises(ValueError):
                self.plan(phrase)

    def test_browse(self):
        for phrase, url in [("Go to x.com", "https://x.com"), ("visit GitHub.com", "https://github.com"),
                            ("open x dot com.", "https://x.com")]:
            self.assertEqual(self.plan(phrase)[:2], ("visit", url))
        for bad in ("file:///x", "https://ok.com@bad.com", "x.com & calc", "127.0.0.1",
                    "localhost", "x.com; press enter", "ok.com/path", "example.com\\x"):
            with self.assertRaises(ValueError):
                self.plan("go to "+bad)

    def test_exact_duplicate_requires_a_unique_pin(self):
        self.apps.extend([dict(Name="Atlas", AppID=x) for x in ("a","b")])
        with self.assertRaises(ValueError):
            self.plan("open atlas")
        self.apps[-1]["Pinned"] = True
        self.assertEqual(self.plan("open atlas")[1],"b")
        self.apps[-2]["Pinned"] = True
        with self.assertRaises(ValueError):
            self.plan("open atlas")

    def test_context(self):
        self.assertEqual(self.plan("open the Mira's chat")[:2], ("chat","Mira"))
        self.assertEqual(self.plan("open chat with Mira")[:2], ("chat","Mira"))
        self.assertEqual(self.plan("scroll it up.")[:2], ("scroll","up"))
        self.assertEqual(self.plan("close what's up")[0], "close")
        with self.assertRaises(ValueError):
            self.plan("close paint")
        self.exe.return_value = "notepad.exe"
        self.assertEqual(self.plan("create a new node")[0], "tab")
        with self.assertRaises(ValueError):
            self.plan("open Mira's chat")

    def test_cancel_and_drawing(self):
        self.assertFalse(command("open this chat, nevermind"))
        self.assertEqual(command("nevermind."),"never mind")
        self.assertEqual(command("stop"),"pause")
        self.assertEqual(command("type nevermind"), "type nevermind")
        for text in ("Alright, draw me a picture of a flower.", "draw me something"):
            goals = desktop_plan(command(text))
            self.assertEqual(goals[0].app,"Paint")
            self.assertTrue(goals[0].payload)
        with self.assertRaisesRegex(ValueError, "drawing"):
            desktop_plan("draw a spaceship")

    def test_navigation_does_not_claim_success_from_launch(self):
        with patch.object(d.os,"startfile") as launch:
            goals = d.direct_plan("go to x.com")
            _, receipts = d.run_routed(goals,threading.Event(),Mock())
            launch.assert_called_once_with("https://x.com")
            self.assertEqual(receipts[-1].status,"unknown")

    def test_only_unique_visible_chat_rows(self):
        row = Mock(Name="Mira, yesterday",ControlTypeName="ListItemControl",IsEnabled=True,IsOffscreen=False)
        self.assertTrue(d.matches_control(row,"chat","Mira"))
        self.assertFalse(d.matches_control(row,"chat","Mir"))
        row.ControlTypeName = "ButtonControl"
        self.assertFalse(d.matches_control(row,"chat","Mira"))

    @patch.object(sr,"input_tick",return_value=77)
    def test_restore_only_verified_unchanged_selection(self,tick):
        row = Mock(Name="Mira",ControlTypeName="ListItemControl",IsEnabled=True,IsOffscreen=False)
        row.GetRuntimeId.return_value = [1,2]
        item = row.GetSelectionItemPattern.return_value
        container = item.SelectionContainer
        container.GetRuntimeId.return_value = [1]
        group = container.GetSelectionPattern.return_value
        group.CanSelectMultiple = group.IsSelectionRequired = False
        group.GetSelection.return_value = []
        prior = sr.before_click(row)
        self.assertIsNone(sr.after_click(row,prior,"app"))
        group.GetSelection.return_value = [row]
        inverse = sr.after_click(row,prior,"app")
        snapshot = Mock(return_value=Mock(target_tag="app",focused=True))
        tick.return_value = 78
        with self.assertRaises(RuntimeError):
            sr.restore(inverse,[row],snapshot,Mock())
        item.RemoveFromSelection.assert_not_called()
        tick.return_value = 77
        item.RemoveFromSelection.side_effect = lambda:setattr(group.GetSelection,"return_value",[])
        sr.restore(inverse,[row],snapshot,Mock())
        item.RemoveFromSelection.assert_called_once()
        with self.assertRaises(RuntimeError):
            sr.restore(inverse,[row],snapshot,Mock())
