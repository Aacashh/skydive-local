"""Offline unit tests for deterministic Tier-0 incognito / private browser window routing."""
from __future__ import annotations

import threading
import unittest
from unittest.mock import Mock, patch

from app import clarifier
from app import quick_commands as qc
from app import windows_direct as wd
from app.windows_focus import WindowSummary


class IncognitoQuickCommandTests(unittest.TestCase):
    def test_standalone_incognito_and_private_phrases(self):
        for phrase in (
            "incognito",
            "incognito tab",
            "incognito window",
            "open incognito",
            "open an incognito tab",
            "open incognito tab",
            "open a new incognito tab",
            "open incognito window",
            "new incognito window",
            "open private window",
            "open a private tab",
            "new private tab",
            "open inprivate window",
            "open an inprivate tab",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(qc.quick_command(phrase), ("incognito", ""))

        self.assertEqual(qc.quick_command("open private window with tor"), ("incognito", "tor"))
        self.assertEqual(qc.quick_command("new tor window"), ("incognito", "tor"))

    def test_clarifier_accepts_incognito_and_fuzzy_recovers_asr(self):
        for clear in (
            "open an incognito tab",
            "open incognito window",
            "open private window in Firefox",
            "open youtube in incognito",
        ):
            self.assertIsNone(clarifier.assess_command(clear), clear)

        fuzzy = clarifier.assess_command("in cognitive")
        self.assertIsNotNone(fuzzy)
        self.assertEqual(fuzzy.suggested_rewrite, "Open an incognito tab")


class IncognitoWindowsDirectTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.brave_target = (10, (100, "New Tab - Brave"))
        self.firefox_target = (20, (200, "Mozilla Firefox"))

    def test_focused_chromium_and_firefox_use_exact_shortcuts(self):
        sent = []
        fg = [10]

        def make_direct(new_hwnd):
            def fake_direct(goal, stop, *, require_focus=False):
                sent.append((goal.payload[0], goal.payload[1], require_focus))
                fg[0] = new_hwnd
            return fake_direct

        # Chromium (Brave/Chrome/Edge) -> ctrl+shift+n
        for exe, label in (("brave.exe", "Brave"), ("chrome.exe", "Chrome"), ("msedge.exe", "Edge")):
            sent.clear()
            fg[0] = 10
            with patch.object(wd, "foreground", side_effect=lambda: fg[0]), \
                 patch.object(wd, "identity", side_effect=lambda h: (100, f"Title - {label}") if h == 10 else (100, f"Private - {label}")), \
                 patch.object(wd, "executable", return_value=exe), \
                 patch.object(wd, "app_windows", return_value={10}), \
                 patch.object(wd, "app_binding", side_effect=lambda h, e: (h, (100, "Private")) if h == 11 else None), \
                 patch.object(wd, "focus_window", return_value=True), \
                 patch.object(wd, "run_direct", side_effect=make_direct(11)):
                res = wd.run_window_command("open an incognito tab", (10, (100, f"Title - {label}")), self.stop)
            self.assertIn(label, res)
            self.assertEqual(sent, [("press", "ctrl+shift+n", True)])

        # Firefox -> ctrl+shift+p
        sent.clear()
        fg[0] = 20
        with patch.object(wd, "foreground", side_effect=lambda: fg[0]), \
             patch.object(wd, "identity", side_effect=lambda h: (200, "Mozilla Firefox")), \
             patch.object(wd, "executable", return_value="firefox.exe"), \
             patch.object(wd, "app_windows", return_value={20}), \
             patch.object(wd, "app_binding", side_effect=lambda h, e: (h, (200, "Private")) if h == 21 else None), \
             patch.object(wd, "focus_window", return_value=True), \
             patch.object(wd, "run_direct", side_effect=make_direct(21)):
            res = wd.run_window_command("open private window", self.firefox_target, self.stop)
        self.assertIn("Firefox", res)
        self.assertEqual(sent, [("press", "ctrl+shift+p", True)])

        # Brave Tor -> alt+shift+n
        sent.clear()
        fg[0] = 10
        with patch.object(wd, "foreground", side_effect=lambda: fg[0]), \
             patch.object(wd, "identity", side_effect=lambda h: (100, "New Tab - Brave")), \
             patch.object(wd, "executable", return_value="brave.exe"), \
             patch.object(wd, "app_windows", return_value={10}), \
             patch.object(wd, "app_binding", side_effect=lambda h, e: (h, (100, "Tor")) if h == 11 else None), \
             patch.object(wd, "focus_window", return_value=True), \
             patch.object(wd, "run_direct", side_effect=make_direct(11)):
            res = wd.run_window_command("open private window with tor", self.brave_target, self.stop)
        self.assertIn("Tor", res)
        self.assertEqual(sent, [("press", "alt+shift+n", True)])

    def test_named_browser_and_unfocused_desktop_fallback(self):
        chrome_win = WindowSummary(hwnd=30, exe="chrome.exe", title="New Tab - Google Chrome", state="visible")
        sent = []
        fg = [30]

        def fake_direct(g, s, **k):
            sent.append(g.payload[1])
            fg[0] = 31

        with patch.object(wd, "find_app_windows", return_value=[chrome_win]), \
             patch.object(wd, "focus_window", return_value=True) as focus_mock, \
             patch.object(wd, "foreground", side_effect=lambda: fg[0]), \
             patch.object(wd, "identity", side_effect=lambda h: (300, "Google Chrome")), \
             patch.object(wd, "executable", return_value="chrome.exe"), \
             patch.object(wd, "app_windows", return_value={30}), \
             patch.object(wd, "app_binding", side_effect=lambda h, e: (h, (300, "Incognito")) if h == 31 else None), \
             patch.object(wd, "run_direct", side_effect=fake_direct):
            res = wd.run_window_command("open an incognito tab in Chrome", None, self.stop)
        self.assertEqual(res, "Opened incognito window in Chrome.")
        focus_mock.assert_called()
        self.assertEqual(sent, ["ctrl+shift+n"])

    def test_incognito_plus_url_navigates_without_extra_tab(self):
        nav_calls = []
        sent = []
        fg = [10]

        def fake_nav(hwnd, bound, address, stop, *, need_new_tab=True):
            nav_calls.append((hwnd, address, need_new_tab))

        def fake_direct(g, s, **k):
            sent.append(g.payload[1])
            fg[0] = 12

        for phrase, expected_url in (
            ("open an incognito tab and go to youtube.com", "https://youtube.com"),
            ("open github in incognito", "https://github.com"),
            ("go to x.com in a private window", "https://x.com"),
        ):
            nav_calls.clear()
            sent.clear()
            fg[0] = 10
            with self.subTest(phrase=phrase):
                with patch.object(wd, "foreground", side_effect=lambda: fg[0]), \
                     patch.object(wd, "identity", side_effect=lambda h: (100, "New Tab - Brave")), \
                     patch.object(wd, "executable", return_value="brave.exe"), \
                     patch.object(wd, "app_windows", return_value={10}), \
                     patch.object(wd, "app_binding", side_effect=lambda h, e: (h, (100, "Private - Brave")) if h == 12 else None), \
                     patch.object(wd, "focus_window", return_value=True), \
                     patch.object(wd, "run_direct", side_effect=fake_direct), \
                     patch.object(wd, "_keyboard_fallback_navigate", side_effect=fake_nav):
                    res = wd.run_window_command(phrase, self.brave_target, self.stop)
                self.assertIn(expected_url, res)
                self.assertEqual(sent, ["ctrl+shift+n"])
                self.assertEqual(nav_calls, [(12, expected_url, False)])


if __name__ == "__main__":
    unittest.main()
