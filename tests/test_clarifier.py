"""Unit tests for app/clarifier.py (zero-GPU clarifying gate & resolver)."""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.clarifier import (
    Clarification,
    PendingClarification,
    assess_command,
    resolve_clarification,
)


def _word_count(text: str) -> int:
    return len(text.split())


class ClarifierAssessTests(unittest.TestCase):
    def test_live_log_garbled_asr_examples_trigger_clarification(self):
        fuzzy_cases = {
            "Open, Drew Brozo.": "Open Brave browser",
            "Bree, bro.": "Open Brave browser",
            "I'm in Brio, Broso.": "Open Brave browser",
            "go to exportable.": "Go to the Explore tab",
        }
        for utterance, expected_rewrite in fuzzy_cases.items():
            with self.subTest(utterance=utterance):
                clar = assess_command(utterance)
                self.assertIsNotNone(clar, f"Expected clarification for {utterance!r}")
                self.assertEqual(clar.reason, "asr_fuzzy")
                self.assertEqual(clar.suggested_rewrite, expected_rewrite)
                self.assertLessEqual(_word_count(clar.question), 14, clar.question)

        unclear_cases = (
            "Standard.",
            "If you were dead.",
            "So it's future.",
        )
        for utterance in unclear_cases:
            with self.subTest(utterance=utterance):
                clar = assess_command(utterance)
                self.assertIsNotNone(clar, f"Expected clarification for {utterance!r}")
                self.assertEqual(clar.reason, "unclear_utterance")
                self.assertLessEqual(_word_count(clar.question), 14, clar.question)

    def test_unambiguous_commands_never_intercepted(self):
        clear_commands = (
            "Open Brave browser",
            "Go to youtube.com",
            "Go to x.com",
            "Click on Drake's video",
            "Remember my default browser is Brave",
            "Forget my shipping city",
            "Pause",
            "Minimize this window",
            "Refresh the page",
            "Scroll down",
            "Go back",
            "Search YouTube for Drake",
            "Search YouTube for The Weeknd",
            "Open Paint",
            "Click search",
            "Open Windows Settings",
            "In Brave, search for Drake",
            "go to the business tab",
            "on the Twitter page, go to the Business tab",
            "open the profile of Paul Mert",
            "go to home",
            "open Drake's channel",
        )
        for cmd in clear_commands:
            with self.subTest(cmd=cmd):
                self.assertIsNone(assess_command(cmd), f"False positive on {cmd!r}")

    def test_ambiguous_search_on_desktop_with_multiple_apps(self):
        clar = assess_command(
            "search for Drake",
            app_exe="explorer.exe",
            window_title="Program Manager",
            open_windows=("brave.exe", "whatsapp.exe"),
        )
        self.assertIsNotNone(clar)
        self.assertEqual(clar.reason, "ambiguous_app")
        self.assertIn("Brave", clar.question)
        self.assertIn("WhatsApp", clar.question)
        self.assertEqual(clar.candidates, ("Brave", "WhatsApp"))
        self.assertLessEqual(_word_count(clar.question), 14)

    def test_ambiguous_search_on_desktop_with_no_open_apps(self):
        clar = assess_command("search for Drake", app_exe="desktop", open_windows=())
        self.assertIsNotNone(clar)
        self.assertEqual(clar.question, "Which app should I search in?")

    def test_memory_preference_avoids_nagging_for_search(self):
        retriever = MagicMock()
        retriever.retrieve.return_value = SimpleNamespace(
            items=(
                SimpleNamespace(
                    item=SimpleNamespace(kind="preference", slot_key="pref.browser", value="brave")
                ),
            ),
            lines=("[pref] pref.browser=brave",),
        )
        clar = assess_command(
            "search for Drake",
            app_exe="explorer.exe",
            open_windows=("brave.exe", "whatsapp.exe"),
            memory_retriever=retriever,
        )
        self.assertIsNone(clar)
        retriever.retrieve.assert_called_once()

    def test_open_settings_in_browser_asks_scope(self):
        clar = assess_command("open settings", app_exe="brave.exe", window_title="New Tab - Brave")
        self.assertIsNotNone(clar)
        self.assertEqual(clar.question, "Windows Settings or Brave settings?")
        self.assertEqual(clar.candidates, ("Windows Settings", "Brave settings"))
        self.assertLessEqual(_word_count(clar.question), 14)

        # Explicit target should not trigger clarification
        self.assertIsNone(assess_command("Open Windows Settings", app_exe="brave.exe"))
        self.assertIsNone(assess_command("Open Brave settings", app_exe="brave.exe"))

    def test_chat_command_outside_chat_app_asks_which_app(self):
        clar = assess_command(
            "open the 2nd chat",
            app_exe="brave.exe",
            open_windows=("whatsapp.exe", "chatgpt.exe"),
        )
        self.assertIsNotNone(clar)
        self.assertIn("WhatsApp", clar.question)
        self.assertIn("ChatGPT", clar.question)
        self.assertLessEqual(_word_count(clar.question), 14)

        # When inside WhatsApp, unambiguous.
        self.assertIsNone(assess_command("open the 2nd chat", app_exe="whatsapp.exe"))
        # "new chat" outside chat app with no open chats defaults cleanly.
        clar_default = assess_command("new chat", app_exe="notepad.exe")
        self.assertIsNotNone(clar_default)
        self.assertIn("WhatsApp", clar_default.question)
        self.assertIn("ChatGPT", clar_default.question)

    def test_browser_nav_on_desktop_with_multiple_browsers_asks(self):
        clar = assess_command(
            "refresh",
            app_exe="explorer.exe",
            open_windows=("brave.exe", "chrome.exe"),
        )
        self.assertIsNotNone(clar)
        self.assertEqual(clar.question, "Which browser — Brave or Chrome?")
        self.assertEqual(clar.candidates, ("Brave", "Chrome"))

        # Only one browser open -> no nagging (direct routing can focus it).
        self.assertIsNone(
            assess_command("refresh", app_exe="explorer.exe", open_windows=("brave.exe",))
        )

    def test_latency_under_5ms(self):
        t0 = time.perf_counter()
        for _ in range(100):
            assess_command(
                "Open, Drew Brozo.",
                app_exe="explorer.exe",
                open_windows=("brave.exe", "whatsapp.exe"),
            )
            assess_command("Search YouTube for Drake")
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
        self.assertLess(avg_ms, 5.0)


class ClarifierResolveTests(unittest.TestCase):
    def test_confirm_and_cancel_replies(self):
        clar = Clarification(
            question="Did you mean 'Open Brave browser'?",
            original_goal="Open, Drew Brozo.",
            candidates=("Open Brave browser",),
            suggested_rewrite="Open Brave browser",
            reason="asr_fuzzy",
        )
        pending = PendingClarification(clarification=clar, created_at=100.0, ttl_s=30.0)

        for yes in ("yes", "Yeah.", "yep", "correct", "sure", "do it"):
            with self.subTest(reply=yes):
                self.assertEqual(
                    resolve_clarification(yes, pending, now=105.0),
                    ("resolved", "Open Brave browser"),
                )
        for no in ("no", "nope", "cancel", "never mind", "skip"):
            with self.subTest(reply=no):
                self.assertEqual(
                    resolve_clarification(no, pending, now=105.0),
                    ("cancelled", None),
                )

    def test_short_candidate_answers_and_settings(self):
        search_pending = PendingClarification(
            clarification=Clarification(
                question="Which app should I search in — Brave or WhatsApp?",
                original_goal="search for Drake",
                candidates=("Brave", "WhatsApp"),
                reason="ambiguous_app",
            ),
            created_at=10.0,
        )
        self.assertEqual(
            resolve_clarification("Brave", search_pending, now=12.0),
            ("resolved", "In Brave, search for Drake"),
        )
        self.assertEqual(
            resolve_clarification("second one", search_pending, now=12.0),
            ("resolved", "In WhatsApp, search for Drake"),
        )
        self.assertEqual(
            resolve_clarification("YouTube", search_pending, now=12.0),
            ("resolved", "In YouTube, search for Drake"),
        )

        settings_pending = PendingClarification(
            clarification=Clarification(
                question="Windows Settings or Brave settings?",
                original_goal="open settings",
                candidates=("Windows Settings", "Brave settings"),
                reason="ambiguous_scope",
            ),
            created_at=10.0,
        )
        self.assertEqual(
            resolve_clarification("Windows Settings", settings_pending, now=12.0),
            ("resolved", "Open Windows Settings"),
        )
        self.assertEqual(
            resolve_clarification("Brave settings", settings_pending, now=12.0),
            ("resolved", "Open Brave settings"),
        )

    def test_ttl_expiry_and_superseding_commands(self):
        pending = PendingClarification(
            clarification=Clarification(
                question="Not sure what you meant by 'Standard' — which app or action?",
                original_goal="Standard.",
                reason="unclear_utterance",
            ),
            created_at=10.0,
            ttl_s=30.0,
        )
        self.assertEqual(
            resolve_clarification("yes", pending, now=41.0),
            ("expired", None),
        )
        self.assertEqual(
            resolve_clarification("Open Notepad", pending, now=15.0),
            ("superseded", "Open Notepad"),
        )
        self.assertEqual(
            resolve_clarification("scroll down", pending, now=15.0),
            ("superseded", "scroll down"),
        )

    def test_cua_ask_freeform_confirmation_cancel_and_supersede(self):
        pending = PendingClarification(
            clarification=Clarification(
                question="Which submit button should I click?",
                original_goal="Click submit",
                reason="cua_ask",
            ),
            created_at=10.0,
            ttl_s=30.0,
        )
        # Free-form short and multi-word answers keep original_goal intact.
        self.assertEqual(
            resolve_clarification("the blue one", pending, now=12.0),
            ("resolved", "Click submit (clarification: the blue one)"),
        )
        self.assertEqual(
            resolve_clarification("the second submit button on the right", pending, now=12.0),
            ("resolved", "Click submit (clarification: the second submit button on the right)"),
        )
        # Confirmation words without suggested_rewrite must not produce "In yes, ..."
        self.assertEqual(
            resolve_clarification("yes", pending, now=12.0),
            ("resolved", "Click submit (user confirmed: yes)"),
        )
        # Cancel & brand-new command work as expected.
        self.assertEqual(
            resolve_clarification("cancel", pending, now=12.0),
            ("cancelled", None),
        )
        self.assertEqual(
            resolve_clarification("Open Notepad", pending, now=12.0),
            ("superseded", "Open Notepad"),
        )

    def test_single_candidate_confirm_word_resolves_to_candidate(self):
        pending = PendingClarification(
            clarification=Clarification(
                question="Did you mean WhatsApp?",
                original_goal="open the 2nd chat",
                candidates=("WhatsApp",),
                suggested_rewrite="",
                reason="ambiguous_app",
            ),
            created_at=10.0,
            ttl_s=30.0,
        )
        for reply in ("yes", "yeah", "sure"):
            with self.subTest(reply=reply):
                self.assertEqual(
                    resolve_clarification(reply, pending, now=12.0),
                    ("resolved", "In WhatsApp, open the 2nd chat"),
                )


if __name__ == "__main__":
    unittest.main()
