"""Unit tests for app/escalation.py, painting/DeskForge loop fixes, clarifier verbs, and tolerant type RIL parsing."""
from __future__ import annotations

import os
import threading
import unittest
from unittest.mock import Mock, patch

import cua_protocol as P
from app.clarifier import assess_command, resolve_clarification, PendingClarification, Clarification
from app.cua_loop import CuaRunner, LoopDetector, _should_verify_done, _normalize_app_token
from app.desktop_actuator import DesktopActuator
from app.escalation import (
    EscalationDecision,
    build_stuck_fallback_decision,
    classify_escalation,
)


def _frame(phash: str = "0000000000000000", delta_pct: float = 20.0) -> P.ScreenFrame:
    return P.ScreenFrame("", 640, 360, (0, 0, 1000, 1000), dpi_scale=1.0, phash=phash, delta_pct=delta_pct)


def _obs(goal: str = "Paint a house", app_exe: str = "mspaint.exe", title: str = "Untitled - Paint", step: int = 1, phash: str = "0000000000000000") -> P.AgentObservation:
    return P.AgentObservation(
        turn_id="t1",
        epoch=1,
        step=step,
        max_steps=20,
        goal=goal,
        app_exe=app_exe,
        window_title=title,
        cursor_norm=(500, 500),
        frame=_frame(phash=phash),
        hwnd=101,
    )


class EscalationClassifierTests(unittest.TestCase):
    def test_gated_by_cloud_and_api_key(self):
        for cloud_enabled, has_key in ((False, False), (False, True), (True, False)):
            with self.subTest(cloud=cloud_enabled, key=has_key):
                d = classify_escalation(
                    "Introduce yourself",
                    mode="deskforge",
                    cloud_enabled=cloud_enabled,
                    has_api_key=has_key,
                )
                self.assertIsInstance(d, EscalationDecision)
                self.assertFalse(d.should_escalate)
                self.assertEqual(d.category, "none")
                self.assertEqual(d.strategy, "primary")

                fb = build_stuck_fallback_decision(
                    "Open settings",
                    mode="deskforge",
                    cloud_enabled=cloud_enabled,
                    has_api_key=has_key,
                    step_summaries=("Step 1: «click!10,10» -> unchanged",),
                )
                self.assertFalse(fb.should_escalate)

    def test_self_intro_escalation_and_prompt_override(self):
        for phrase in ("Introduce yourself", "Who are you?", "What can you do?", "Tell us about yourself"):
            with self.subTest(phrase=phrase):
                d = classify_escalation(phrase, mode="deskforge", cloud_enabled=True, has_api_key=True)
                self.assertTrue(d.should_escalate)
                self.assertEqual(d.category, "self_intro")
                self.assertEqual(d.strategy, "cloud_cua")
                self.assertTrue(d.speak_summary)
                self.assertIsNotNone(d.goal_prompt_override)
                self.assertIn("AakashDive", d.goal_prompt_override)
                self.assertIn("Notepad", d.goal_prompt_override)

    def test_paint_art_escalation_high_reasoning_and_20_steps(self):
        for phrase in ("Paint a house", "Draw a cat in Paint", "Sketch a tree", "Doodle a sun", "Open Paint and draw a house", "Paint something"):
            with self.subTest(phrase=phrase):
                d = classify_escalation(phrase, mode="deskforge", cloud_enabled=True, has_api_key=True)
                self.assertTrue(d.should_escalate)
                self.assertEqual(d.category, "paint_art")
                self.assertEqual(d.reasoning_effort, "high")
                self.assertEqual(d.max_steps, 20)
                self.assertIn("drag!x1,y1,x2,y2", d.goal_prompt_override)
                self.assertIn('open!"Paint"', d.goal_prompt_override)

        # App-management commands targeting Paint must NOT escalate as paint_art.
        for launch in ("Open Paint", "Open Windows Paint", "Switch to Paint", "Close MS Paint", "Minimize Paint"):
            with self.subTest(launch=launch):
                d = classify_escalation(launch, mode="deskforge", cloud_enabled=True, has_api_key=True)
                self.assertFalse(d.should_escalate, f"Expected no escalation for {launch!r}, got {d}")
                self.assertEqual(d.category, "none")

        # Non-art words containing "draw" must not falsely escalate as paint_art.
        for non_art in ("Open the drawer", "Withdraw $50", "Download this file"):
            with self.subTest(non_art=non_art):
                d = classify_escalation(non_art, mode="deskforge", cloud_enabled=True, has_api_key=True)
                self.assertNotEqual(d.category, "paint_art")

    def test_complex_cua_and_simple_stay_local(self):
        d_complex = classify_escalation(
            "Open Brave, then search YouTube for jazz and scroll down to the third video",
            mode="local_cua",
            cloud_enabled=True,
            has_api_key=True,
        )
        self.assertTrue(d_complex.should_escalate)
        self.assertEqual(d_complex.category, "complex_cua")
        self.assertEqual(d_complex.max_steps, 20)

        for open_ended in (
            "Summarize this webpage for me",
            "Draft a professional email",
            "Write a short summary",
            "Compose a polite reply",
            "Create a quick outline",
        ):
            with self.subTest(open_ended=open_ended):
                d_open = classify_escalation(
                    open_ended,
                    mode="deskforge",
                    cloud_enabled=True,
                    has_api_key=True,
                )
                self.assertTrue(d_open.should_escalate, f"Expected escalation for {open_ended!r}")
                self.assertEqual(d_open.category, "complex_cua")

        for simple in ("Open Brave", "Scroll down", "Click Settings", "Refresh the page"):
            with self.subTest(simple=simple):
                d = classify_escalation(simple, mode="deskforge", cloud_enabled=True, has_api_key=True)
                self.assertFalse(d.should_escalate)

    def test_model_env_resolution_order(self):
        with patch.dict(os.environ, {"MISTRAL_ESCALATE_MODEL": "custom-escalate", "MISTRAL_CUA_MODEL": "custom-cua"}, clear=False):
            d = classify_escalation("Introduce yourself", mode="deskforge", cloud_enabled=True, has_api_key=True)
            self.assertEqual(d.target_model, "custom-escalate")
        with patch.dict(os.environ, {"MISTRAL_ESCALATE_MODEL": "", "MISTRAL_CUA_MODEL": "custom-cua"}, clear=False):
            d = classify_escalation("Introduce yourself", mode="deskforge", cloud_enabled=True, has_api_key=True)
            self.assertEqual(d.target_model, "custom-cua")
        with patch.dict(os.environ, {"MISTRAL_ESCALATE_MODEL": "", "MISTRAL_CUA_MODEL": ""}, clear=False):
            d = classify_escalation("Introduce yourself", mode="deskforge", cloud_enabled=True, has_api_key=True)
            self.assertEqual(d.target_model, "mistral-5-flash")

    def test_stuck_fallback_decision(self):
        steps = [
            P.StepSummary(1, "«click!10,10»", "unchanged", "missed"),
            P.StepSummary(2, "«click!20,20»", "unchanged", "missed"),
            P.StepSummary(3, "«scroll!500,500,-3»", "changed", "scrolled"),
            P.StepSummary(4, "«click!30,30»", "unchanged", "missed"),
        ]
        fb = build_stuck_fallback_decision(
            "Open Settings",
            mode="deskforge",
            cloud_enabled=True,
            has_api_key=True,
            step_summaries=steps,
        )
        self.assertTrue(fb.should_escalate)
        self.assertEqual(fb.category, "stuck_fallback")
        self.assertEqual(fb.reasoning_effort, "high")
        self.assertNotIn("Step 1", fb.goal_prompt_override)
        self.assertIn("Step 2", fb.goal_prompt_override)
        self.assertIn("Step 4", fb.goal_prompt_override)

        # Already cloud mode -> never escalate cloud -> cloud.
        fb_cloud = build_stuck_fallback_decision(
            "Open Settings",
            mode="mistral_realtime",
            cloud_enabled=True,
            has_api_key=True,
            step_summaries=steps,
        )
        self.assertFalse(fb_cloud.should_escalate)


class ClarifierVerbUpgradesTests(unittest.TestCase):
    def test_intro_paint_and_compose_verbs_never_blocked_as_unclear(self):
        for cmd in (
            "Introduce yourself",
            "Paint a house",
            "Sketch a mountain",
            "Illustrate a cat",
            "Doodle something",
            "Compose an email",
            "Dictate a note",
            "Rewrite this",
            "Polish it",
            "Reply politely",
            "Draft a message",
        ):
            with self.subTest(cmd=cmd):
                self.assertIsNone(assess_command(cmd), f"Unexpected clarification for {cmd!r}")

    def test_exact_verb_prefix_supersedes_pending_clarification(self):
        pending = PendingClarification(
            clarification=Clarification("Which app?", "search for cats", ("Brave", "Chrome"), reason="ambiguous_app"),
            created_at=100.0,
        )
        for cmd in ("Introduce yourself", "Paint a house", "Compose a note", "Rewrite that"):
            with self.subTest(cmd=cmd):
                self.assertEqual(resolve_clarification(cmd, pending, now=102.0), ("superseded", cmd))


class PaintingAndDeskForgeLoopFixesTests(unittest.TestCase):
    def test_paint_aliases(self):
        self.assertEqual(_normalize_app_token("windows paint"), "paint")
        self.assertEqual(_normalize_app_token("paint app"), "paint")
        self.assertEqual(_normalize_app_token("Microsoft Paint"), "paint")

    def test_loop_detector_allows_closing_canvas_drag_shapes(self):
        det = LoopDetector(drawing_mode=True)
        strokes = [
            P.AgentAction("drag", x=200, y=300, x2=400, y2=300),
            P.AgentAction("drag", x=400, y=300, x2=400, y2=500),
            P.AgentAction("drag", x=400, y=500, x2=200, y2=500),
            P.AgentAction("drag", x=200, y=500, x2=200, y2=300),
            # Alternating repeat back across closed square corners
            P.AgentAction("drag", x=200, y=300, x2=400, y2=300),
            P.AgentAction("drag", x=400, y=300, x2=400, y2=500),
        ]
        for idx, act in enumerate(strokes, 1):
            o = _obs(step=idx, phash=f"{idx * 0x1111:016x}")
            self.assertIsNone(det.check_hard_block(act, o))
            rec = P.StepReceipt(act, "changed", pixel_delta=8.0)
            self.assertIsNone(det.record(act, o, rec))

    def test_should_verify_done_waits_for_multiple_drag_strokes(self):
        act = P.AgentAction("drag", x=200, y=200, x2=400, y2=400)
        rec = P.StepReceipt(act, "changed", pixel_delta=12.0)
        self.assertFalse(_should_verify_done("Paint a house", act, rec, None, {"drag"}, drag_count=1))
        self.assertFalse(_should_verify_done("Paint a house", act, rec, None, {"drag"}, drag_count=3))
        self.assertTrue(_should_verify_done("Paint a house", act, rec, None, {"drag"}, drag_count=4))

    def test_cua_runner_max_steps_and_turn_id_override(self):
        perc = Mock()
        perc.capture.side_effect = lambda g, **kw: _obs(goal=g, step=kw["step"])
        perc.reset.return_value = None
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        act = DesktopActuator(driver=driver, cursor_hide_settle_s=0.0)
        backend = Mock()
        backend.decide.return_value = [P.AgentAction("scroll", x=500, y=500, dy=-2)]
        res = CuaRunner(perc, act, backend, max_steps=15, streaming_dispatch=False).run(
            "Scroll through article",
            max_steps=3,
            turn_id_override="turn-custom-99",
        )
        self.assertEqual(res.status, "max_steps")
        self.assertEqual(res.steps, 3)
        self.assertEqual(res.turn_id, "turn-custom-99")

    def test_post_change_repeat_click_on_simple_goal_avoids_which_button_ask(self):
        frames = [_frame(phash=f"{i * 0x1111:016x}", delta_pct=20.0) for i in range(1, 6)]
        perc = Mock()
        perc.capture.side_effect = lambda g, **kw: P.AgentObservation(
            "t1", 1, kw["step"], 5, g, "brave.exe", "Brave", (500, 500),
            frame=frames[min(kw["step"] - 1, len(frames) - 1)], hwnd=101,
        )
        perc.reset.return_value = None
        driver = Mock()
        driver.foreground_hwnd.return_value = 101
        act = DesktopActuator(
            driver=driver,
            quick_frame_fn=lambda **kw: frames[-1],
            settle_timeout_s=0.02,
            settle_poll_s=0.01,
            cursor_hide_settle_s=0.0,
        )
        backend = Mock()
        backend.decide.side_effect = [P.parse_ril("«click!500,500»"), P.parse_ril("«click!503,502»")]
        res = CuaRunner(perc, act, backend, max_steps=5, streaming_dispatch=False, clarify_on_stuck=True).run(
            "Refresh the page"
        )
        # Note: refresh goal completes on step 1 if changed; verify with a non-refresh single click goal too.
        self.assertNotEqual(res.status, "ask")

        # For a click goal where step 1 changed and step 2 repeats before single-click exit (e.g. "Click Refresh")
        backend2 = Mock()
        backend2.decide.side_effect = [P.parse_ril("«click!500,500»"), P.parse_ril("«click!503,502»")]
        perc2 = Mock()
        perc2.capture.side_effect = lambda g, **kw: P.AgentObservation(
            "t2", 1, kw["step"], 5, g, "brave.exe", "Brave", (500, 500),
            frame=frames[min(kw["step"] - 1, len(frames) - 1)], hwnd=101,
        )
        perc2.reset.return_value = None
        # With streaming_dispatch=True and unchanged wait-free click, check direct repeat block on refresh-like goal
        res2 = CuaRunner(perc2, act, backend2, max_steps=5, streaming_dispatch=False, clarify_on_stuck=True).run(
            "Reload this tab"
        )
        self.assertEqual(res2.status, "done")


class TolerantTypeRilParsingTests(unittest.TestCase):
    def test_unescaped_inner_quotes_recovered(self):
        acts = P.parse_ril('«type!"He said "hello" to everyone"»')
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0].op, "type")
        self.assertEqual(acts[0].text, 'He said "hello" to everyone')

    def test_raw_newlines_and_trailing_chain_recovered(self):
        acts = P.parse_ril('«type!"Line 1\nHe said "hi"\nLine 3">key!return»')
        self.assertEqual([a.op for a in acts], ["type", "key"])
        self.assertEqual(acts[0].text, 'Line 1\nHe said "hi"\nLine 3')
        self.assertEqual(acts[1].keys, "return")

    def test_truncated_closing_guillemet_recovered_for_type_only(self):
        acts = P.parse_ril('«type!"Hello there, I am typing a long introduction using AakashDive')
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0].op, "type")
        self.assertEqual(acts[0].text, "Hello there, I am typing a long introduction using AakashDive")

        acts_with_quote = P.parse_ril('«type!"Hello there, finished quote"')
        self.assertEqual(len(acts_with_quote), 1)
        self.assertEqual(acts_with_quote[0].text, "Hello there, finished quote")

    def test_leading_chain_before_tolerant_type_recovered(self):
        acts = P.parse_ril('«click!@2>type!"Say "hi" right now"»')
        self.assertEqual([a.op for a in acts], ["click", "type"])
        self.assertEqual(acts[0].target_id, 2)
        self.assertEqual(acts[1].text, 'Say "hi" right now')

    def test_non_type_and_empty_type_remain_strict(self):
        for bad in ('«click!10,20', '«type!""»', '«type!"»', '«type!"', '«open!"Notepad'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    P.parse_ril(bad)


if __name__ == "__main__":
    unittest.main()
