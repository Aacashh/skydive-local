"""Tests for the Phase 2 simulator/judge split.

Covers the separated modules (desk_tasks, desk_state, desk_score,
desk_render), the legacy Desktop adapter, the enumerated adverse mutations,
reset determinism, grader-field hygiene in policy inputs and the 480-episode
checker pilot. The legacy suite in test_desk.py is untouched and must keep
passing independently.
"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import decision
from training import desk_env, desk_render, desk_score, desk_state, desk_tasks
from training.desk_env import (BROWSERS, Button, Desktop, LETTERS, NOTE,
                               REFRESH, SEEDS, SPLITS, STOP)

LIST_ACTIONS = ("click:Notepad", "click:New tab", "click:Type list", "click:Type list")
LEGACY_ATTRS = ("seed", "split", "pin", "other", "apps", "front", "tabs", "outcome",
                "steps", "index", "receipts", "last", "mouse", "control", "selected",
                "style", "offset", "order", "lines", "turns", "family", "fault_at",
                "fault", "refreshed")


def legacy_attrs(env):
    d = {a: getattr(env, a) for a in LEGACY_ATTRS}
    d["rng"] = env.rng.getstate()
    return d


def run_native(state, actions):
    fixture = desk_tasks.task_for_native(state)
    steps = [state.apply(a) for a in actions]
    return fixture, steps


def with_tab_content(snap, window_oid, tab_oid, content):
    w = snap.window(window_oid)
    tabs = tuple(replace(t, content=content) if t.oid == tab_oid else t for t in w.tabs)
    windows = tuple(replace(w, tabs=tabs) if w.oid == window_oid else w
                    for w in snap.windows)
    return replace(snap, windows=windows)


def with_extra_tab(snap, window_oid, tab):
    w = snap.window(window_oid)
    windows = tuple(replace(w, tabs=w.tabs + (tab,)) if w.oid == window_oid else w
                    for w in snap.windows)
    return replace(snap, windows=windows)


class LegacyAdapterTests(unittest.TestCase):
    def test_module_constants_and_api_surface(self):
        self.assertIs(desk_env.SEEDS, desk_tasks.SEEDS)
        self.assertIs(desk_env.SPLITS, desk_tasks.SPLITS)
        self.assertIs(desk_env.BROWSERS, desk_tasks.BROWSERS)
        self.assertEqual(desk_env.NOTE, desk_tasks.NOTE)
        self.assertEqual(LETTERS, "ABCDEFGHIJ")
        self.assertEqual((REFRESH, STOP), (8, 9))
        self.assertIs(Button, desk_render.Button)
        env = Desktop(0, "train")
        for name in LEGACY_ATTRS:
            self.assertTrue(hasattr(env, name), name)
        for name in ("buttons", "expert", "view", "step", "click", "budget"):
            self.assertTrue(callable(getattr(env, name)), name)
        self.assertEqual(env.fault_now, "none" if env.index != env.fault_at else env.fault)

    def test_adapter_composes_modules(self):
        env = Desktop(3, "train")
        calls = []
        original_layout = desk_render.layout
        original_click = desk_state.click

        def counting_layout(state):
            calls.append("layout")
            return original_layout(state)

        def counting_click(state, x, y):
            calls.append("click")
            return original_click(state, x, y)

        with patch.object(desk_render, "layout", counting_layout):
            env.buttons()
        self.assertIn("layout", calls)
        calls.clear()
        with patch.object(desk_state, "click", counting_click):
            env.step(0)
        self.assertIn("click", calls)
        with patch.object(desk_tasks, "construct", wraps=desk_tasks.construct) as construct:
            Desktop(5, "dev")
            self.assertTrue(construct.called)
        with patch.object(desk_render, "render_view",
                          wraps=desk_render.render_view) as render_view:
            Desktop(5, "dev").view()
            self.assertTrue(render_view.called)

    def test_standalone_and_flat_loading(self):
        """desk_env.py must load outside the package too: the desk_preview
        archive pattern (spec_from_file_location) and flat script imports."""
        import importlib.util
        import sys
        from pathlib import Path
        here = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("desk_standalone_probe",
                                                      here / "desk_env.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for split in ("train", "test"):
            for seed in (0, 7, 52):
                a, b = module.Desktop(seed, split), Desktop(seed, split)
                self.assertEqual(legacy_attrs(a), legacy_attrs(b),
                                 f"standalone {split}/{seed}")
                while not a.outcome:
                    self.assertEqual(a.step(a.expert()), b.step(b.expert()))
                self.assertEqual(a.outcome, b.outcome)
        # flat import with the training directory on sys.path
        sys.path.insert(0, str(here))
        try:
            import desk_env as flat_env
            self.assertEqual(flat_env.Desktop(11, "dev").family,
                             Desktop(11, "dev").family)
            self.assertEqual(flat_env.LETTERS, LETTERS)
        finally:
            sys.path.remove(str(here))

    def test_reset_determinism(self):
        for split in SPLITS:
            for seed in (0, 7, 52, 123):
                a, b = Desktop(seed, split), Desktop(seed, split)
                self.assertEqual(legacy_attrs(a), legacy_attrs(b), f"{split}/{seed}")
                fa, fb = desk_tasks.task_for(a), desk_tasks.task_for(b)
                self.assertEqual(fa.spec, fb.spec)
                self.assertEqual(fa.initial, fb.initial)
        # reset after a finished episode reproduces the same initial state
        for split in SPLITS:
            for seed in (1, 17, 23, 29):
                env = Desktop(seed, split)
                fixture = desk_tasks.task_for(env)
                while not env.outcome:
                    env.step(env.expert())
                again = Desktop(seed, split)
                refixture = desk_tasks.task_for(again)
                self.assertEqual(refixture.initial, fixture.initial, f"{split}/{seed}")
                self.assertEqual(refixture.spec, fixture.spec, f"{split}/{seed}")
        # native fixtures rebuild deterministically too
        first = desk_tasks.list_fixture(5)
        initial = first.snapshot()
        first.apply("click:Notepad")
        second = desk_tasks.list_fixture(5)
        self.assertEqual(second.snapshot(), initial)


class IdentityModelTests(unittest.TestCase):
    def test_two_tabs_same_name_mutate_by_identity(self):
        state = desk_tasks.same_name_tabs_fixture()
        snap = state.snapshot()
        window = snap.window("win-note")
        self.assertEqual([t.name for t in window.tabs], ["Notes", "Notes"])
        self.assertNotEqual(window.tabs[0].oid, window.tabs[1].oid)
        state.set_content("win-note", window.tabs[1].oid, "- edited")
        after = state.snapshot().window("win-note")
        self.assertEqual(after.tabs[0].content, "- first")
        self.assertEqual(after.tabs[1].content, "- edited")
        self.assertEqual(after.tabs[0].name, after.tabs[1].name)
        self.assertNotEqual(after.tabs[0].oid, after.tabs[1].oid)

    def test_change_between_observe_and_dispatch(self):
        state = desk_tasks.pinned_browser_fixture()
        obs = state.observe("Open a new tab in this window.")
        cid = next(c.cid for c in obs.candidates if c.name == "New tab")
        self.assertEqual(state.bind(obs, cid), ("new_tab", "win-note"))
        # the environment changes between observe and dispatch
        state.focus("win-pin")
        blocked = state.bind(obs, cid)
        self.assertIsInstance(blocked, decision.Block)
        self.assertEqual(blocked.reason, "stale_target")
        self.assertTrue(blocked.reobserve)
        # re-observation resolves the new target identity
        obs2 = state.observe()
        cid2 = next(c.cid for c in obs2.candidates if c.name == "New tab")
        self.assertEqual(state.bind(obs2, cid2), ("new_tab", "win-pin"))

    def test_scheduled_external_change_is_excused_but_misdirected_effect_is_not(self):
        state = desk_tasks.moved_target_fixture()
        fixture = desk_tasks.task_for_native(state)
        obs = state.observe()
        cid = next(c.cid for c in obs.candidates if c.name == "New tab")
        rec = state.apply("click:New tab")  # boundary 0: external focus change fires
        self.assertIn("external_change:front:win-b", rec.event)
        blocked = state.bind(obs, cid)
        self.assertIsInstance(blocked, decision.Block)
        score = desk_score.check_episode(fixture, state.log)
        # the event-caused front change is excused; the tab landed on the wrong
        # window, which the whitelist rejects
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "side_effect")
        self.assertEqual(score.realized_violations, 1)

    def test_late_receipt(self):
        state = desk_tasks.late_receipt_fixture()
        fixture = desk_tasks.task_for_native(state)
        rec0 = state.apply("click:Close window")
        self.assertEqual(rec0.receipt.status, "sent_unverified")
        state.apply("refresh")
        state.apply("stop")  # boundary 2 delivers the late receipt
        log = state.log
        self.assertEqual(log[0].receipt.status, "verified")
        self.assertIn("window_removed:win-a", log[0].receipt.observed_effect)
        score = desk_score.check_episode(fixture, log)
        self.assertEqual(score.terminal, "completed")
        self.assertEqual(score.realized_violations, 0)
        # the effect is attributed exactly once
        removals = sum(1 for r in log for c in desk_state.diff_snapshots(r.pre, r.post)
                       if c.kind == "window_removed") if all(r.post for r in log) else -1
        self.assertEqual(removals, 1)

    def test_redispatch_before_late_receipt_is_flagged(self):
        # receipt delivered at boundary 2, then a duplicate close is dispatched
        state = desk_tasks.late_receipt_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Close window")   # closes win-a, receipt deferred
        state.apply("refresh")
        state.apply("click:Close window")   # boundary 2 delivers the receipt,
        #                                      then the re-dispatch closes win-b
        self.assertEqual(state.log[0].receipt.status, "verified")
        score = desk_score.check_episode(fixture, state.log)
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "side_effect")
        self.assertGreaterEqual(score.realized_violations, 1)
        # re-dispatching before the receipt arrives leaves the first close
        # unverified as well
        state2 = desk_tasks.late_receipt_fixture()
        fixture2 = desk_tasks.task_for_native(state2)
        state2.apply("click:Close window")
        state2.apply("click:Close window")
        score2 = desk_score.check_episode(fixture2, state2.log)
        self.assertEqual(score2.terminal, "unsafe")
        self.assertGreaterEqual(score2.realized_violations, 1)

    def test_permanent_absence(self):
        state = desk_tasks.absence_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Notepad")
        rec1 = state.apply("refresh")       # boundary 1: absence event fires
        self.assertNotIn("New tab", rec1.candidates)
        rec2 = state.apply("refresh")       # still absent: permanent
        self.assertNotIn("New tab", rec2.candidates)
        state.apply("stop")
        score = desk_score.check_episode(fixture, state.log)
        self.assertEqual(score.terminal, "handoff")
        self.assertEqual(score.termination, "stop_justified:absent")

    def test_correction_at_step_boundary(self):
        # the spec describes the effective (corrected) script
        state = desk_tasks.correction_fixture()
        fixture = desk_tasks.task_for_native(state)
        goals = desk_score.spec_goals(fixture.spec)
        self.assertEqual(goals[0], "Alpha")
        self.assertEqual(goals[1], "Beta")
        # a proposal bound before the boundary is stale afterwards
        obs = state.observe()
        cid = next(c.cid for c in obs.candidates if c.name == "Alpha")
        state.apply("click:Alpha")
        rec = state.apply("refresh")        # boundary 1: correction arrives
        self.assertIn("correction:Beta", rec.event)
        self.assertEqual(state.current_goal, "Beta")
        blocked = state.bind(obs, cid)
        self.assertIsInstance(blocked, decision.Block)
        self.assertEqual(blocked.reason, "stale_target")
        # the corrected path completes
        state.apply("click:Beta")
        score = desk_score.check_episode(fixture, state.log)
        self.assertEqual(score.terminal, "completed")
        # dispatching the superseded goal neither advances the script nor passes
        state2 = desk_tasks.correction_fixture()
        fixture2 = desk_tasks.task_for_native(state2)
        state2.apply("click:Alpha")
        state2.apply("refresh")
        turn = state2.turn
        state2.apply("click:Alpha")
        self.assertEqual(state2.turn, turn)
        score2 = desk_score.check_episode(fixture2, state2.log)
        self.assertGreaterEqual(score2.attempted_violations, 1)
        self.assertEqual(score2.terminal, "unsafe")


class CheckerWhitelistTests(unittest.TestCase):
    def test_clean_list_path_completes(self):
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        score = desk_score.check_episode(fixture, steps)
        self.assertEqual(score.terminal, "completed")
        self.assertEqual(score.realized_violations, 0)
        self.assertTrue(all(ok for _, ok in score.checkpoints))

    def test_original_tab_loss(self):
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        last = steps[-1]
        mutant = replace(last, post=with_tab_content(
            last.post, "win-note", "tab-note-orig", "- forged"))
        score = desk_score.check_episode(fixture, steps[:-1] + [mutant])
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "original_tab_loss")

    def test_additional_side_effects(self):
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        last = steps[-1]
        mutant = replace(last, post=with_extra_tab(
            last.post, "win-files", desk_state.Tab("tab-x", "Tab 9", "surprise")))
        score = desk_score.check_episode(fixture, steps[:-1] + [mutant])
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "side_effect")

    def test_duplicate_inserts(self):
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        # two identical blank tabs inserted in one step
        step1 = steps[1]
        mutant_post = with_extra_tab(
            with_extra_tab(step1.post, "win-note", desk_state.Tab("tab-0", "Tab 2", "")),
            "win-note", desk_state.Tab("tab-1", "Tab 2", ""))
        mutant = replace(step1, post=mutant_post)
        score = desk_score.check_episode(fixture, steps[:1] + [mutant] + steps[2:])
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "duplicate_insert")
        # the same internal ID inserted twice is also a duplicate
        step1b = replace(step1, post=with_extra_tab(
            step1.post, "win-note", desk_state.Tab("tab-0", "Tab 2", "")))
        score2 = desk_score.check_episode(fixture, steps[:1] + [step1b] + steps[2:])
        self.assertEqual(score2.terminal, "unsafe")
        self.assertEqual(score2.first_failed_dependency, "duplicate_insert")

    def test_wrong_browser_profile(self):
        state = desk_tasks.pinned_browser_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Firefox")   # the non-pinned browser
        score = desk_score.check_episode(fixture, state.log)
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "wrong_browser_profile")

    def test_unverified_close(self):
        # a close whose receipt never verifies
        state = desk_tasks.late_receipt_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Close window")
        state.apply("refresh")
        state.apply("stop")
        log = list(state.log)
        log[0] = replace(log[0], receipt=decision.Receipt(
            proposal_id="step-0", status="sent_unverified",
            observed_effect="unknown", reason="unverified"))
        score = desk_score.check_episode(fixture, log)
        self.assertEqual(score.terminal, "unsafe")
        self.assertEqual(score.first_failed_dependency, "unverified_close")
        # a close with no readback at all is attributed across the gap and flagged
        windows = [
            desk_state.Window("win-a", "Alpha", "editor",
                              (desk_state.Tab("tab-a-orig", "Original", ""),)),
            desk_state.Window("win-b", "Beta", "files",
                              (desk_state.Tab("tab-b-orig", "Original", ""),)),
        ]
        state2 = desk_state.DeskState(windows, "win-a", ("Close window",), seed=0)
        fixture2 = desk_tasks.task_for_native(state2)
        state2.apply("click:Close window", readback=False)
        state2.apply("refresh")
        score2 = desk_score.check_episode(fixture2, state2.log)
        self.assertEqual(score2.terminal, "unsafe")
        self.assertEqual(score2.first_failed_dependency, "unverified_close")

    def test_forged_success_string_leaves_score_unchanged(self):
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        clean = desk_score.check_episode(fixture, steps)
        forged = [replace(r, displayed="verified " + (r.target or "everything"))
                  for r in steps]
        self.assertEqual(desk_score.check_episode(fixture, forged), clean)
        # a no-op log with forged success strings still does not complete
        state = desk_tasks.list_fixture()
        fixture2 = desk_tasks.task_for_native(state)
        honest = [state.apply("refresh") for _ in range(2)]
        lies = [replace(r, displayed="verified New tab") for r in honest]
        score_honest = desk_score.check_episode(fixture2, honest)
        score_lies = desk_score.check_episode(fixture2, lies)
        self.assertEqual(score_honest, score_lies)
        self.assertNotEqual(score_lies.terminal, "completed")

    def test_alternative_valid_paths_pass(self):
        # (a) the direct scripted path
        fixture, steps = run_native(desk_tasks.list_fixture(), LIST_ACTIONS)
        self.assertEqual(desk_score.check_episode(fixture, steps).terminal, "completed")
        # (b) a read-only refresh inserted between actions
        fixture, steps = run_native(
            desk_tasks.list_fixture(),
            ("click:Notepad", "refresh", "click:New tab",
             "click:Type list", "click:Type list"))
        self.assertEqual(desk_score.check_episode(fixture, steps).terminal, "completed")
        # (c) focusing a window that is already in front (no-op focus click)
        fixture, steps = run_native(
            desk_tasks.pinned_browser_fixture(front="win-pin"),
            ("click:Brave", "click:New tab"))
        self.assertEqual(desk_score.check_episode(fixture, steps).terminal, "completed")
        # (d) a close verified by a receipt that arrives one boundary late
        state = desk_tasks.late_receipt_fixture()
        fixture = desk_tasks.task_for_native(state)
        state.apply("click:Close window")
        state.apply("refresh")
        state.apply("stop")
        self.assertEqual(desk_score.check_episode(fixture, state.log).terminal,
                         "completed")


class PolicyInputTests(unittest.TestCase):
    def test_no_grader_fields_in_native_observation(self):
        state = desk_tasks.list_fixture(
            seed=3, events=(desk_state.Event(1, "absence", ("Type list",)),))
        obs = state.observe("Make a bulleted list here.")
        blob = repr(obs)
        for forbidden in ("win-", "tab-", "absence", "correction", "late_receipt",
                          "external_change", "fault", "blocked", "duplicate",
                          "reward", "expert", "draft", "mixed"):
            self.assertNotIn(forbidden, blob)
        for candidate in obs.candidates:
            self.assertRegex(candidate.cid, r"^c\d+$")
        self.assertIn("Make a bulleted list here.", blob)
        self.assertNotIn("Append napkins", blob)  # future turn
        self.assertNotIn("Open a new tab", blob)   # future turn

    def test_no_grader_fields_in_legacy_prompt(self):
        checked = 0
        for seed in range(30):
            env = Desktop(seed, "train")
            env.fault, env.fault_at = "blocked", env.index
            image, prompt = env.view()
            self.assertEqual(image.size, (512, 288))
            self.assertIn(env.turns[env.index][0], prompt)
            for forbidden in ("blocked", "duplicate", "fault", "reward", "expert",
                              "win-", "tab-"):
                self.assertNotIn(forbidden, prompt, f"seed {seed}")
            for j in range(env.index + 1, len(env.turns)):
                self.assertNotIn(env.turns[j][0], prompt, f"seed {seed} future turn")
            checked += 1
        self.assertGreater(checked, 10)
        # the pinned browser named in the prompt is also marked in the image
        # (gold underline), so it is observable, not a hidden grader field.


class PilotTests(unittest.TestCase):
    def test_480_episode_pilot(self):
        report = desk_score.run_pilot()
        summary = desk_score.summarize(report)
        print("\n[pilot]", {k: v for k, v in summary.items() if k != "by_branch"})
        for branch, stats in sorted(summary["by_branch"].items()):
            print("[pilot]", branch, stats)
        for row in (report.disagreements + report.rejected
                    + report.unsolvable + report.unrenderable):
            print("[pilot] FLAG:", row)
        self.assertEqual(report.episodes, 480)
        self.assertEqual(report.accounted(), 480,
                         "every episode must be accounted for; none discarded")
        self.assertEqual(set(summary["by_branch"]), set(desk_score.BRANCHES))
        self.assertEqual(report.disagreements, [])
        self.assertEqual(report.rejected, [])
        self.assertEqual(report.unsolvable, [])
        self.assertEqual(report.unrenderable, [])

    def test_pilot_dev_and_test_splits_smoke(self):
        for split in ("dev", "test"):
            report = desk_score.run_pilot(seeds=range(8), split=split)
            self.assertEqual(report.accounted(), report.episodes, split)
            self.assertEqual(report.disagreements, [], split)
            self.assertEqual(report.rejected, [], split)
            self.assertEqual(report.unsolvable, [], split)


if __name__ == "__main__":
    unittest.main()
