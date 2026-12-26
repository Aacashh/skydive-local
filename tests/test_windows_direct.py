import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from app import decision_router as R
from app import windows_direct as d
from app import windows_observer as O
from decision import Block, BoundStep
from app.native_plan import Goal


def snap(turn=0, epoch=0, revision=1, state_version=1, target_tag="tag-a",
         foreground_tag="fg-a", focused=True):
    """A duck-typed read-only snapshot; no OS calls."""
    return SimpleNamespace(hwnd=7, turn=turn, epoch=epoch, revision=revision,
                           state_version=state_version, target_tag=target_tag,
                           foreground_tag=foreground_tag, scope_tag="scope",
                           document_tag="doc", focused=focused, bounds=(0,0,640,480))


def bound_step(op="append", turn=0, epoch=0, state_version=1, target_tag="tag-a"):
    observation = R.observe(turn, epoch, snap(turn=turn, epoch=epoch,
                                             state_version=state_version,
                                             target_tag=target_tag))
    goal = Goal("Windows", "t", (op, "x", 7, (981, "w")))
    proposal = R.suggest(observation, {(op, target_tag)}, pending=[(goal, target_tag)])
    verdict = R.validate(proposal, snap(turn=turn, epoch=epoch, revision=2,
                                        state_version=state_version,
                                        target_tag=target_tag),
                         R.permit_for(proposal))
    assert isinstance(verdict, BoundStep), verdict
    return verdict


class DirectTests(unittest.TestCase):
    def test_single_navigation_commands_skip_visual_planner(self):
        target = (7, (981, "YouTube - Brave"))
        for text, expected in [("Scroll down.", ("scroll", "down")),
                               ("please scroll up", ("scroll", "up")),
                               ("scroll down a little", ("scroll", "down a little")),
                               ("scroll the page down a lot", ("scroll", "down a lot")),
                               ("go to home", ("press", "alt home"))]:
            with patch.object(d, "identity", return_value=target[1]), \
                 patch.object(d, "foreground", return_value=7), \
                 patch.object(d, "executable", return_value="brave.exe"), \
                 patch.object(d, "run_routed", return_value=(None, ())) as route:
                self.assertIsNotNone(d.run_window_command(text, target, threading.Event()))
                route.assert_called_once()
                self.assertEqual(route.call_args.args[0][0].payload[:2], expected)

    def test_run_direct_scroll_uses_eased_ticks_and_shorts_key(self):
        stop = threading.Event()
        mouse = Mock()
        mouse.bound = (1234, "YouTube - Brave", (0, 0, 1000, 800))
        mouse.last = (500, 400)
        with patch.object(d, "identity", return_value=(1234, "YouTube - Brave", (0, 0, 1000, 800))), \
             patch.object(d, "executable", return_value="brave.exe"), \
             patch.object(d, "foreground", return_value=5), \
             patch.object(d, "is_minimized", return_value=False), \
             patch.object(d, "Mouse", return_value=mouse), \
             patch.object(d, "emit") as emit:
            d.run_direct(Goal("Windows", "scroll", ("scroll", "down", 5, (1234, "YouTube - Brave"))), stop, require_focus=True)
            self.assertEqual(emit.call_count, 7)
            total = 0
            for call in emit.call_args_list:
                raw_data = call.args[0].data.mouse.data
                signed = raw_data - (1 << 32) if raw_data >= (1 << 31) else raw_data
                total += signed
            self.assertEqual(total, -8 * 120)

        mouse.bound = (1234, "YouTube Shorts - Brave", (0, 0, 1000, 800))
        with patch.object(d, "identity", return_value=(1234, "YouTube Shorts - Brave", (0, 0, 1000, 800))), \
             patch.object(d, "executable", return_value="brave.exe"), \
             patch.object(d, "foreground", return_value=5), \
             patch.object(d, "is_minimized", return_value=False), \
             patch.object(d, "Mouse", return_value=mouse), \
             patch.object(d, "emit") as emit:
            d.run_direct(Goal("Windows", "scroll", ("scroll", "down", 5, (1234, "YouTube Shorts - Brave"))), stop, require_focus=True)
            emit.assert_called_once()
            # Two keyboard events (key down + key up) for Down arrow (VK 40)
            self.assertEqual([ev.data.key.key for ev in emit.call_args.args], [40, 40])

    def test_chords(self):
        self.assertEqual(d.chord("Control plus A"), (17,65))
        for name in ("ctrl+e","control e","unknown","shift shift c"):
            with self.assertRaises(ValueError):
                d.chord(name)

    @patch("app.windows_direct.identity", return_value=(1234,"Example",(0,0,1,1)))
    def test_binding(self, identity):
        target = 5,(1234,"Example")
        self.assertEqual(d.direct_plan("Type Hello.",target)[0].payload[1],"Hello.")
        self.assertIsNone(d.direct_plan("Calculate 7 times 4",target))
        with self.assertRaises(ValueError):
            d.direct_plan("Click File")
        with self.assertRaises(ValueError):
            d.direct_plan("Press Enter",(5,(1234,"Different")))

    def test_stop_before_launch(self):
        stop = threading.Event()
        stop.set()
        with patch("app.windows_direct.os.startfile") as launch:
            with self.assertRaises(RuntimeError):
                d.run_direct(d.Goal("Windows","test",("open","test")),stop)
            launch.assert_not_called()

    def test_hwnd_pid_falls_back_to_safe_identity_for_shell_windows(self):
        with patch.object(d, "identity", side_effect=RuntimeError("empty title")), \
             patch.object(d, "safe_identity", return_value=(4242, "", (0, 0, 1920, 1080), "Shell_TrayWnd")):
            self.assertEqual(d._hwnd_pid(77), 4242)

    def test_unrecognized_open_app_falls_through_to_cua(self):
        stop = threading.Event()
        with patch.object(d, "focus_or_launch_app", side_effect=ValueError("No confident installed app match.")):
            self.assertIsNone(d.run_window_command("Open NonexistentWidgetXYZ", None, stop))


class RouterBoundaryTests(unittest.TestCase):
    """The five-function proposal boundary, rules-only, with no host input."""

    def test_goals_become_versioned_proposals(self):
        observation = R.observe(3, 2, snap(turn=3, epoch=2, state_version=9))
        goals = (Goal("Windows","Append",("append","- x",7,(981,"w"))),)
        proposals = d.goals_to_proposals(goals, observation, "tag-a")
        self.assertEqual(len(proposals), 1)
        p = proposals[0]
        self.assertEqual((p.turn, p.epoch, p.observed_version), (3, 2, 9))
        self.assertEqual((p.op, p.cid, p.reason), ("append", "tag-a", "ok"))
        self.assertTrue(p.proposal_id)
        # The proposal carries no literal titles or payload values.
        self.assertNotIn("Untitled", repr(p))
        self.assertNotIn("- x", repr(p))
        # A matching permit validates against a fresh snapshot of the same state.
        verdict = R.validate(p, snap(turn=3, epoch=2, revision=5, state_version=9),
                             R.permit_for(p))
        self.assertIsInstance(verdict, BoundStep)
        self.assertEqual(verdict.bound_version, 5)
        # Any other permit blocks this exact proposal.
        blocked = R.validate(p, snap(turn=3, epoch=2, revision=5, state_version=9),
                             "forged-permit")
        self.assertIsInstance(blocked, Block)
        self.assertEqual(blocked.reason, "blocked")

    def test_old_epoch_completion_after_resume(self):
        # Proposed at turn 1 / epoch 0; the user resumed (turn 2 / epoch 1)
        # before the late worker tried to validate. Same target, same state.
        observation = R.observe(1, 0, snap(turn=1, epoch=0, state_version=4))
        goal = Goal("Windows","Append",("append","- x",7,(981,"w")))
        proposal = R.suggest(observation, {("append","tag-a")}, pending=[(goal,"tag-a")])
        fresh = snap(turn=2, epoch=1, revision=9, state_version=4)
        verdict = R.validate(proposal, fresh, R.permit_for(proposal))
        self.assertIsInstance(verdict, Block)
        self.assertEqual(verdict.reason, "stale_target")
        self.assertTrue(verdict.reobserve)
        # A late worker cannot dispatch after resume either: stop blocks it.
        step = bound_step(turn=1, epoch=0)
        stop = threading.Event()
        stop.set()
        sent = Mock()
        record = R.dispatch_once(step, stop, sent)
        self.assertEqual(record.status, "blocked")
        self.assertEqual(record.reason, "cancelled")
        sent.assert_not_called()

    def test_identical_window_names_do_not_rebind(self):
        # Two windows share one title; their opaque tags differ by handle.
        observation = R.observe(0, 0, snap(target_tag="tag-a"))
        goal = Goal("Windows","Append",("append","- x",7,(981,"Same Title")))
        proposal = R.suggest(observation, {("append","tag-a")}, pending=[(goal,"tag-a")])
        # Fresh snapshot of the OTHER window with the identical name.
        verdict = R.validate(proposal, snap(revision=2, target_tag="tag-b"),
                             R.permit_for(proposal))
        self.assertIsInstance(verdict, Block)
        self.assertEqual(verdict.reason, "target_changed")
        self.assertFalse(verdict.reobserve)  # a new decision is required

    def test_stale_state_triggers_readonly_reobservation(self):
        observation = R.observe(0, 0, snap(state_version=1))
        goal = Goal("Windows","Append",("append","- x",7,(981,"w")))
        proposal = R.suggest(observation, {("append","tag-a")}, pending=[(goal,"tag-a")])
        # The target is unchanged but its observed state moved on.
        stale = R.validate(proposal, snap(revision=2, state_version=2),
                           R.permit_for(proposal))
        self.assertIsInstance(stale, Block)
        self.assertEqual(stale.reason, "stale_target")
        self.assertTrue(stale.reobserve)
        # Read-only reobservation plus a new decision at the fresh revision passes.
        fresh = snap(revision=3, state_version=2)
        observation2 = R.observe(0, 0, fresh)
        proposal2 = R.suggest(observation2, {("append","tag-a")}, pending=[(goal,"tag-a")])
        verdict = R.validate(proposal2, fresh, R.permit_for(proposal2))
        self.assertIsInstance(verdict, BoundStep)

    def test_sent_unverified_is_distinct_and_stops_dependent_chains(self):
        sent = Mock()
        # A content op proves dispatch only: sent_unverified, not verified.
        record = R.dispatch_once(bound_step("append"), threading.Event(), sent)
        self.assertEqual(record.status, "sent_unverified")
        self.assertNotEqual(record.status, "verified")
        sent.assert_called_once()
        # No independent readback: the receipt stays unknown and the chain stops.
        receipt = R.reconcile(record, None)
        self.assertEqual(receipt.status, "unknown")
        self.assertEqual(receipt.reason, "unverified")
        self.assertEqual(receipt.observed_effect, "unknown")
        self.assertFalse(R.chain_allows(receipt, "append"))
        self.assertFalse(R.chain_allows(receipt, "press"))
        # An independent readback that confirms the effect verifies it.
        confirmed = R.reconcile(record, "text-appended")
        self.assertEqual(confirmed.status, "verified")
        self.assertTrue(R.chain_allows(confirmed, "append"))
        # Generic key delivery proves dispatch alone.
        key_record = R.dispatch_once(bound_step("press"), threading.Event(), Mock())
        self.assertEqual(key_record.status, "sent_unverified")
        self.assertFalse(R.chain_allows(R.reconcile(key_record, None), "append"))

    def test_stop_works_with_a_hung_planner(self):
        # The planner thread never returns; stop must still inhibit dispatch.
        hung = threading.Event()
        planner = threading.Thread(target=hung.wait, daemon=True)
        planner.start()
        stop = threading.Event()
        stop.set()
        sent = Mock()
        record = R.dispatch_once(bound_step("append"), stop, sent)
        self.assertEqual(record.status, "blocked")
        self.assertEqual(record.reason, "cancelled")
        sent.assert_not_called()
        hung.set()
        planner.join(1)
        # An unsupported suggestion is never dispatched either.
        observation = R.observe(0, 0, snap())
        goal = Goal("Windows","Append",("append","- x",7,(981,"w")))
        proposal = R.suggest(observation, {("type","tag-a")}, pending=[(goal,"tag-a")])
        self.assertEqual(proposal.reason, "unsupported")
        step = BoundStep(proposal=proposal, bound_version=1, permit=R.permit_for(proposal))
        sent2 = Mock()
        record2 = R.dispatch_once(step, threading.Event(), sent2)
        self.assertEqual(record2.status, "blocked")
        sent2.assert_not_called()

    def test_focus_loss_between_keystrokes_stops_typing(self):
        stop = threading.Event()
        bound = (1234, "Untitled - Notepad")
        goal = Goal("Windows", "Type", ("type", "ab", 5, bound))
        field = Mock()
        field.IsPassword = False
        field.ControlTypeName = "EditControl"
        type(field).HasKeyboardFocus = PropertyMock(side_effect=[True, False])
        mouse = Mock()
        mouse.bound = (1234, "Untitled - Notepad", (0,0,640,480))
        with patch.object(d, "identity", return_value=(*bound,(0,0,640,480))), \
             patch.object(d, "foreground", return_value=5), \
             patch.object(d, "is_minimized", return_value=False), \
             patch.object(d, "Mouse", return_value=mouse), \
             patch.object(d.u, "GetFocusedControl", return_value=field), \
             patch.object(d, "emit") as emit:
            with self.assertRaisesRegex(RuntimeError, "Text focus changed"):
                d.run_direct(goal, stop, require_focus=True)
            # Only the first keystroke was emitted; the rest were inhibited.
            self.assertEqual(emit.call_count, 1)


class ObserverSnapshotTests(unittest.TestCase):
    """Fresh read-only snapshots bind handle, process instance and document."""

    def test_snapshot_binds_revision_state_and_instance(self):
        reads = patch.object(O, "identity",
                             side_effect=lambda hwnd: (981,"Untitled - Notepad",(0,0,640,480)))
        with reads, patch.object(O, "foreground", return_value=7), \
             patch.object(O, "process_instance", return_value=100.0):
            observer = O.WindowObserver()
            s1 = observer.snapshot(7, turn=1, epoch=0)
            s2 = observer.snapshot(7, turn=1, epoch=0)
            # Every snapshot is fresh; state version moves only on real change.
            self.assertEqual(s2.revision, s1.revision+1)
            self.assertEqual(s2.state_version, s1.state_version)
            self.assertEqual(s1.target_tag, s2.target_tag)
            self.assertTrue(s1.focused)
            # Identical window names on a different handle never rebind.
            s3 = observer.snapshot(8, turn=1, epoch=0)
            self.assertNotEqual(s3.target_tag, s1.target_tag)
            # Only opaque tags cross into decision records.
            observation = R.observe(1, 0, s1)
            self.assertNotIn("Notepad", repr(observation))
            # A proposal from s1 validates against the unchanged s2 state.
            goal = Goal("Windows","Append",("append","- x",7,(981,"w")))
            proposal = R.suggest(observation, {("append",s1.target_tag)},
                                 pending=[(goal, s1.target_tag)])
            self.assertIsInstance(R.validate(proposal, s2, R.permit_for(proposal)), BoundStep)
            # App process reuse: same handle, pid and title, new instance.
            with patch.object(O, "process_instance", return_value=200.0):
                s4 = observer.snapshot(7, turn=1, epoch=0)
            self.assertNotEqual(s4.target_tag, s1.target_tag)
            reused = R.validate(proposal, s4, R.permit_for(proposal))
            self.assertIsInstance(reused, Block)
            self.assertEqual(reused.reason, "target_changed")
            # Focus loss changes the observed state and blocks the old proposal.
            with patch.object(O, "foreground", return_value=9):
                s5 = observer.snapshot(7, turn=1, epoch=0)
            self.assertFalse(s5.focused)
            self.assertGreater(s5.state_version, s2.state_version)
            lost = R.validate(proposal, s5, R.permit_for(proposal))
            self.assertIsInstance(lost, Block)


class LaunchTests(unittest.TestCase):
    def test_packaged_whatsapp(self):
        with patch.object(O.psutil, "Process") as process:
            process.return_value.name.return_value = "WhatsApp.Root.exe"
            self.assertEqual(O.executable((17, "WhatsApp")), d.KNOWN_EXES["whatsapp"])

    def test_recover_new_background_window(self):
        active = [1]
        def activate(hwnd):
            active[0] = hwnd
            return True
        with patch.object(d, "foreground", side_effect=lambda:active[0]), \
             patch.object(d, "identity", side_effect=lambda h:(h,"title")), \
             patch.object(d, "executable", side_effect=lambda b:"brave.exe" if b[0]>1 else "other.exe"), \
             patch.object(d, "app_windows", side_effect=[{2},{2,3}]), \
             patch.object(d, "activate", side_effect=activate), \
             patch.object(d, "is_minimized", return_value=False), patch.object(d,"run_direct"):
            goal = Goal("Windows","Open Brave",("open","id","Brave"))
            self.assertEqual(d.run_sequence([goal],threading.Event(),Mock()),(3,(3,"title")))

    def test_no_retarget_on_ambiguity_or_user_switch(self):
        goal = Goal("Windows","Open Brave",("open","id","Brave"))
        for active, windows in [(1,{2,3}), (4,{2})]:
            with self.subTest(active=active), patch.object(d,"run_direct"), \
                 patch.object(d,"foreground",side_effect=[1,active]), \
                 patch.object(d,"app_binding",return_value=None), \
                 patch.object(d,"app_windows",side_effect=[set(),windows]), \
                 patch.object(d.time,"monotonic",side_effect=[0,1,1]), \
                 patch.object(d,"activate") as activate:
                d.launch_verified(goal,"brave.exe",threading.Event(),lambda poll,*_:poll())
                activate.assert_not_called()


if __name__=="__main__":
    unittest.main()
