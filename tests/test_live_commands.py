"""Replay final transcripts through the Live and Windows boundaries without host input."""
import unittest
from threading import Event
from unittest.mock import Mock, patch

from app.conversation import Session, Speech, Utterances
from tests.test_contextual import FakeObserver
from tests.test_grounded_live import control
from app import live_plan
from app import live_youtube
from app import windows_direct as direct


class Commands(unittest.TestCase):
    def test_pause_video_once_and_resume(self):
        button = control(5, "Button", "Pause (k)")
        self.youtube_view([button])
        self.url.Value = "https://www.youtube.com/watch?v=AbC_1234567"
        invoke = Mock()
        button.GetPattern = lambda _: invoke
        invoke.Invoke.side_effect = lambda **kw: setattr(button, "Name",
            "Play (k)" if button.Name == "Pause (k)" else "Pause (k)")
        with patch.object(direct, "WindowObserver", return_value=FakeObserver()):
            for phrase in ("Pause the video.", "Please pause YouTube"):
                self.assertIsNotNone(direct.run_window_command(phrase, self.target, self.stop))
            invoke.Invoke.assert_called_once()
            self.assertEqual(button.Name, "Play (k)")
            self.execute(self.plan("Resume the video"))
            self.assertEqual(button.Name, "Pause (k)")
            self.assertEqual(invoke.Invoke.call_count, 2)
        self.keys.assert_not_called()
        self.send.assert_not_called()

    def test_browser_and_app_shortcuts(self):
        with patch.object(direct, "WindowObserver", return_value=FakeObserver()):
            for phrase, keys in [("Go back", "alt+left"), ("go forward", "alt+right"),
                                 ("next tab", "ctrl+tab"), ("previous tab", "ctrl+shift+tab"),
                                 ("focus the address bar", "ctrl+l"), ("select all", "ctrl+a"),
                                 ("undo", "ctrl+z"), ("press escape", "escape")]:
                self.send.reset_mock()
                self.assertIsNotNone(direct.run_window_command(phrase, self.target, self.stop), phrase)
                self.send.assert_called_once()
                self.assertEqual(self.send.call_args.args[0].payload, ("press", keys, *self.target))
                direct.chord(keys)
            self.exe = "notepad.exe"
            self.send.reset_mock()
            self.assertIsNone(direct.run_window_command("Go back", self.target, self.stop))
            self.send.assert_not_called()

    def setUp(self):
        self.stop = Event()
        self.target = (7, (42, "Home - Brave"))
        self.exe = "brave.exe"
        self.speech = Speech(1, None)
        self.root = self.enterContext(patch.object(direct.u, "ControlFromHandle"))
        self.root.return_value = control(0, "Window")
        for mod in (live_plan, direct, direct.interface, live_youtube):
            self.enterContext(patch.object(mod, "foreground", return_value=7))
        for mod in (live_plan, direct):
            self.enterContext(patch.object(mod, "identity", side_effect=lambda _: self.target[1]))
            self.enterContext(patch.object(mod, "executable", side_effect=lambda _: self.exe))
        self.enterContext(patch.object(direct, "Mouse"))
        self.enterContext(patch.object(live_youtube, "identity", side_effect=lambda _: self.target[1]))
        self.enterContext(patch.object(live_youtube, "Mouse", return_value=Mock(last=(1,1))))
        self.enterContext(patch.object(direct, "installed_apps", return_value=[]))
        self.send = self.enterContext(patch.object(direct, "run_direct"))
        self.browser_visit = direct.browser_visit

    def plan(self, raw):
        text = Utterances().accept(raw, self.target, self.speech, 2)
        command = Session().resolve(text, self.speech, 2).command
        self.assertTrue(command, raw)
        goals = live_plan.route(command, self.target, self.speech,
                               FakeObserver().snapshot(), self.stop, None)
        return goals or direct.contextual_plan(command, self.target, "", set())

    def execute(self, goals):
        return direct.run_routed(goals, self.stop, Mock(), observer=FakeObserver())

    def whatsapp(self, *rows):
        self.exe = "whatsapp.exe"
        self.target = (7, (42, "WhatsApp"))
        self.root.return_value = control(0, "Window", children=[
            control(1, "List", "Chats", [control(i, "ListItem", name)
                                         for i, name in enumerate(rows, 2)])])

    def test_cua_single_window_requests(self):
        with patch.object(direct, "WindowObserver", return_value=FakeObserver()), \
             patch.object(direct, "restore_window", return_value=True) as show, \
             patch.object(direct, "is_minimized", return_value=True):
            run = lambda text: direct.run_window_command(text, self.target, self.stop)
            self.assertIn("unverified", run("Please refresh the current page."))
            self.send.assert_called_once()
            self.assertEqual(self.send.call_args.args[0].payload, ("press", "ctrl+r", *self.target))
            self.assertIn("minimized", run("Can you minimize this window?"))
            show.assert_called_once_with(7, 6)
            self.assertIsNone(run("Refresh and then open a new tab"))
            self.assertIsNone(run("Minimize this window then open Notepad"))
            with patch.object(direct, "find_app_windows", return_value=[]):
                self.assertIsNone(run("Minimize WhatsApp"))
            self.assertEqual(show.call_count, 1)

    def test_voice_mode_activates_target_behind_own_panel(self):
        import os
        from app.windows_focus import WindowSummary
        fore = [999]  # our own panel initially in front

        def fake_id(hwnd):
            if hwnd == 999:
                return (os.getpid(), "AakashDive")
            return self.target[1]

        def fake_focus(hwnd, stop):
            fore[0] = hwnd
            return True

        with patch.object(direct, "foreground", side_effect=lambda: fore[0]), \
             patch.object(direct, "identity", side_effect=fake_id), \
             patch.object(direct, "focus_window", side_effect=fake_focus) as focus, \
             patch.object(direct, "WindowObserver", return_value=FakeObserver()), \
             patch.object(direct, "restore_window", return_value=True) as show, \
             patch.object(direct, "is_minimized", return_value=True):
            result = direct.run_window_command("minimize this window", self.target, self.stop, typed=False)
            self.assertEqual(result, "Window minimized.")
            focus.assert_called_once_with(7, self.stop)
            show.assert_called_once_with(7, 6)

    def test_named_minimize_close_open_and_graceful_fallthrough(self):
        from app.windows_focus import WindowSummary
        chatgpt = WindowSummary(hwnd=55, exe="chatgpt.exe", title="ChatGPT", state="visible")
        notepad = WindowSummary(hwnd=66, exe="notepad.exe", title="Untitled - Notepad", state="visible")

        with patch.object(direct, "find_app_windows", return_value=[chatgpt]), \
             patch.object(direct, "restore_window", return_value=True) as show, \
             patch.object(direct, "is_minimized", return_value=True):
            res = direct.run_window_command("Minimize ChatGPT", self.target, self.stop)
            self.assertIn("ChatGPT", res)
            show.assert_called_once_with(55, 6)

        # Unmatched named app & bulk minimize fall through cleanly (None).
        with patch.object(direct, "find_app_windows", return_value=[]):
            self.assertIsNone(direct.run_window_command("Minimize ChatGPT", self.target, self.stop))
        self.assertIsNone(direct.run_window_command("Minimize every single window", self.target, self.stop))

        # Open YouTube when no browser is focused and none can be focused -> fall through (None).
        self.exe = "notepad.exe"
        self.target = (11, (99, "Notes - Notepad"))
        with patch.object(direct, "find_app_windows", return_value=[]):
            self.assertIsNone(direct.run_window_command("Open YouTube", self.target, self.stop))

        # Close named app sends WM_CLOSE.
        with patch.object(direct, "find_app_windows", return_value=[notepad]), \
             patch.object(direct, "post_message", return_value=True) as post, \
             patch.object(direct, "is_window", return_value=False):
            res = direct.run_window_command("Close Notepad", self.target, self.stop)
            self.assertIn("Closed", res)
            post.assert_called_once_with(66, 0x0010, 0, 0)

        # Fast-path Open Settings delegates to focus_or_launch_app.
        with patch.object(direct, "focus_or_launch_app", return_value=(77, "Settings", False)) as fol:
            res = direct.run_window_command("Open Settings", self.target, self.stop)
            self.assertEqual(res, "Settings focused.")
            fol.assert_called_once_with("Settings", self.stop)

        # Risky apps must NOT bypass CuaRunner/DesktopActuator's risk gate.
        with patch.object(direct, "focus_or_launch_app") as fol:
            for cmd in ("Open PowerShell", "Open Command Prompt", "Open regedit", "Open Terminal"):
                with self.subTest(cmd=cmd):
                    self.assertIsNone(direct.run_window_command(cmd, self.target, self.stop))
            fol.assert_not_called()

        # Close YouTube / bulk close must NOT WM_CLOSE a browser window.
        with patch.object(direct, "post_message") as post:
            for cmd in ("Close YouTube", "Close all tabs", "Close chat"):
                with self.subTest(cmd=cmd):
                    self.assertIsNone(direct.run_window_command(cmd, self.target, self.stop))
            post.assert_not_called()

    def test_cua_browser_commands(self):
        self.youtube_view()
        self.enterContext(patch.object(direct, "WindowObserver", return_value=FakeObserver()))
        run = lambda text: direct.run_window_command(text, self.target, self.stop)
        self.assertIn("Brave", run("Open Brave browser"))
        self.assertIn("YouTube", run("Go to YouTube."))
        self.assertIn("YouTube", run("In Brave browser, go to YouTube"))
        self.assertIn("results", run("Go to YouTube and search Drake on the already open tab"))
        self.value.SetValue.assert_called_once_with("Drake")
        self.keys.assert_called_once()
        self.send.assert_not_called()
        self.visit.assert_not_called()
        self.assertIsNone(run("search"))
        self.assertIsNone(run("Type Go to YouTube"))
        self.assertIsNone(run("Type search for a Drake video and play it."))
        self.url.Value = "https://example.org/"
        self.assertIsNone(run("Go to YouTube and search Drake on the already open tab"))
        self.visit.assert_not_called()

    def test_cua_navigates_once(self):
        self.youtube_view()
        self.enterContext(patch.object(direct, "WindowObserver", return_value=FakeObserver()))
        self.url.Value = "https://example.org/"
        self.visit.side_effect = lambda *_: setattr(self.url, "Value", "https://www.youtube.com/")
        direct.run_window_command("Go to YouTube.com", self.target, self.stop)
        self.visit.assert_called_once_with(*self.target, "https://youtube.com", self.stop)

    def test_refresh(self):
        goals = self.plan("Refresh.")
        _, receipts = self.execute(goals)
        self.assertEqual(receipts[0].status, "unknown")
        self.assertEqual(self.send.call_args.args[0].payload, ("press", "ctrl+r", *self.target))
        self.assertTrue(self.send.call_args.kwargs["require_focus"])
        self.exe = "notepad.exe"
        with self.assertRaises((ValueError, live_plan.Reply)):
            self.plan("Reload the page.")

    def test_minimize(self):
        self.whatsapp()
        goals = self.plan("Minimize WhatsApp.")
        with patch.object(direct, "restore_window", return_value=True) as show, \
             patch.object(direct, "is_minimized", return_value=True):
            window, receipts = self.execute(goals)
            show.assert_called_once_with(7, 6)
            self.assertIsNone(window)
            self.assertEqual(receipts[0].status, "verified")
        with self.assertRaises((ValueError, live_plan.Reply)):
            self.plan("Minimize Brave.")

    def test_chat_reference(self):
        self.whatsapp("Ria, yesterday")
        self.assertEqual(self.plan("Open a chat.")[0].payload[1].node.uid, (2,))
        self.whatsapp("Ria, yesterday", "Rio, 10:00")
        with self.assertRaisesRegex((ValueError, live_plan.Reply), "name|Name"):
            self.plan("Open a chat.")
        self.assertEqual(self.plan("Open the first chat.")[0].payload[1].node.uid, (2,))
        self.assertEqual(self.plan("Open chat with Rio.")[0].payload[1].node.uid, (3,))
        with self.assertRaises(ValueError):
            direct.direct_plan("Open a chat.", self.target)

    def test_switch_profile(self):
        self.root.return_value = control(0, "Window", children=[control(1,"Hyperlink","Profile")])
        self.assertEqual(self.plan("Switch to profile.")[0].payload[1].node.uid, (1,))

    def test_nested_chat_rows(self):
        self.whatsapp()
        row = control(2,"ListItem","",[control(3,"Text","Rio"),control(4,"Text","Ria")])
        self.root.return_value = control(0,"Window",children=[
            control(1,"List","Chats",[control(8,"Group","",[row])]),
            control(5,"List","Files",[control(6,"ListItem","Example")])])
        for raw in ("Go to Rio.", "Open chat with Rio.", "Open a chat."):
            ref = self.plan(raw)[0].payload[1]
            self.assertEqual(ref.node.uid,(2,))
        with self.assertRaises(ValueError):
            self.plan("Open chat with Ria.")
        with patch.object(direct.interface,"WindowObserver",return_value=FakeObserver()), \
             patch.object(direct.interface,"Mouse") as mouse:
            row.GetChildren()[0].Name = "Other"
            with self.assertRaisesRegex(RuntimeError,"changed"):
                direct.interface.apply(ref,7,self.stop)
            mouse.assert_not_called()

    def test_youtube(self):
        for raw, play in [("Go to YouTube and open a Drake's video.", True),
                          ("Search for Drake on YouTube.", False),
                          ("Search YouTube for Drake.", False)]:
            with self.subTest(raw=raw):
                op, request, *target = self.plan(raw)[0].payload
                self.assertEqual((op, request.query, request.play), ("youtube", "Drake", play))
                self.assertEqual(tuple(target), self.target)
        self.whatsapp()
        with self.assertRaises((ValueError, live_plan.Reply)):
            self.plan("Search for Drake on YouTube.")

    def youtube_view(self, extra=()):
        self.address = control(1, "Edit", "Address and search bar")
        self.field = control(4, "ComboBox", "Search")
        self.doc = control(2, "Document", "YouTube", [
            control(3, "Edit", "Add a comment"), self.field, *extra])
        self.root.return_value = control(0, "Window", children=[self.address, self.doc])
        self.url = Mock(Value="https://www.youtube.com/")
        self.doc.GetValuePattern = lambda: self.url
        self.value = Mock(Value="", IsReadOnly=False)
        self.field.GetValuePattern = lambda: self.value
        self.field.SetFocus = lambda: setattr(self.field, "HasKeyboardFocus", True)
        self.value.SetValue.side_effect = lambda q: setattr(self.value, "Value", q)
        self.focus = self.enterContext(patch.object(direct.u, "GetFocusedControl", return_value=self.field))
        self.keys = self.enterContext(patch.object(live_youtube, "emit"))
        self.visit = self.enterContext(patch.object(direct, "browser_visit", side_effect=AssertionError("Unexpected tab")))
        self.keys.side_effect = lambda *_: setattr(self.url, "Value",
            "https://www.youtube.com/results?search_query=Drake")

    def test_video_readback(self):
        link = control(5, "Hyperlink", "Drake - Music video")
        self.youtube_view([control(6, "Hyperlink", "Other artist"), link])
        link.GetValuePattern = lambda: Mock(Value="https://www.youtube.com/watch?v=AbC_1234567")
        invoke = Mock()
        link.GetPattern = lambda _: invoke
        invoke.Invoke.side_effect = lambda: setattr(self.url, "Value",
            "https://www.youtube.com/watch?v=AbC_1234567")
        _, receipts = self.execute(self.plan("Go to YouTube and open a Drake's video."))
        self.assertEqual(receipts[0].status, "verified")
        self.value.SetValue.assert_called_once_with("Drake")
        self.keys.assert_called_once()
        invoke.Invoke.assert_called_once()

    def test_cua_search_then_open_matching_video_once(self):
        link = control(5, "Hyperlink", "Drake - Music video")
        self.youtube_view([control(6, "Hyperlink", "Other artist"), link])
        self.enterContext(patch.object(direct, "WindowObserver", return_value=FakeObserver()))
        url = "https://www.youtube.com/watch?v=AbC_1234567"
        link.GetValuePattern = lambda: Mock(Value=url)
        invoke = Mock()
        link.GetPattern = lambda _: invoke
        invoke.Invoke.side_effect = lambda: setattr(self.url, "Value", url)
        result = direct.run_window_command("Search for a Drake video and play it.", self.target, self.stop)
        self.assertIn("video page", result)
        self.value.SetValue.assert_called_once_with("Drake")
        self.keys.assert_called_once()
        invoke.Invoke.assert_called_once()

    def test_only_search(self):
        self.youtube_view()
        _, receipts = self.execute(self.plan("Search YouTube for Drake."))
        self.assertEqual(receipts[0].status, "verified")
        self.value.SetValue.assert_called_once_with("Drake")

    def test_recycled_video_link(self):
        link = control(5,"Hyperlink","Drake video")
        self.youtube_view([link])
        link.GetValuePattern = lambda: Mock(Value="https://www.youtube.com/watch?v=AbC_1234567")
        invoke = Mock()
        def replace_title(_):
            link.Name = "Other artist"
            return invoke
        link.GetPattern = replace_title
        with self.assertRaisesRegex(RuntimeError, "Video link changed"):
            self.execute(self.plan("Go to YouTube and open a Drake's video."))
        invoke.Invoke.assert_not_called()

    def test_new_site_and_wrong_origin(self):
        self.youtube_view()
        self.url.Value = "https://youtube.com.example.org/"
        with self.assertRaisesRegex(RuntimeError, "Focus YouTube"):
            self.execute(self.plan("Search for Drake."))
        self.visit.assert_not_called()
        self.value.SetValue.assert_not_called()
        self.visit.side_effect = lambda *_: setattr(self.url, "Value", "https://www.youtube.com/")
        self.execute(self.plan("Go to YouTube and search for Drake."))
        self.visit.assert_called_once_with(*self.target, "https://youtube.com", self.stop)
        self.value.SetValue.assert_called_once_with("Drake")

    def test_address_bar_only_receives_site(self):
        self.youtube_view()
        self.visit.side_effect = self.browser_visit
        self.url.Value = "https://example.org/"
        self.focus.return_value = self.address
        address = Mock(Value="")
        address.SetValue.side_effect = lambda url: setattr(address,"Value",url)
        self.address.GetValuePattern = lambda: address
        tabs = self.enterContext(patch.object(direct,"tab_count",return_value=1))
        def press(goal, stop, require_focus):
            self.assertTrue(require_focus)
            key = goal.payload[1]
            if key=="ctrl+t":
                tabs.return_value = 2
            elif key=="ctrl+l":
                self.address.HasKeyboardFocus = True
            elif key=="enter":
                self.address.HasKeyboardFocus = False
                self.url.Value = "https://www.youtube.com/"
                address.Value = "youtube.com"
                self.focus.return_value = self.field
        self.send.side_effect = press
        self.execute(self.plan("Go to YouTube and search for Drake."))
        address.SetValue.assert_called_once_with("https://youtube.com")
        self.value.SetValue.assert_called_once_with("Drake")

    def test_search_does_not_follow_unverified_results(self):
        self.youtube_view()
        self.keys.side_effect = lambda *_: setattr(self.url, "Value",
            "https://youtube.com/results?search_query=Ria")
        with patch.object(self.stop, "wait", return_value=True), self.assertRaisesRegex(RuntimeError, "results"):
            self.execute(self.plan("Go to YouTube and open a Drake's video."))
        self.keys.assert_called_once()

    def test_password_and_nested_document_are_not_search_boxes(self):
        self.youtube_view([control(6,"Document","Embedded", [control(7,"Edit","Search")])])
        self.field.IsPassword = True
        with patch.object(self.stop, "wait", return_value=True), self.assertRaisesRegex(RuntimeError, "search"):
            self.execute(self.plan("Search YouTube for Drake."))
        self.value.SetValue.assert_not_called()
        self.keys.assert_not_called()

    def test_multiple_search_boxes(self):
        self.youtube_view([control(7, "Edit", "Search")])
        with self.assertRaisesRegex(RuntimeError, "search"):
            self.execute(self.plan("Search YouTube for Drake."))
        self.value.SetValue.assert_not_called()
        self.keys.assert_not_called()

    def test_focus_change_blocks_submission(self):
        self.youtube_view()
        self.value.SetValue.side_effect = lambda q: setattr(self.focus, "return_value", self.address)
        with self.assertRaises(RuntimeError):
            self.execute(self.plan("Search YouTube for Drake."))
        self.keys.assert_not_called()

    def test_com_error_in_youtube_document_returns_none_and_proceeds_to_visit(self):
        self.youtube_view()
        self.enterContext(patch.object(direct, "WindowObserver", return_value=FakeObserver()))
        com_err = OSError(-2147220991, "An event was unable to invoke any of the subscribers")
        com_err.winerror = -2147220991
        self.root.side_effect = com_err
        with patch.object(live_youtube.time, "sleep"):
            self.assertIsNone(live_youtube.document(7, lambda: None))
        self.visit.side_effect = None
        result = direct.run_window_command("Go to YouTube.", self.target, self.stop)
        self.assertEqual(result, "YouTube opened.")
        self.visit.assert_called_once_with(*self.target, "https://youtube.com", self.stop)

    def test_browser_visit_accepts_autocomplete_and_falls_back_on_com_error(self):
        self.youtube_view()
        self.visit.side_effect = self.browser_visit
        self.focus.return_value = self.address
        address = Mock(Value="")
        # Simulate Brave autocompleting https://x.com -> https://x.com/home immediately.
        address.SetValue.side_effect = lambda _url: setattr(address, "Value", "https://x.com/home")
        self.address.GetValuePattern = lambda: address
        tabs = self.enterContext(patch.object(direct, "tab_count", return_value=1))

        def press(goal, stop, require_focus):
            key = goal.payload[1]
            if key == "ctrl+t":
                tabs.return_value = 2
            elif key == "ctrl+l":
                self.address.HasKeyboardFocus = True
            elif key == "enter":
                self.address.HasKeyboardFocus = False
                address.Value = "https://x.com/home"

        self.send.side_effect = press
        # Must NOT raise "Address changed."!
        direct.browser_visit(*self.target, "https://x.com", self.stop)
        address.SetValue.assert_called_once_with("https://x.com")

        # COM error on tab_count falls back cleanly to keyboard navigation (cua_keyboard).
        com_err = OSError(-2147220991, "An event was unable to invoke any of the subscribers")
        com_err.winerror = -2147220991
        fake_mouse = Mock()
        with patch.object(direct, "tab_count", side_effect=com_err), \
             patch.object(direct, "Mouse", return_value=fake_mouse) as mouse_cls, \
             patch.object(direct, "emit") as emit_mock:
            direct.browser_visit(*self.target, "https://x.com", self.stop)
            mouse_cls.assert_called_once()
            self.assertEqual(mouse_cls.call_args.kwargs["bind_mode"], "cua_keyboard")
            fake_mouse.type_text.assert_called_once_with("https://x.com")
            self.assertTrue(emit_mock.called)

    def test_refresh_aliases_go_to_app_and_site_aliases(self):
        with patch.object(direct, "WindowObserver", return_value=FakeObserver()):
            for phrase in ("refresh", "refresh page", "refresh the page", "refresh this page",
                           "reload", "reload page", "reload the page", "reload this page"):
                self.send.reset_mock()
                self.assertIsNotNone(direct.run_window_command(phrase, self.target, self.stop), phrase)
                self.send.assert_called_once()
                self.assertEqual(self.send.call_args.args[0].payload, ("press", "ctrl+r", *self.target))

        # Site aliases
        self.assertEqual(direct.website("x"), "https://x.com")
        self.assertEqual(direct.website("twitter"), "https://x.com")
        self.assertEqual(direct.website("gmail"), "https://mail.google.com")
        self.assertEqual(direct.website("github"), "https://github.com")
        self.assertEqual(direct.website("reddit"), "https://reddit.com")
        self.assertEqual(direct.website("chatgpt"), "https://chatgpt.com")
        self.assertEqual(direct.website("google"), "https://google.com")

        # "Go to <app>" fast-path & risk gate
        with patch.object(direct, "focus_or_launch_app", return_value=(88, "Brave", False)) as fol:
            self.assertEqual(direct.run_window_command("Go to Brave browser.", self.target, self.stop), "Brave focused.")
            fol.assert_called_once_with("Brave browser", self.stop)
        with patch.object(direct, "focus_or_launch_app") as fol:
            self.assertIsNone(direct.run_window_command("Go to PowerShell", self.target, self.stop))
            fol.assert_not_called()

        # "in a new tab, go to <site>" and "go to <site> in a new tab"
        with patch.object(direct, "run_routed", return_value=(None, ())) as route:
            res1 = direct.run_window_command("in a new tab, go to x", self.target, self.stop)
            self.assertEqual(res1, "Opened https://x.com in a new tab.")
            self.assertEqual(route.call_args.args[0][0].payload[:2], ("browser_visit", "https://x.com"))
            res2 = direct.run_window_command("go to github in a new tab", self.target, self.stop)
            self.assertEqual(res2, "Opened https://github.com in a new tab.")
            self.assertEqual(route.call_args.args[0][0].payload[:2], ("browser_visit", "https://github.com"))
            res3 = direct.run_window_command("OK, open another tab and go to Twitter", self.target, self.stop)
            self.assertEqual(res3, "Opened https://x.com in a new tab.")
            self.assertEqual(route.call_args.args[0][0].payload[:2], ("browser_visit", "https://x.com"))

        # Named refresh/reload (e.g. "refresh Twitter,") routes directly to Ctrl+R once.
        with patch.object(direct, "WindowObserver", return_value=FakeObserver()):
            self.send.reset_mock()
            res_ref = direct.run_window_command("refresh Twitter,", self.target, self.stop)
            self.assertIn("Refresh sent once", res_ref)
            self.send.assert_called_once()
            self.assertEqual(self.send.call_args.args[0].payload, ("press", "ctrl+r", *self.target))
