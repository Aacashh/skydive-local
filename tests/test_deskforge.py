from contextlib import contextmanager
import gc
import os
import threading
import unittest
from unittest.mock import MagicMock, patch

from backends.deskforge import (
    DeskForgePolicy,
    MODEL,
    VISION,
    decode,
)
from backends.local_9b_cua import required_vram_for_gpu_mmproj_mib
from cua_protocol import AgentObservation, ScreenFrame, StepSummary
from app import desktop_operator as ui


def _obs(step=1, *, goal="Open settings", history=(), app_exe="explorer.exe",
         window_title="Desktop", window_state="desktop", open_windows=(),
         last_delta="", recovery_hint="", mime_type="image/jpeg",
         width=1536, height=864):
    return AgentObservation(
        turn_id="t-1",
        epoch=1,
        step=step,
        max_steps=10,
        goal=goal,
        app_exe=app_exe,
        window_title=window_title,
        cursor_norm=(500, 500),
        frame=ScreenFrame(
            jpeg_b64="AAAA",
            width=width,
            height=height,
            monitor_rect=(0, 0, 1920, 1080),
            mime_type=mime_type,
        ),
        history=tuple(history),
        window_state=window_state,
        open_windows=tuple(open_windows),
        last_delta=last_delta,
        recovery_hint=recovery_hint,
    )


class DeskForgeTests(unittest.TestCase):
    def test_action_boundary(self):
        action = decode("pyautogui.click(x=0.2500, y=0.7000)", (0, 0))
        self.assertEqual((action.op, action.x, action.y), ("click", 250, 700))
        self.assertAlmostEqual(action.fx, 0.25)
        self.assertAlmostEqual(action.fy, 0.70)
        self.assertEqual(decode("computer.terminate(status='success')", (0, 0)).op, "done")
        self.assertEqual(decode("pyautogui.hotkey(['ctrl','l'])", (0, 0)).keys, "ctrl+l")
        for text in (
            "pyautogui.click(-1,0)",
            "pyautogui.write(message=eval('1'))",
            "computer.wait(); computer.wait()",
            "os.system('invalid')",
        ):
            with self.assertRaises((SyntaxError, TypeError, ValueError)):
                decode(text, (0, 0))

    def test_all_14_actions_and_aliases(self):
        # All 14 actions from assets/deskforge-system.txt
        self.assertEqual(decode("pyautogui.click(x=0.1234, y=0.5678)", (0, 0)).op, "click")
        self.assertEqual(decode("pyautogui.doubleClick(x=0.5, y=0.5)", (0, 0)).op, "double")
        self.assertEqual(decode("pyautogui.rightClick(x=0.5, y=0.5)", (0, 0)).op, "right")
        mid = decode("pyautogui.middleClick(x=0.4, y=0.3)", (0, 0))
        self.assertEqual((mid.op, mid.x, mid.y, mid.fx, mid.fy), ("middle", 400, 300, 0.4, 0.3))
        tri = decode("computer.tripleClick(x=0.2, y=0.8)", (0, 0))
        self.assertEqual((tri.op, tri.x, tri.y), ("triple", 200, 800))
        self.assertEqual(decode("pyautogui.moveTo(x=0.1, y=0.2)", (0, 0)).op, "move")

        drag_default = decode("pyautogui.dragTo(x=0.8, y=0.9)", (100, 200))
        self.assertEqual((drag_default.op, drag_default.x, drag_default.y, drag_default.x2, drag_default.y2), ("drag", 100, 200, 800, 900))
        self.assertAlmostEqual(drag_default.fx2, 0.8)
        self.assertAlmostEqual(drag_default.fy2, 0.9)
        drag_dur = decode("pyautogui.dragTo(x=0.6, y=0.7, button='left', duration=0.5)", (10, 20))
        self.assertEqual(drag_dur.op, "drag")

        scr = decode("pyautogui.scroll(-40)", (300, 400))
        self.assertEqual((scr.op, scr.x, scr.y, scr.dy), ("scroll", 300, 400, -20))
        scr_f = decode("pyautogui.scroll(2.7, x=0.25, y=0.75)", (0, 0))
        self.assertEqual((scr_f.op, scr_f.x, scr_f.y, scr_f.dy), ("scroll", 250, 750, 3))

        hscr = decode("pyautogui.hscroll(4)", (150, 250))
        self.assertEqual((hscr.op, hscr.x, hscr.y, hscr.dy), ("hscroll", 150, 250, 4))

        wr = decode("pyautogui.write(message='hello\\nworld\\t!', interval=0.05)", (0, 0))
        self.assertEqual((wr.op, wr.text), ("type", "hello\nworld\t!"))

        self.assertEqual(decode("pyautogui.press('win')", (0, 0)).keys, "win")
        self.assertEqual(decode("pyautogui.press('page_up')", (0, 0)).keys, "pageup")
        self.assertEqual(decode("pyautogui.press('pgdn')", (0, 0)).keys, "pagedown")
        self.assertEqual(decode("pyautogui.press('esc')", (0, 0)).keys, "escape")
        self.assertEqual(decode("pyautogui.press('del')", (0, 0)).keys, "delete")
        self.assertEqual(decode("pyautogui.press('winleft')", (0, 0)).keys, "win")
        self.assertEqual(decode("pyautogui.hotkey('ctrl', 'c')", (0, 0)).keys, "ctrl+c")
        self.assertEqual(decode("pyautogui.hotkey('ctrl', '+')", (0, 0)).keys, "ctrl+plus")
        self.assertEqual(decode("pyautogui.hotkey(['ctrl', 'shift', 't'])", (0, 0)).keys, "ctrl+shift+t")

        self.assertEqual(decode("computer.wait()", (0, 0)).ms, 500)
        self.assertEqual(decode("computer.wait(seconds=0.8)", (0, 0)).ms, 800)
        self.assertEqual(decode("pyautogui.sleep(1.2)", (0, 0)).ms, 1200)
        self.assertEqual(decode("time.sleep(5)", (0, 0)).ms, 2000)
        with self.assertRaises(ValueError):
            decode("pyautogui.dragTo(x=0.5, y=0.5, button='right')", (0, 0))
        with self.assertRaises(ValueError):
            decode("pyautogui.dragTo(x=0.5, y=0.5, button='middle')", (0, 0))

        self.assertEqual(decode("computer.terminate()", (0, 0)).op, "done")
        fail_act = decode("computer.terminate(status='fail')", (0, 0))
        self.assertEqual(fail_act.op, "ask")
        self.assertIn("fail", fail_act.text)

    def test_sanitizer_strips_think_fences_and_trailing_semicolon(self):
        raw = "<think>let me inspect the button</think>\n```python\npyautogui.click(x=0.5000, y=0.2500);\n```"
        act = decode(raw, (0, 0))
        self.assertEqual((act.op, act.x, act.y, act.fx, act.fy), ("click", 500, 250, 0.5, 0.25))
        semicolon_str = decode("pyautogui.write(message='a; b');", (0, 0))
        self.assertEqual((semicolon_str.op, semicolon_str.text), ("type", "a; b"))
        with self.assertRaises((SyntaxError, ValueError)):
            decode("pyautogui.click(x=0.1, y=0.2); pyautogui.click(x=0.3, y=0.4)", (0, 0))

    def test_vram_check_warm_retry_receipt_history_and_stats(self):
        # DeskForge 4B (~4,124 MiB) stays on GPU at 4,500 MiB free!
        if MODEL.is_file() and VISION.is_file():
            self.assertLess(required_vram_for_gpu_mmproj_mib(MODEL, VISION), 4500)

        worker_kwargs = {}
        stream_calls = []
        outputs = [
            {"content": "ok", "finish_reason": "stop", "ttft_ms": 10.0, "usage": {}},  # warmup
            {"content": "invalid gibberish", "finish_reason": "stop", "ttft_ms": 20.0, "usage": {}},  # attempt 1
            {"content": "pyautogui.click(x=0.5000, y=0.2500)", "finish_reason": "stop", "ttft_ms": 35.0, "usage": {"prompt_tokens": 1350}},
            {"content": "pyautogui.press('enter')", "finish_reason": "stop", "ttft_ms": 25.0, "usage": {"prompt_tokens": 1360}},
        ]

        class FakeClient:
            def stream(self, req, on_delta=None, *, stop=None, timeout=60, cache_prompt=True):
                stream_calls.append((req, cache_prompt))
                return outputs.pop(0)

            def abort(self):
                pass

        @contextmanager
        def fake_worker(model, **kwargs):
            worker_kwargs.update(kwargs)
            yield FakeClient()

        policy = DeskForgePolicy(worker_factory=fake_worker, vram_probe=lambda: 4500)
        stop = threading.Event()
        policy.warm(stop)

        # GPU mmproj kept ON with full 4B flags!
        self.assertFalse(worker_kwargs["no_mmproj_offload"])
        self.assertEqual(worker_kwargs["context"], 4096)
        self.assertEqual(worker_kwargs["batch_size"], 2048)
        self.assertEqual(worker_kwargs["ubatch_size"], 1024)
        self.assertEqual(worker_kwargs["image_min_tokens"], 256)
        self.assertEqual(worker_kwargs["image_max_tokens"], 1344)
        self.assertEqual(worker_kwargs["mtmd_batch_max_tokens"], 1344)
        self.assertEqual(worker_kwargs["cache_ram"], 512)
        self.assertTrue(worker_kwargs["jinja"])

        # Warmup sent a dummy image (multimodal verification)
        warm_content = stream_calls[0][0]["messages"][1]["content"]
        self.assertEqual(warm_content[0]["type"], "image_url")
        self.assertTrue(warm_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

        # Turn 1 retries once on malformed output and populates rich stats.
        emitted = []
        a1 = policy.decide(_obs(1, open_windows=("chrome.exe (focused)",)), stop, on_action=emitted.append)
        self.assertEqual(len(a1), 1)
        self.assertEqual((a1[0].op, a1[0].fx, a1[0].fy), ("click", 0.5, 0.25))
        self.assertTrue(policy.last_stats["retried"])
        self.assertEqual(policy.last_stats["image_size"], (1536, 864))
        self.assertEqual(policy.last_stats["visual_tokens"], 1296)
        self.assertEqual(policy.last_stats["ttft_ms"], 35.0)
        self.assertEqual(policy.last_stats["raw_action"], "pyautogui.click(x=0.5000, y=0.2500)")
        self.assertFalse(policy.last_stats["no_mmproj_offload"])

        # Turn 2 sees compact receipt-aware history (# no effect) + single-line Context only when hints present.
        obs2 = _obs(
            2,
            history=(StepSummary(1, "«click!500,250»", "unchanged", delta_note="px=0.1%"),),
            app_exe="SystemSettings.exe",
            window_title="Settings",
            window_state="focused",
            open_windows=("SystemSettings.exe: Settings (focused)",),
            last_delta="Dispatched click CHANGED (roi=52.2%, phash=3, px=3.3%)",
            recovery_hint="Do not repeat that click.",
            mime_type="image/png",
        )
        a2 = policy.decide(obs2, stop)
        self.assertEqual(a2[0].op, "key")
        user_content = stream_calls[3][0]["messages"][1]["content"]
        self.assertTrue(user_content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        user_text = user_content[1]["text"]
        self.assertNotIn("App:", user_text)
        self.assertNotIn("WindowState:", user_text)
        self.assertNotIn("OpenWindows:", user_text)
        self.assertNotIn("Last:", user_text)
        self.assertNotIn("px=0.1%", user_text)
        self.assertIn("Context: Do not repeat that click.", user_text)
        self.assertIn("pyautogui.click(x=0.5000, y=0.2500) # no effect", user_text)
        # Default cache_prompt is False to prevent Qwen3.5 Gated DeltaNet SSM drift.
        self.assertFalse(stream_calls[0][1])
        self.assertFalse(stream_calls[3][1])

        # Clean normal turn matches DeskForge training prompt without Context/telemetry headers.
        clean_obs = _obs(
            2,
            history=(StepSummary(1, "«click!500,250»", "changed", delta_note="px=12.0%"),),
            app_exe="chrome.exe",
            window_title="New Tab",
            window_state="focused",
            open_windows=("chrome.exe (focused)",),
            last_delta="Dispatched click CHANGED (roi=10.0%)",
        )
        clean_text = policy.request("Open YouTube", "AAAA", obs=clean_obs)["messages"][1]["content"][1]["text"]
        self.assertEqual(
            clean_text,
            "Task: Open YouTube\n\nActions already taken:\npyautogui.click(x=0.5000, y=0.2500)\n\nNext action:",
        )

        # Blocked history line uses concise # blocked without raw telemetry.
        blocked_obs = _obs(
            2,
            history=(StepSummary(1, "«click!500,250»", "blocked", delta_note="Already clicked here"),),
        )
        blocked_text = policy.request("Open YouTube", "AAAA", obs=blocked_obs)["messages"][1]["content"][1]["text"]
        self.assertIn("pyautogui.click(x=0.5000, y=0.2500) # blocked", blocked_text)
        self.assertNotIn("Already clicked here", blocked_text)

        # Failed on_action must NOT append to self.history
        hist_before = list(policy.history)
        outputs.append({"content": "pyautogui.press('space')", "finish_reason": "stop", "ttft_ms": 10.0, "usage": {}})
        with self.assertRaises(RuntimeError):
            policy.decide(_obs(3), stop, on_action=lambda _: (_ for _ in ()).throw(RuntimeError("blocked")))
        self.assertEqual(policy.history, hist_before)

        # DESKFORGE_CACHE_PROMPT=1 opt-in enables cache_prompt.
        outputs.append({"content": "computer.terminate()", "finish_reason": "stop", "ttft_ms": 5.0, "usage": {}})
        with patch.dict(os.environ, {"DESKFORGE_CACHE_PROMPT": "1"}):
            policy.decide(_obs(4), stop)
        self.assertTrue(stream_calls[-1][1])
        policy.close()

    def test_cpu_vit_profile_flags_when_vram_tight(self):
        worker_kwargs = {}

        class FakeClient:
            def stream(self, req, on_delta=None, *, stop=None, timeout=60, cache_prompt=True):
                return {"content": "ok", "finish_reason": "stop"}

        @contextmanager
        def fake_worker(model, **kwargs):
            worker_kwargs.update(kwargs)
            yield FakeClient()

        policy = DeskForgePolicy(worker_factory=fake_worker, vram_probe=lambda: 3500)
        policy.warm(threading.Event())
        self.assertTrue(worker_kwargs["no_mmproj_offload"])
        self.assertEqual(worker_kwargs["batch_size"], 1024)
        self.assertEqual(worker_kwargs["ubatch_size"], 512)
        self.assertEqual(worker_kwargs["image_max_tokens"], 640)
        self.assertEqual(worker_kwargs["mtmd_batch_max_tokens"], 640)
        policy.close()

    def test_verify_done_dual_frame_yes_no_and_fail_closed(self):
        import base64
        import io
        from PIL import Image
        from app.desktop_actuator import PostActionDelta
        from cua_protocol import AgentAction

        def solid_b64(color):
            buf = io.BytesIO()
            Image.new("RGB", (64, 36), color).save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")

        stream_calls = []
        replies = [
            {"content": "ok", "finish_reason": "stop"},
            {"content": "YES", "finish_reason": "stop"},
            {"content": "NO", "finish_reason": "stop"},
        ]

        class FakeClient:
            def stream(self, req, on_delta=None, *, stop=None, timeout=60, grammar=None, cache_prompt=True):
                stream_calls.append((req, grammar, cache_prompt))
                item = replies.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

            def abort(self):
                pass

        @contextmanager
        def fake_worker(model, **kwargs):
            yield FakeClient()

        policy = DeskForgePolicy(worker_factory=fake_worker, vram_probe=lambda: 4500)
        stop = threading.Event()
        policy.warm(stop)
        self.assertTrue(policy.supports_completion_verifier)

        b_obs = _obs(1, goal="open the profile of Paul Mert", window_title="Home / X - Brave")
        a_obs = _obs(2, goal="open the profile of Paul Mert", window_title="Paul Mert (@paulmert) / X - Brave")
        b_obs = b_obs.__class__(**{**b_obs.__dict__, "frame": ScreenFrame(jpeg_b64=solid_b64((20, 20, 20)), width=1536, height=864)})
        a_obs = a_obs.__class__(**{**a_obs.__dict__, "frame": ScreenFrame(jpeg_b64=solid_b64((200, 200, 200)), width=1536, height=864)})
        delta = PostActionDelta(changed=True, title_changed=True, before_title="Home / X - Brave", after_title="Paul Mert (@paulmert) / X - Brave")

        self.assertTrue(policy.verify_done(b_obs, a_obs, AgentAction("click", x=285, y=333), delta, stop))
        req, grammar, cache_prompt = stream_calls[-1]
        self.assertEqual(grammar, 'root ::= "YES" | "NO"\n')
        self.assertFalse(cache_prompt)
        user_content = req["messages"][1]["content"]
        self.assertEqual(len(user_content), 3)  # before image, after image, text
        self.assertEqual(policy.last_verify_stats["verdict"], "YES")
        self.assertEqual(policy.last_verify_stats["verify_size"], (768, 448))

        self.assertFalse(policy.verify_done(b_obs, a_obs, AgentAction("click", x=98, y=210), delta, stop))
        self.assertEqual(policy.last_verify_stats["verdict"], "NO")

        # Fails closed on transport error (never falsely terminates).
        replies.append(RuntimeError("boom"))
        self.assertFalse(policy.verify_done(b_obs, a_obs, AgentAction("click", x=98, y=210), delta, stop))
        policy.close()

    def test_switch(self):
        root = ui.tk.Tk()
        root.withdraw()
        panel_ref = []

        def cleanup():
            if panel_ref:
                p = panel_ref[0]
                try:
                    p.close()
                except Exception:
                    pass
                if p.audio_thread and p.audio_thread.is_alive():
                    p.audio_thread.join(2.0)
            try:
                for callback in root.tk.splitlist(root.tk.call("after", "info")):
                    root.after_cancel(callback)
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass
            gc.collect()

        self.addCleanup(cleanup)
        with patch.object(ui, "EmergencyKey"), patch.object(ui, "AgentCursor"), patch(
            "app.windows_direct.installed_apps", return_value=[]
        ), patch.object(
            ui, "load_voice", return_value=MagicMock(device="cpu", close=lambda: None)
        ), patch.object(
            ui, "listen", side_effect=lambda e, s, *a, **k: s.wait(2)
        ):
            panel = ui.Panel(root, mode=ui.MODE_LOCAL_CUA)
            panel_ref.append(panel)
            combo = panel.selectors[2]
            combo.set(ui.MODE_DESKFORGE)
            panel._on_local_selected()
            self.assertTrue(panel._cua_mode())
            self.assertEqual(panel.mode_name.get(), ui.MODE_DESKFORGE)
            self.assertGreaterEqual(int(combo.cget("width")), max(map(len, ui.LOCAL_CHOICES)))
            with patch("backends.deskforge.DeskForgePolicy") as policy, patch(
                "app.desktop_perception.DesktopPerception"
            ):
                panel._ensure_cua_runner(ui.MODE_DESKFORGE, threading.Event(), None)
                policy.return_value.warm.assert_called_once()
                panel.mode_name.set(ui.MODE_MISTRAL)
                panel._on_mode_selected()
                policy.return_value.close.assert_called_once()
