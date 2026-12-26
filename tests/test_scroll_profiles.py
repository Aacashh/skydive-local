"""Unit tests for site- and app-aware smooth scroll profiles and easing."""
import unittest

from app.scroll_profiles import (
    ScrollProfile,
    ease_wheel_deltas,
    parse_scroll_intensity,
    select_scroll_profile,
)


class ScrollProfileTests(unittest.TestCase):
    def test_parse_scroll_intensity(self):
        self.assertEqual(parse_scroll_intensity("scroll down a little"), 0.45)
        self.assertEqual(parse_scroll_intensity("scroll up a bit"), 0.45)
        self.assertEqual(parse_scroll_intensity("slightly down"), 0.45)
        self.assertEqual(parse_scroll_intensity("scroll down"), 1.0)
        self.assertEqual(parse_scroll_intensity(""), 1.0)
        self.assertEqual(parse_scroll_intensity("scroll down a lot"), 1.8)
        self.assertEqual(parse_scroll_intensity("go way down"), 1.8)
        self.assertEqual(parse_scroll_intensity("scroll further far"), 1.8)
        self.assertEqual(parse_scroll_intensity("scroll more"), 1.8)

    def test_shorts_tiktok_reels_use_discrete_keys(self):
        for title, url in [
            ("YouTube Shorts - Brave", ""),
            ("Watch - Google Chrome", "https://www.youtube.com/shorts/abc"),
            ("TikTok - Make Your Day", ""),
            ("Instagram Reels - Edge", ""),
        ]:
            with self.subTest(title=title, url=url):
                down = select_scroll_profile(app_exe="brave.exe", window_title=title, url_hint=url, direction="down")
                up = select_scroll_profile(app_exe="brave.exe", window_title=title, url_hint=url, direction="up")
                self.assertEqual((down.mode, down.key), ("key", "down"))
                self.assertEqual((up.mode, up.key), ("key", "up"))

    def test_feed_reading_chat_sidebar_and_default_profiles(self):
        # Long feeds
        for title in ("Home / X - Brave", "YouTube - Brave", "Reddit - Google Chrome", "Hacker News - Firefox"):
            p = select_scroll_profile(app_exe="brave.exe", window_title=title)
            self.assertEqual(p.mode, "wheel")
            self.assertEqual((p.total_notches, p.steps, p.interval_ms), (8, 7, 20), title)

        # Reading/docs (must NOT be misclassified as Google feed because of "- Google Chrome"!)
        for title in ("GitHub - Google Chrome", "Python docs - Brave", "Wikipedia - Edge", "spec.pdf - Acrobat"):
            p = select_scroll_profile(app_exe="chrome.exe", window_title=title)
            self.assertEqual((p.total_notches, p.steps, p.interval_ms), (6, 6, 22), title)

        # Chat apps & left sidebar
        wa = select_scroll_profile(app_exe="whatsapp.exe", window_title="WhatsApp")
        self.assertEqual((wa.total_notches, wa.steps, wa.interval_ms), (4, 5, 22))
        sidebar = select_scroll_profile(app_exe="brave.exe", window_title="YouTube - Brave", norm_x=150)
        self.assertEqual((sidebar.total_notches, sidebar.steps, sidebar.interval_ms), (4, 5, 22))

        # Default (code editor / explorer / terminal)
        code = select_scroll_profile(app_exe="code.exe", window_title="main.py - Visual Studio Code")
        self.assertEqual((code.total_notches, code.steps, code.interval_ms), (5, 5, 20))
        self.assertIsInstance(code, ScrollProfile)

    def test_intensity_scaling_and_clamping(self):
        # Feed light: round(8 * 0.45) = 4
        self.assertEqual(select_scroll_profile(window_title="YouTube", goal="a little").total_notches, 4)
        # Feed heavy: round(8 * 1.8) = 14
        self.assertEqual(select_scroll_profile(window_title="YouTube", goal="a lot").total_notches, 14)
        # Chat light: round(4 * 0.45) = 2 (lower clamp)
        self.assertEqual(select_scroll_profile(app_exe="discord.exe", goal="slightly").total_notches, 2)
        # Feed heavy never exceeds 18
        self.assertLessEqual(select_scroll_profile(window_title="YouTube", goal="way more").total_notches, 18)

    def test_ease_wheel_deltas_exact_sum_and_sign(self):
        self.assertEqual(ease_wheel_deltas(0, 5), ())
        self.assertEqual(ease_wheel_deltas(1, 5), (1,))
        self.assertEqual(ease_wheel_deltas(-1, 5), (-1,))

        for total, steps in [(-960, 7), (960, 7), (-720, 6), (-480, 5), (600, 5), (-3, 7)]:
            deltas = ease_wheel_deltas(total, steps)
            self.assertEqual(sum(deltas), total, (total, steps, deltas))
            sign = 1 if total > 0 else -1
            self.assertTrue(all(d * sign > 0 for d in deltas), (total, steps, deltas))
            if abs(total) >= 100 and steps >= 5:
                # Smooth ease-in-out: middle step larger than edge steps
                mid = deltas[len(deltas) // 2]
                self.assertGreater(abs(mid), abs(deltas[0]))
                self.assertGreater(abs(mid), abs(deltas[-1]))


if __name__ == "__main__":
    unittest.main()
