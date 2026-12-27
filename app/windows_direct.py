"""Local commands for the foreground window captured at speech onset, or a named window.

Window-bound reads live behind windows_observer.py; direct_plan/contextual_plan
goals can be converted into versioned proposals and executed through the
rules-only boundary in decision_router.py (run_routed). run_sequence remains
the independent executor and never consults a model suggestion.
"""
from contextlib import nullcontext
import json
from functools import lru_cache
from difflib import SequenceMatcher
import os
import re
import subprocess
import threading
import time
from pathlib import Path
import psutil
from app.local_voice import strip_lead, WINDOW_COMMAND
from app.quick_commands import quick_command

import uiautomation as u
from app import decision_router
from app import selection_restore
from app import windows_collection
from app import interface
from app.native_plan import Goal, FLASH, language_steps
from app.windows_observer import (Snapshot, WindowObserver, capture_target, editor_text, executable,
                              is_visible, next_window,
                              is_minimized, is_window, observe, tab_count)
from app.windows_focus import find_app_windows, focus_or_launch_app, focus_window, safe_identity
from app.window_cloak import minimize_all_debug_windows
from app.windows_mouse import (Mouse, Input, KeyboardInput, MouseInput, Payload, emit,
                           foreground, identity, user, api, w)

activate = api(user, "SetForegroundWindow", w.BOOL, w.HWND)
top_window = api(user, "GetTopWindow", w.HWND, w.HWND)
restore_window = api(user, "ShowWindowAsync", w.BOOL, w.HWND, w.INT)
is_maximized = api(user, "IsZoomed", w.BOOL, w.HWND)
KEYS = {"enter":13, "tab":9, "escape":27, "space":32, "backspace":8,
        "up":38, "down":40, "left":37, "right":39, "home":36, "end":35,
        "delete":46, "page up":33, "page down":34}
MODS = {"control":17, "ctrl":17, "shift":16, "alt":18, "windows":91, "win":91}


def chord(text):
    text = re.sub(r"\s*\+\s*|\s+plus\s+", " ", text.lower())
    mods = []
    while text.partition(" ")[0] in MODS:
        word, _, text = text.partition(" ")
        mods.append(MODS[word])
    key = KEYS.get(text)
    if re.fullmatch("[a-z0-9]", text):
        key = ord(text.upper())
    if not key or len(set(mods)) != len(mods) or (17 in mods and key == 69):
        raise ValueError("Unknown or reserved key combination.")
    return (*mods, key)


@lru_cache(maxsize=1)
def installed_apps():
    result = subprocess.check_output([
        os.path.join(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
        "-NoProfile", "-NonInteractive", "-Command",
        r"""
        [Console]::OutputEncoding=[Text.Encoding]::UTF8
        $pins = @()
        try {
            $shell = New-Object -ComObject Shell.Application -ErrorAction Stop
            $folder = $shell.NameSpace((Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'))
            $pins = @($folder.Items() | ForEach-Object { $_.ExtendedProperty('System.AppUserModel.ID') })
        } catch { $pins = @() }
        Get-StartApps | Select-Object Name, AppID, @{Name='Pinned';Expression={$pins -contains $_.AppID}} |
            ConvertTo-Json -Compress
        """
    ], creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    return json.loads(result.decode("utf-8-sig"))


BROWSERS = {"brave":"brave.exe","google chrome":"chrome.exe","microsoft edge":"msedge.exe",
            "firefox":"firefox.exe","mozilla firefox":"firefox.exe","vivaldi":"vivaldi.exe",
            "opera":"opera.exe"}
_PRIVATE_WINDOW_SHORTCUT = {
    "brave.exe": "ctrl+shift+n",
    "chrome.exe": "ctrl+shift+n",
    "msedge.exe": "ctrl+shift+n",
    "opera.exe": "ctrl+shift+n",
    "vivaldi.exe": "ctrl+shift+n",
    "firefox.exe": "ctrl+shift+p",
}
_BROWSER_DISPLAY = {
    "brave.exe": "Brave",
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "firefox.exe": "Firefox",
    "vivaldi.exe": "Vivaldi",
    "opera.exe": "Opera",
}


def pinned_browser():
    pins = Path(os.environ["APPDATA"])/"Microsoft/Internet Explorer/Quick Launch/User Pinned/TaskBar"
    names = {p.stem.casefold() for p in pins.glob("*.lnk")}
    programs = {a["Name"].casefold() for a in installed_apps()}
    candidates = {name for name in programs & BROWSERS.keys()
                  if any(p==name or p+" browser"==name or name=="mozilla "+p for p in names)}
    if len(candidates)==1:
        return candidates.pop()
    raise ValueError("I can't identify a single pinned browser. Name the browser to open.")


def app_query(name):
    name = re.sub(r"^(?:the|my) ", "", name.casefold()).replace("’", "'")
    aliases = {"chrome":"google chrome", "edge":"microsoft edge", "explorer":"file explorer",
               "note pad":"notepad", "brave browser":"brave", "what's up":"whatsapp",
               "whats up":"whatsapp", "whats app":"whatsapp", "what's app":"whatsapp"}
    return aliases.get(name, name)


def app_id(name):
    if re.fullmatch(r"(?:(?:the|a|my) )?(?:web )?browser",name,re.I):
        name = pinned_browser()
    wanted = app_query(name)
    if not re.fullmatch(r"[\w .+&'()-]{1,90}", wanted):
        raise ValueError("Give one installed app name.")
    def score(label):
        label = label.casefold()
        if label == name.casefold() or label == wanted:
            return 1.
        if len(wanted)<5:
            return 0.
        if wanted in label.split() and not re.search(r"\b(?:uninstall|remove|setup|install|update|reset)\b",label):
            return .95
        if (label.startswith(wanted) and len(wanted)<7) or abs(len(label)-len(wanted))>2:
            return 0.
        return SequenceMatcher(None,wanted,label).ratio()
    apps = installed_apps()
    ranked = sorted({(score(a["Name"]),a["Name"],a["AppID"]) for a in apps}, reverse=True)
    if not ranked or ranked[0][0]<.88:
        raise ValueError("No confident installed app match. Try another name.")
    best = ranked[0][0]
    close = [n for s,n,_ in ranked if s==best or (best<1 and best-s<.08)]
    if len(close)>1:
        if best==1 and len(set(close))==1:
            pinned = {a["AppID"] for a in apps if a["Name"]==close[0] and a.get("Pinned")}
            if len(pinned)==1:
                return close[0],pinned.pop()
            raise ValueError("Multiple installed apps named "+close[0]+". Pin one to the taskbar.")
        raise ValueError("Which app? " + ", ".join(close[:4]))
    return ranked[0][1:]


SITE_ALIASES = {
    "x": "x.com",
    "twitter": "x.com",
    "youtube": "youtube.com",
    "gmail": "mail.google.com",
    "github": "github.com",
    "linkedin": "linkedin.com",
    "reddit": "reddit.com",
    "chatgpt": "chatgpt.com",
    "google": "google.com",
}


def website(name):
    raw = re.sub(r" dot ", ".", name.strip().casefold()).removeprefix("https://").removeprefix("http://").removesuffix("/")
    host = SITE_ALIASES.get(raw, raw)
    if len(host)>253 or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",host):
        raise ValueError("Say a website hostname like x.com.")
    return "https://"+host


def _host_matches(url_text, expected_hostname):
    """True when url_text resolves to expected_hostname (ignoring scheme, www., and path/query)."""
    from urllib.parse import urlsplit
    raw = (url_text or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else "https://" + raw)
    got = (parsed.hostname or "").casefold().removeprefix("www.")
    want = (expected_hostname or "").casefold().removeprefix("www.")
    return bool(got and want and got == want)


def _safe_youtube_doc(hwnd, check):
    from app import live_youtube
    try:
        return live_youtube.document(hwnd, check)
    except Exception as exc:
        if live_youtube._is_com_error(exc):
            return None
        raise


KNOWN_EXES = {**BROWSERS, "notepad":"notepad.exe", "whatsapp":"whatsapp.exe", "paint":"mspaint.exe"}


def window_goal(verb, name):
    if verb.lower()!="switch to":
        name, ident = app_id(name)
        return Goal("Windows", "Open "+name, ("open", ident, name))
    wanted = name.casefold()
    matches = [c.NativeWindowHandle for c in u.GetRootControl().GetChildren()
               if c.NativeWindowHandle and wanted and wanted in c.Name.casefold()
               and c.ProcessId != os.getpid()]
    if len(matches)!=1:
        raise ValueError("Specify a unique window title or speak with the target focused.")
    hwnd = matches[0]
    bound = identity(hwnd)[:2]
    return Goal("Windows","Focus "+bound[1],("focus","",hwnd,bound))


SEPARATOR = re.compile(
    r"(?:\s*;\s*|,?\s+(?:and\s+)?then,?\s+|(?:,\s*|\s+and\s+|[.!?]\s+)"
    r"(?=(?:(?:um|uh|please)[, ]+)*(?:open|launch|switch to|click|scroll|press|type|"
    r"make|create|start|add|append|close|new tab|write)\b))(?:(?:um|uh|please)[, ]+)*",re.I)


def _hwnd_pid(hwnd):
    if not hwnd:
        return 0
    try:
        return int(identity(hwnd)[0])
    except RuntimeError:
        try:
            return int(safe_identity(hwnd)[0])
        except RuntimeError:
            return 0


def _activate_if_self(target, stop):
    # Our own task panel can sit in front of the user's target in BOTH typed and voice modes.
    if target and not stop.is_set() and _hwnd_pid(foreground()) == os.getpid():
        focus_window(target[0], stop)


def _find_unique_window(name, *, max_tier=2):
    try:
        matches = find_app_windows(name, max_tier=max_tier)
    except TypeError:
        matches = find_app_windows(name)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    if matches[0].state == "focused":
        return matches[0]
    return None


def _try_focus_any_browser(stop):
    for browser_name in ("brave", "google chrome", "microsoft edge", "firefox"):
        win = _find_unique_window(browser_name)
        if win and focus_window(win.hwnd, stop):
            try:
                bound = identity(win.hwnd)[:2]
            except RuntimeError:
                continue
            return win.hwnd, bound
    return None


def _resolve_browser_for_incognito(browser_name, target, stop):
    """Focus or launch a supported browser window for opening a private/incognito window."""
    if browser_name:
        canonical = app_query(browser_name)
        win = _find_unique_window(canonical)
        if win and focus_window(win.hwnd, stop):
            try:
                return win.hwnd, identity(win.hwnd)[:2]
            except RuntimeError:
                pass
        try:
            hwnd, _resolved, _launched = focus_or_launch_app(canonical, stop)
            if hwnd:
                return hwnd, identity(hwnd)[:2]
        except (ValueError, OSError, RuntimeError):
            return None
        return None

    # No browser explicitly named: prefer focused/target browser -> any open browser -> pinned browser.
    eff_target = _refresh_external_target(target)
    if eff_target and executable(eff_target[1]) in BROWSERS.values():
        _activate_if_self(eff_target, stop)
        try:
            return eff_target[0], identity(eff_target[0])[:2]
        except RuntimeError:
            return eff_target

    open_browser = _try_focus_any_browser(stop)
    if open_browser is not None:
        return open_browser

    try:
        pinned = pinned_browser()
    except ValueError:
        pinned = ""
    for candidate in ([pinned] if pinned else []) + ["brave", "google chrome", "microsoft edge", "firefox"]:
        try:
            hwnd, _resolved, _launched = focus_or_launch_app(candidate, stop)
            if hwnd:
                bound = identity(hwnd)[:2]
                if executable(bound) in BROWSERS.values():
                    return hwnd, bound
        except (ValueError, OSError, RuntimeError):
            continue
    return None


def _open_incognito_window(hwnd, bound, stop, *, tor=False):
    """Send the exact browser private/incognito window shortcut and wait for the new window."""
    exe = executable(bound)
    shortcut = "alt+shift+n" if (tor and exe == "brave.exe") else _PRIVATE_WINDOW_SHORTCUT.get(exe)
    if not shortcut:
        raise RuntimeError("Focus a supported browser to open an incognito window.")
    if foreground() != hwnd:
        focus_window(hwnd, stop)
    try:
        fresh_bound = identity(hwnd)[:2]
    except RuntimeError:
        fresh_bound = bound
    before_hwnd = foreground()
    before_wins = app_windows(exe)
    run_direct(Goal("Windows", "Incognito window", ("press", shortcut, hwnd, fresh_bound)), stop, require_focus=True)

    def _private_appeared():
        fg = foreground()
        if fg and fg != before_hwnd:
            match = app_binding(fg, exe)
            if match:
                return match
        new_wins = app_windows(exe) - before_wins
        if new_wins:
            cand = next(iter(new_wins))
            match = app_binding(cand, exe)
            if match:
                return match
        return None

    try:
        new_hwnd, new_bound = observe(_private_appeared, stop, "Incognito window not confirmed.", 2.2)
        if foreground() != new_hwnd:
            focus_window(new_hwnd, stop)
        return new_hwnd, new_bound, True
    except RuntimeError:
        if stop.is_set():
            raise
        return hwnd, fresh_bound, False


_INCOGNITO_BROWSER_PAT = r"(?:brave(?: browser)?|google chrome|chrome|microsoft edge|edge|mozilla firefox|firefox|vivaldi|opera)"
_INCOGNITO_PHRASE_PAT = (
    r"(?:(?:a|an|the)\s+)?(?:new\s+)?"
    r"(?:incognito(?:\s+(?:tab|window|mode|browser))?|"
    r"private\s+(?:tab|window|browsing|mode)(?:\s+with\s+tor)?|"
    r"in ?private(?:\s+(?:tab|window|browsing|mode))?|"
    r"tor\s+(?:window|tab))"
)


def _parse_incognito_request(single):
    """Parse standalone, named-browser, or incognito+URL commands.

    Returns ``(browser_name, site_raw, tor)`` or ``None`` if not a pure incognito command.
    """
    alias_alt = "|".join(re.escape(k) for k in sorted(SITE_ALIASES, key=len, reverse=True))
    host_pat = rf"(?:https?://)?(?:[a-z0-9-]+(?:(?:\.| dot )[a-z0-9-]+)+/?|{alias_alt})"

    # 1. "open <site> in incognito [in <browser>]" / "go to <site> in a private window"
    m = re.fullmatch(
        rf"(?:in (?P<b1>{_INCOGNITO_BROWSER_PAT})[, ]+)?"
        rf"(?:open|go to|visit|navigate to|load)\s+(?P<site>{host_pat})\s+"
        rf"(?:in|on)\s+(?P<priv>{_INCOGNITO_PHRASE_PAT})"
        rf"(?:\s+(?:in|on)\s+(?P<b2>{_INCOGNITO_BROWSER_PAT}))?",
        single,
    )
    if m:
        tor = "tor" in (m.group("priv") or "")
        return (m.group("b1") or m.group("b2") or ""), m.group("site"), tor

    # 2. "open an incognito tab [in <browser>] and go to <site>" / "open incognito to <site>"
    m = re.fullmatch(
        rf"(?:in (?P<b1>{_INCOGNITO_BROWSER_PAT})[, ]+)?"
        rf"(?:open|launch|start|create)\s+(?P<priv>{_INCOGNITO_PHRASE_PAT})"
        rf"(?:\s+(?:in|on)\s+(?P<b2>{_INCOGNITO_BROWSER_PAT}))?"
        rf"(?:\s*(?:and(?:\s+then)?|,)\s*(?:go to|open|visit|navigate to|load)|\s+to)\s+"
        rf"(?P<site>{host_pat})",
        single,
    )
    if m:
        tor = "tor" in (m.group("priv") or "")
        return (m.group("b1") or m.group("b2") or ""), m.group("site"), tor

    # 3. "open <browser> incognito [and go to <site>]"
    m = re.fullmatch(
        rf"(?:open|launch|start)\s+(?P<b1>{_INCOGNITO_BROWSER_PAT})\s+"
        rf"(?:in\s+)?(?P<priv>(?:incognito|private|in ?private)(?:\s+(?:mode|window|tab))?)"
        rf"(?:\s*(?:and(?:\s+then)?|,)\s*(?:go to|open|visit|navigate to|load)\s+(?P<site>{host_pat}))?",
        single,
    )
    if m:
        return m.group("b1"), (m.group("site") or ""), False

    # 4. Standalone / named-browser incognito: "open an incognito tab [in Brave]" / "new private window"
    m = re.fullmatch(
        rf"(?:in (?P<b1>{_INCOGNITO_BROWSER_PAT})[, ]+)?"
        rf"(?:(?:open|launch|start|create)\s+)?(?P<priv>{_INCOGNITO_PHRASE_PAT})"
        rf"(?:\s+(?:in|on)\s+(?P<b2>{_INCOGNITO_BROWSER_PAT}))?",
        single,
    )
    if m:
        tor = "tor" in (m.group("priv") or "")
        return (m.group("b1") or m.group("b2") or ""), "", tor

    return None


def _try_incognito_command(single, target, stop):
    """Deterministically open an incognito/private browser window (and optional site) at Tier-0."""
    parsed = _parse_incognito_request(single)
    if parsed is None:
        return None
    browser_name, site_raw, tor = parsed
    if stop.is_set():
        raise RuntimeError("Stopped.")
    resolved_browser = _resolve_browser_for_incognito(browser_name, target, stop)
    if resolved_browser is None:
        return None
    hwnd, bound = resolved_browser
    exe = executable(bound)
    label = _BROWSER_DISPLAY.get(exe, browser_name or "browser")
    try:
        new_hwnd, new_bound, _confirmed = _open_incognito_window(hwnd, bound, stop, tor=tor)
    except (ValueError, RuntimeError):
        if stop.is_set():
            raise
        return None
    if site_raw:
        try:
            address = website(site_raw)
        except ValueError:
            return f"Opened incognito window in {label}."
        try:
            _keyboard_fallback_navigate(new_hwnd, new_bound, address, stop, need_new_tab=False)
            return f"Opened {address} in an incognito window."
        except RuntimeError:
            if stop.is_set():
                raise
            return f"Opened incognito window in {label}."
    kind_label = "Tor private window" if tor else "incognito window"
    return f"Opened {kind_label} in {label}."


def compute_scroll_point(rect, scroll_target, *, cursor_pos=None):
    """Compute a HUD-safe screen pixel point inside ``rect`` for ``scroll_target``."""
    from app.window_cloak import window_at_point

    left, top, right, bottom = rect
    w_px = max(1, right - left)
    h_px = max(1, bottom - top)
    min_x, max_x = left + min(16, w_px // 4), right - min(16, w_px // 4)
    min_y, max_y = top + min(48, h_px // 4), bottom - min(16, h_px // 4)
    if max_x < min_x:
        min_x = max_x = (left + right) // 2
    if max_y < min_y:
        min_y = max_y = (top + bottom) // 2

    def _clamp(px, py):
        return max(min_x, min(max_x, int(px))), max(min_y, min(max_y, int(py)))

    if getattr(scroll_target, "use_cursor", False) and cursor_pos is not None:
        cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
        if min_x <= cx <= max_x and min_y <= cy <= max_y:
            try:
                _rh, role = window_at_point(cx, cy)
            except Exception:
                role = None
            if role not in ("hud", "own"):
                return cx, cy

    fx = float(getattr(scroll_target, "fx", 0.50))
    fy = float(getattr(scroll_target, "fy", 0.52))
    px, py = _clamp(left + round(fx * w_px), top + round(fy * h_px))
    try:
        _rh, role = window_at_point(px, py)
    except Exception:
        role = None
    if role in ("hud", "own"):
        # Shift vertically away from our floating HUD while preserving the target horizontal pane.
        for alt_fy in (0.36, 0.26, 0.68, 0.20, 0.78):
            cand_x, cand_y = _clamp(left + round(fx * w_px), top + round(alt_fy * h_px))
            try:
                _rh2, role2 = window_at_point(cand_x, cand_y)
            except Exception:
                role2 = None
            if role2 not in ("hud", "own"):
                return cand_x, cand_y
    return px, py


def execute_scroll_burst(
    scroll_cmd,
    scroll_target,
    target,
    stop,
    *,
    speed_scale=1.0,
    continuous_step=False,
    pointer_callback=None,
):
    """Execute one smooth, section-targeted wheel/key scroll burst against ``target``."""
    from app.scroll_profiles import ease_wheel_deltas, select_scroll_profile
    from app.windows_mouse import cursor as read_cursor

    if stop.is_set():
        raise RuntimeError("Stopped.")
    eff_target = _refresh_external_target(target)
    if eff_target is None:
        return None
    hwnd, bound = eff_target
    _activate_if_self(eff_target, stop)
    if stop.is_set():
        raise RuntimeError("Stopped.")
    try:
        full_id = identity(hwnd)
    except RuntimeError:
        return None
    rect = full_id[2]
    exe = executable(bound)
    title = bound[1] if len(bound) > 1 else ""
    direction = "up" if (scroll_cmd.direction or "").casefold() == "up" else "down"

    try:
        cur_pt = read_cursor()
    except Exception:
        cur_pt = None
    px, py = compute_scroll_point(rect, scroll_target, cursor_pos=cur_pt)
    norm_x = max(0, min(1000, round(float(scroll_target.fx) * 1000)))

    eff_intensity = float(scroll_cmd.intensity or 1.0) * float(speed_scale or 1.0)
    profile = select_scroll_profile(
        app_exe=exe,
        window_title=title,
        norm_x=norm_x,
        direction=direction,
        section=scroll_target.section,
        intensity_override=eff_intensity,
    )

    if pointer_callback is not None:
        try:
            pointer_callback("aim", (px, py))
            pointer_callback("status", f"Scrolling {direction}")
        except Exception:
            pass

    mouse = Mouse(hwnd, stop, time.monotonic() + 4.0, cursor_tolerance_px=5, bind_mode="cua_pointer")
    if profile.mode == "key" and profile.key:
        keys = chord(profile.key)
        events = [
            Input(1, Payload(key=KeyboardInput(key=k, flags=f)))
            for f, seq in ((0, keys), (2, reversed(keys)))
            for k in seq
        ]
        mouse.check()
        emit(*events)
        return profile

    mouse.glide((px, py))
    if continuous_step:
        base_notches = 2 if profile.name == "chat_sidebar" else 3
        notches = max(1, min(10, round(base_notches * max(0.4, min(2.5, float(speed_scale or 1.0))))))
        steps = min(4, max(2, notches))
        interval_ms = 18
    else:
        notches = profile.total_notches
        steps = profile.steps
        interval_ms = profile.interval_ms

    total_delta = notches * (120 if direction == "up" else -120)
    deltas = ease_wheel_deltas(total_delta, steps)
    for idx, delta in enumerate(deltas):
        if stop.is_set():
            raise RuntimeError("Stopped.")
        mouse.check(mouse.last)
        emit(Input(0, Payload(mouse=MouseInput(data=int(delta) & 0xFFFFFFFF, flags=0x0800))))
        if idx + 1 < len(deltas) and interval_ms > 0:
            if stop.wait(interval_ms / 1000.0):
                raise RuntimeError("Stopped.")
    return profile


def _browser_command(clean, target, stop, *, turn, epoch, typed):
    """Bind common single goals before allowing free-form desktop actions."""
    from app import live_youtube

    text = clean.rstrip(".!? ")
    key = text.casefold()
    if key in ("search", "search for", "search youtube", "search youtube for"):
        raise ValueError("What should I search for?")
    launch = re.fullmatch(r"(?:open|launch|start) (brave(?: browser)?|whats ?app)", key)
    brave = re.match(r"in brave(?: browser)?,? +", key)
    if brave:
        text = text[brave.end():]
    existing = re.search(r" (?:in|on) the (?:already )?open tab$", text, re.I)
    if existing:
        text = text[:existing.start()]
    new_tab_prefix = re.match(r"in a new tab[, ]+", text, re.I)
    new_tab_suffix = re.search(r" in a new tab$", text, re.I)
    want_new_tab = bool(new_tab_prefix or new_tab_suffix)
    if new_tab_prefix:
        text = text[new_tab_prefix.end():]
    if new_tab_suffix:
        text = text[:new_tab_suffix.start()]
    visit = re.fullmatch(r"(?:go to|open|visit|navigate to) (?:(another|a new) tab of )?(?:www\.)?you ?tube(?:\.com)?", text, re.I)
    search = None
    if not launch and not visit:
        if not re.match(r"(?:search |(?:go to|open|visit|on) (?:www\.)?you ?tube\b)", text, re.I):
            return None
        play = re.search(r" and (?:then )?(?:play|watch) it$", text, re.I)
        search = live_youtube.parse(text[:play.start()] if play else text)
        if not search:
            return None
        if play:
            video = re.fullmatch(r"(?:a |the )?(.+?)(?:['’]s)? videos?", search.query, re.I)
            query = video[1] if video else search.query
            search = live_youtube.Search(query, True, search.explicit_site)
    if stop.is_set():
        raise RuntimeError("Stopped.")
    _activate_if_self(target, stop)

    def execute(goal):
        _, receipts = run_routed((goal,), stop, lambda *_: None, turn=turn, epoch=epoch)
        if receipts[0].status != "verified":
            raise RuntimeError("Action unverified. Check the window.")

    if launch:
        name = app_query(launch[1])
        expected = KNOWN_EXES[name]
        active = foreground()
        if not app_binding(active, expected):
            windows = app_windows(expected)
            if len(windows) > 1:
                return None
            if windows:
                hwnd = next(iter(windows))
                execute(Goal("Windows", "Focus "+name, ("focus", "", hwnd, identity(hwnd)[:2])))
            else:
                try:
                    app = window_goal("open", name)
                except ValueError:
                    return None
                if app_query(app.payload[2]) != name:
                    return None
                execute(Goal("Windows", "Open "+name, ("open", app.payload[1], name)))
        if not app_binding(foreground(), expected):
            raise RuntimeError("App focus not confirmed.")
        return ("Brave" if name == "brave" else "WhatsApp")+" focused."

    def check():
        if (stop.is_set() or not target or foreground() != target[0]
                or identity(target[0])[:2] != target[1]):
            raise RuntimeError("Browser focus changed.")
    if not target or executable(target[1]) not in BROWSERS.values():
        if existing:
            raise RuntimeError("Focus a browser first.")
        if brave:
            win = _find_unique_window("brave")
            if win and focus_window(win.hwnd, stop):
                target = (win.hwnd, identity(win.hwnd)[:2])
            else:
                return None
        elif visit or (search and search.explicit_site):
            focused_browser = _try_focus_any_browser(stop)
            if focused_browser is None:
                return None
            target = focused_browser
        else:
            return None
    check()
    if brave and executable(target[1]) != "brave.exe":
        raise RuntimeError("Focus Brave first.")
    if visit:
        if not visit[1] and not want_new_tab and _safe_youtube_doc(target[0], check):
            return "YouTube already open."
        if existing:
            raise RuntimeError("YouTube is not confirmed in the current tab.")
        execute(Goal("Windows", "YouTube", ("browser_visit", "https://youtube.com", *target)))
        return "YouTube opened."
    if existing:
        search = live_youtube.Search(search.query, search.play, False)
    if not search.explicit_site and not existing and not _safe_youtube_doc(target[0], check):
        return None
    execute(Goal("Windows", "YouTube search", ("youtube", search, *target)))
    return "YouTube video page verified." if search.play else "YouTube results verified."


def _try_close_named_app(clean, stop):
    m = re.fullmatch(r"close (?:the |my )?(.+?)(?:[, ]+please)?[.!?]*", clean, re.I)
    if not m:
        return None
    name = m[1].strip()
    if re.fullmatch(r"(?:this|it|window|tab|current window|active window|top window|foreground window|this window|this tab)", name, re.I):
        return None
    if re.search(r"\b(?:tab|tabs|chat|conversation|menu|popup|dialog|panel|all|every|other)\b", name, re.I):
        return None
    if SEPARATOR.search(clean) or re.search(r"\b(?:and|then)\b", name, re.I):
        return None
    # Restrict WM_CLOSE to Tier 0 (exe/alias) or Tier 1 (exact title) matches only.
    win = _find_unique_window(name, max_tier=1)
    if win is None:
        return None
    if stop.is_set():
        raise RuntimeError("Stopped.")
    if _hwnd_pid(win.hwnd) == os.getpid():
        raise RuntimeError("Cannot close AakashDive UI.")
    if not post_message(win.hwnd, 0x0010, 0, 0):
        return None
    try:
        observe(lambda: not is_window(win.hwnd), stop, "Close requested. Check for a save prompt.", 1.2)
    except RuntimeError as exc:
        if stop.is_set():
            raise
        return f"Close requested for {win.title or name}. {exc}"
    return f"Closed {win.title or name}."


def _try_open_installed_app(clean, stop):
    if SEPARATOR.search(clean):
        return None
    m = re.fullmatch(r"(?:open|launch|start|switch to|go to) (?:the |my )?(.+?)(?:[, ]+please)?[.!?]*", clean, re.I)
    if not m:
        return None
    name = m[1].strip()
    low = name.casefold()
    # Skip URLs, generic targets, browser tabs, chats, and multi-clause commands.
    if (
        re.search(r"https?://|\.[a-z]{2,}\b| dot ", low)
        or re.search(r"\b(?:and|then|tab|chat|conversation|link|item|youtube|note|node)\b", low)
        or "," in name
        or ";" in name
    ):
        return None
    # Never bypass CuaRunner/DesktopActuator's risk gate for shells/admin tools.
    from cua_protocol import AgentAction, is_risky_action
    if is_risky_action(AgentAction("open", text=name)) is not None:
        return None
    if stop.is_set():
        raise RuntimeError("Stopped.")
    try:
        _hwnd, resolved, launched = focus_or_launch_app(name, stop)
    except (ValueError, OSError):
        return None
    return f"{resolved} {'opened' if launched else 'focused'}."


def _refresh_external_target(target):
    """Return `target` if valid external window, else refresh to current foreground target."""
    if target and target[1] and target[1][0] != os.getpid():
        try:
            if identity(target[0])[:2] == target[1]:
                return target
        except RuntimeError:
            pass
    try:
        live = capture_target()
        if live and live[1] and live[1][0] != os.getpid():
            return live
    except Exception:
        pass
    return None


_TIER0_SCANNER = None
_TIER0_SCANNER_LOCK = threading.Lock()


def _get_tier0_scanner():
    global _TIER0_SCANNER
    with _TIER0_SCANNER_LOCK:
        if _TIER0_SCANNER is None:
            from app.desktop_perception import BoundedUiaScanner
            _TIER0_SCANNER = BoundedUiaScanner(max_nodes=48, budget_s=0.18)
        return _TIER0_SCANNER


def _try_direct_uia_click(clean, target, stop, scanner=None):
    """Tier-0 instant click when a single unambiguous non-risky UIA control matches."""
    m = re.fullmatch(r"click (?:on )?(?:the )?(.+?)(?: (?:button|tab|link|menu item))?(?:[, ]+please)?[.!?]*", clean, re.I)
    if not m or SEPARATOR.search(clean) or re.search(r"\b(?:and|then)\b", m[1], re.I):
        return None
    label = m[1].strip()
    if len(label) < 2 or len(label) > 48:
        return None
    eff_target = _refresh_external_target(target)
    if not eff_target:
        return None
    from cua_protocol import AgentAction, is_risky_action
    if is_risky_action(AgentAction("click", text=label)) is not None:
        return None
    try:
        from app.desktop_perception import primary_monitor_rect
        from cua_protocol import AgentObservation
        hwnd = eff_target[0]
        rect = primary_monitor_rect(hwnd)
        eff_scanner = scanner if scanner is not None else _get_tier0_scanner()
        nodes = eff_scanner.scan(hwnd, rect)
        label_cf = label.casefold()
        matches = [n for n in nodes if (n.name or "").strip().casefold() == label_cf]
        if len(matches) != 1:
            return None
        node = matches[0]
        obs = AgentObservation(
            turn_id="tier0", epoch=0, step=1, max_steps=1, goal=clean,
            app_exe="", window_title=eff_target[1][1] or "", cursor_norm=(500, 500),
            nodes=nodes, hwnd=hwnd,
        )
        if is_risky_action(AgentAction("click", target_id=node.id, text=node.name), obs) is not None:
            return None
        ok, _detail = eff_scanner.try_invoke_node(node, obs)
        if ok:
            return f"Clicked {node.name}."
    except Exception:
        if stop.is_set():
            raise
    return None


def _is_uia_com_error(exc: BaseException) -> bool:
    try:
        from app import live_youtube
        if live_youtube._is_com_error(exc):
            return True
    except Exception:
        pass
    msg = str(exc).casefold()
    return (
        "comerror" in type(exc).__name__.casefold()
        or "-2147220991" in msg
        or "unable to invoke any of the subscribers" in msg
    )


def run_window_command(
    text,
    target,
    stop,
    *,
    turn=None,
    epoch=0,
    typed=False,
    scanner=None,
    scroll_session=None,
    pointer_callback=None,
):
    """Handle a single window request before starting a visual policy turn."""
    try:
        return _run_window_command_impl(
            text,
            target,
            stop,
            turn=turn,
            epoch=epoch,
            typed=typed,
            scanner=scanner,
            scroll_session=scroll_session,
            pointer_callback=pointer_callback,
        )
    except Exception as exc:
        if stop.is_set():
            raise
        if _is_uia_com_error(exc):
            return None
        raise


_COPY_URL_RE = re.compile(
    r"^copy\s+(?:the\s+|this\s+|my\s+|current\s+)?"
    r"(?:(?:page|tab|browser|current|profile|linkedin|github|website|site)\s+)*"
    r"(?:link|url|address|web\s+address)(?:\s+from\s+(?:the\s+)?(?:address\s+bar|url\s+bar|browser|here))?$",
    re.I,
)
_COPY_ALL_RE = re.compile(r"^copy\s+(?:all|everything)(?:\s+(?:here|on\s+(?:this|the)\s+page|in\s+(?:this|the)\s+(?:box|field)))?$", re.I)
_COPY_SEL_RE = re.compile(r"^copy(?:\s+(?:that|this|it|selection|selected\s+text|the\s+text|the\s+selected\s+text))?$", re.I)


def _send_chord_direct(hwnd, combo, stop):
    keys = chord(combo)
    mouse = Mouse(hwnd, stop, time.monotonic() + 4.0, cursor_tolerance_px=5, bind_mode="cua_keyboard")
    events = [
        Input(1, Payload(key=KeyboardInput(key=k, flags=f)))
        for f, seq in ((0, keys), (2, reversed(keys)))
        for k in seq
    ]
    mouse.check()
    emit(*events)


def _wait_clipboard_preview(seq_before, stop, *, timeout_s=0.28):
    from app.clipboard_util import (
        get_clipboard_sequence,
        read_clipboard_text,
        sanitize_clipboard_preview,
    )

    deadline = time.monotonic() + timeout_s
    while not stop.is_set() and time.monotonic() < deadline:
        seq_now = get_clipboard_sequence()
        if seq_before and seq_now and seq_now != seq_before:
            break
        if stop.wait(0.03):
            raise RuntimeError("Stopped.")
    return sanitize_clipboard_preview(read_clipboard_text(max_chars=500), max_chars=96)


def _try_clipboard_command(single, target, stop):
    """Tier-0 reliable copy-link, copy-all, and verified copy-selection commands."""
    from app.clipboard_util import get_clipboard_sequence

    is_url_copy = bool(_COPY_URL_RE.fullmatch(single))
    is_all_copy = bool(_COPY_ALL_RE.fullmatch(single))
    is_sel_copy = bool(_COPY_SEL_RE.fullmatch(single))
    if not (is_url_copy or is_all_copy or is_sel_copy):
        return None
    if stop.is_set():
        raise RuntimeError("Stopped.")
    eff_target = _refresh_external_target(target)
    if eff_target is None:
        return None
    hwnd, bound = eff_target
    exe = executable(bound)
    if is_url_copy and exe not in BROWSERS.values():
        # Not in a browser: let CUA find and copy the link visually.
        return None
    _activate_if_self(eff_target, stop)
    if stop.is_set():
        raise RuntimeError("Stopped.")
    try:
        seq_before = get_clipboard_sequence()
        if is_url_copy:
            _send_chord_direct(hwnd, "ctrl+l", stop)
            if stop.wait(0.12):
                raise RuntimeError("Stopped.")
            _send_chord_direct(hwnd, "ctrl+c", stop)
            preview = _wait_clipboard_preview(seq_before, stop)
            return f"Copied link: {preview}" if preview else "Copied link to clipboard."
        if is_all_copy:
            _send_chord_direct(hwnd, "ctrl+a", stop)
            if stop.wait(0.06):
                raise RuntimeError("Stopped.")
            _send_chord_direct(hwnd, "ctrl+c", stop)
            preview = _wait_clipboard_preview(seq_before, stop)
            return f"Copied: {preview}" if preview else "Copied all to clipboard."
        _send_chord_direct(hwnd, "ctrl+c", stop)
        preview = _wait_clipboard_preview(seq_before, stop)
        return f"Copied: {preview}" if preview else "Copy sent once."
    except (ValueError, RuntimeError):
        if stop.is_set():
            raise
        return None


def _run_window_command_impl(
    text,
    target,
    stop,
    *,
    turn=None,
    epoch=0,
    typed=False,
    scanner=None,
    scroll_session=None,
    pointer_callback=None,
):
    clean = strip_lead(text)
    single = re.sub(r"(?:[, ]+please)?[.!?,]*$", "", clean, flags=re.I).casefold()
    # Debugger UI is never killable by the agent: at best minimize it.
    if re.fullmatch(
        r"(?:minimi[sz]e|hide|close|dismiss|kill|exit|shut down)\s+(?:the\s+|my\s+)?(?:debug(?:ger)?|activity)(?:\s+(?:ui|window|panel|log|logs))?",
        single,
    ):
        minimized = minimize_all_debug_windows()
        return "Minimized debug window." if minimized else "Debug window is already minimized."
    if re.fullmatch(
        r"(?:close|kill|exit|quit|shut down)\s+(?:the\s+)?aakash ?dive(?:\s+(?:ui|window|panel|bar|app))?",
        single,
    ):
        return "AakashDive UI cannot be closed by the agent."
    incognito_result = _try_incognito_command(single, target, stop)
    if incognito_result is not None:
        return incognito_result
    clip_result = _try_clipboard_command(single, target, stop)
    if clip_result is not None:
        return clip_result
    # Context-aware, section-targeted & repeated scrolling (non-continuous).
    # When scroll_session is provided (CUA Panel) or for extended section/repeat phrases,
    # execute directly with spatial pane targeting and session continuity.
    scroll = re.fullmatch(
        r"scroll (?:(?:it|the page) )?(up|down)(?: (a little|a bit|slightly|a lot|more|far|way))?",
        single,
    )
    if scroll_session is not None or not scroll:
        from app.scroll_context import parse_scroll_command, resolve_scroll_target

        # Avoid foreground/process queries for unrelated requests. Recheck session
        # continuity with the actual window before acting on a possible scroll.
        candidate = parse_scroll_command(text, scroll_session)
        eff_s_target = _refresh_external_target(target) if candidate else None
        s_hwnd = int(eff_s_target[0]) if eff_s_target else 0
        try:
            s_exe = executable(eff_s_target[1]) if (eff_s_target and eff_s_target[1]) else ""
        except psutil.Error:
            return None
        s_title = (eff_s_target[1][1] or "") if (eff_s_target and eff_s_target[1]) else ""
        scroll_cmd = candidate and parse_scroll_command(
            text,
            scroll_session,
            hwnd=s_hwnd,
            app_exe=s_exe,
            window_title=s_title,
        )
        if scroll_cmd is not None and not scroll_cmd.continuous:
            scroll_target = resolve_scroll_target(
                scroll_cmd,
                scroll_session,
                hwnd=s_hwnd,
                app_exe=s_exe,
                window_title=s_title,
            )
            if not scroll_target.needs_chat_switch and eff_s_target is not None:
                try:
                    prof = execute_scroll_burst(
                        scroll_cmd,
                        scroll_target,
                        eff_s_target,
                        stop,
                        pointer_callback=pointer_callback,
                    )
                except Exception:
                    if stop.is_set():
                        raise
                    prof = None
                if prof is not None:
                    if scroll_session is not None:
                        scroll_session.record_scroll(
                            direction=scroll_cmd.direction,
                            hwnd=s_hwnd,
                            app_exe=s_exe,
                            window_title=s_title,
                            section=scroll_target.section,
                            chat_name=scroll_cmd.chat_name,
                            fx=scroll_target.fx,
                            fy=scroll_target.fy,
                        )
                    rep_note = f" ×{scroll_cmd.repeat_count}" if scroll_cmd.repeat_count > 1 else ""
                    return f"Scrolled {scroll_cmd.direction} ({scroll_target.label}{rep_note})."
            if scroll_target.needs_chat_switch:
                return None
    quick = quick_command(single)
    if scroll or quick:
        if stop.is_set():
            raise RuntimeError("Stopped.")
        eff_target = target
        try:
            goals = direct_plan(single, eff_target)
        except ValueError:
            eff_target = _refresh_external_target(target)
            if eff_target is None:
                return None
            try:
                goals = direct_plan(single, eff_target)
            except ValueError:
                return None
        if not goals:
            return None
        try:
            _activate_if_self(eff_target, stop)
            run_routed(goals, stop, lambda *_: None, turn=turn, epoch=epoch)
        except (ValueError, RuntimeError):
            if stop.is_set():
                raise
            return None
        if scroll:
            return f"Scroll {scroll[1]} sent once."
        op, arg = quick
        if op == "playback":
            return "YouTube · " + arg.replace("_", " ") + " confirmed."
        if op in ("tab", "close_tab", "window_state"):
            return single.capitalize() + " confirmed."
        return single.capitalize() + " sent once."
    if WINDOW_COMMAND.fullmatch(clean) and not SEPARATOR.search(clean):
        try:
            goals = direct_plan(clean, target)
        except ValueError:
            # Handle named-window minimize (e.g., "Minimize ChatGPT") when unfocused;
            # bulk or unmatched requests fall through cleanly to CUA.
            m = re.fullmatch(r"minimi[sz]e (?:the |my )?(.+?)(?:[, ]+please)?[.!?]*", clean, re.I)
            if m and not re.search(r"\b(?:every|all|everything|windows)\b", m[1], re.I):
                win = _find_unique_window(m[1].strip())
                if win is not None:
                    if stop.is_set():
                        raise RuntimeError("Stopped.")
                    if not restore_window(win.hwnd, 6):
                        return None
                    observe(lambda: is_minimized(win.hwnd), stop, "Minimize not confirmed.")
                    return f"Minimized {win.title or m[1].strip()}."
            return None
        if not goals:
            return None
        # Restore focus from our own panel in BOTH typed and voice modes.
        _activate_if_self(target, stop)
        _, receipts = run_routed(goals, stop, lambda *_: None, turn=turn, epoch=epoch)
        if goals[0].payload[0] == "refresh":
            return "Refresh sent once. Page load unverified."
        if receipts[0].status != "verified":
            raise RuntimeError("Minimize not confirmed.")
        return "Window minimized."
    # Single-command named refresh/reload (e.g. "refresh Twitter", "reload YouTube") on a focused browser.
    if (
        not SEPARATOR.search(clean)
        and re.fullmatch(r"(?:refresh|reload)\s+(?:the\s+|this\s+|my\s+)?(?!all\b)[a-z0-9 .'-]{1,40}", single)
        and not re.search(r"\b(?:and|then)\b", single)
        and target
        and executable(target[1]) in BROWSERS.values()
    ):
        if stop.is_set():
            raise RuntimeError("Stopped.")
        _activate_if_self(target, stop)
        goal = Goal("Windows", "Refresh", ("refresh", "", *target))
        run_routed((goal,), stop, lambda *_: None, turn=turn, epoch=epoch)
        return "Refresh sent once. Page load unverified."
    closed = _try_close_named_app(clean, stop)
    if closed is not None:
        return closed
    try:
        browser_result = _browser_command(clean, target, stop, turn=turn, epoch=epoch, typed=typed)
    except (ValueError, RuntimeError):
        if stop.is_set():
            raise
        browser_result = None
    if browser_result is not None:
        return browser_result
    alias_alt = "|".join(re.escape(k) for k in sorted(SITE_ALIASES, key=len, reverse=True))
    host_pat = rf"(?:https?://)?(?:[a-z0-9-]+(?:(?:\.| dot )[a-z0-9-]+)+/?|{alias_alt})"
    site = re.fullmatch(
        rf"(?:(?:open|create|start)\s+(?:a\s+new|another|new)\s+tab(?:\s+and(?:\s+then)?|,\s*)\s+|in a new tab[, ]+)?"
        rf"(?:open|visit|go to|navigate to) (?:in a new tab )?"
        rf"({host_pat})(?: in a new tab)?",
        single,
    )
    if site:
        # Don't intercept bare "open <app>" for non-URL aliases if a browser isn't targeted/present.
        is_alias = site[1].strip().casefold() in SITE_ALIASES
        verb_is_open = single.startswith("open ") and not re.match(r"open\s+(?:a\s+new|another|new)\s+tab\b", single)
        nav_target = target if (target and executable(target[1]) in BROWSERS.values()) else None
        if nav_target is None and not (verb_is_open and is_alias):
            nav_target = _try_focus_any_browser(stop)
        if nav_target is not None:
            address = website(site[1])
            _activate_if_self(nav_target, stop)
            goal = Goal("Windows", "New tab", ("browser_visit", address, *nav_target))
            run_routed((goal,), stop, lambda *_: None, turn=turn, epoch=epoch)
            return f"Opened {address} in a new tab."
    opened = _try_open_installed_app(clean, stop)
    if opened is not None:
        return opened
    return _try_direct_uia_click(clean, target, stop, scanner=scanner)


def direct_plan(text, target=None):
    """Bind the first foreground action now. Bind dependent steps only after observed effects."""
    text = strip_lead(text)
    if len(text)>1400:
        raise ValueError("Split this into shorter requests.")
    if quick := quick_command(text):
        op, arg = quick
        if not target or target[1][0] == os.getpid() or identity(target[0])[:2] != target[1]:
            raise ValueError("Focus the intended window and repeat the command.")
        if op in ("browser_key", "playback", "close_tab", "tab", "incognito"):
            exe = executable(target[1])
            if exe not in BROWSERS.values() and not (op == "tab" and exe == "notepad.exe"):
                raise ValueError("Focus a supported browser first.")
        if op == "browser_key":
            if arg == "ctrl+r":
                op, arg = "refresh", ""
            else:
                op = "press"
        return (Goal("Windows", text, (op, arg, *target)),)
    if re.match(r"(?:calculate|compute|work out|note|draw|paint|sketch|illustrate)\b",text,re.I):
        return None
    if not re.match(r"(?:type|write)\b",text,re.I) and re.search(r"\bnever ?mind\b",text,re.I):
        raise ValueError("Request withdrawn.")
    if m:=re.fullmatch(r"(?:go to|navigate to|visit|open) (.+)",text.rstrip(".!?"),re.I):
        if not text.casefold().startswith("open ") or re.fullmatch(r"(?:https://)?[\w.-]+(?: dot [\w.-]+)+/?|(?:https://)?[\w.-]+\.[a-z]{2,}/?",m[1],re.I):
            url = website(m[1])
            return (Goal("Windows","Visit "+url,("visit",url)),)
    # Preserve dictation, including the words "and then". Use separate speech turns
    # for subsequent actions after unrestricted text.
    quoted = re.fullmatch(r'(?:type|write) "([^"]+)"[.!?]?',text,re.I)
    parts = ["type "+quoted[1]] if quoted else SEPARATOR.split(text)
    goals = []
    current = target
    for i,part in enumerate(parts):
        part = strip_lead(part).strip(" ,")
        clean = re.sub(r"(?:[, ]+please)?[.!?]*$","",part,flags=re.I)
        if len(goals)>=12:
            raise ValueError("Split this into at most twelve steps.")
        if re.match(r"^(?:type|write) ",part,re.I) and not re.match(r"write (?:a )?(?:bulleted )?list\b",part,re.I):
            if not goals and part.lower().startswith("write ") and not target:
                return None
            if i<len(parts)-1:
                part = text[text.find(part):]
            clean = "type "+part.split(" ",1)[1]
        if re.fullmatch(r"(?:(?:open|create|add|start) )?(?:a |another )?(?:new|fresh|blank) tab(?: here| in this window)?",clean,re.I):
            op,arg = "tab",""
        elif re.fullmatch(r"close (?:the |this |my )?(?:(?:current|active|top|foreground) )?window|close (?:this|it)",clean,re.I):
            if i!=len(parts)-1:
                raise ValueError("Close the window as a separate final action.")
            op,arg = "close",""
        elif m:=re.fullmatch(r"(?:(?:start )?(?:making|writing|make|create|write|start) (?:a )?(?:bulleted )?list(?: of| with)?|list|add|append)[:, ]+(.+)",clean,re.I):
            op = "append" if clean.lower().startswith(("add ","append ")) else "list"
            value = re.sub(r" to (?:that|the|this) list$","",m[1],flags=re.I)
            value = re.sub(r"^these (?:things|items)[:, ]+","",value,flags=re.I)
            items = re.split(r",\s*(?:and\s+)?|\s+and\s+",value,flags=re.I)
            if any(not s.strip() or not s.isprintable() for s in items) or len(value)>600:
                raise ValueError("Give me a short list of items.")
            arg = "\n".join("- "+s.strip() for s in items)
        elif WINDOW_COMMAND.fullmatch(clean):
            if goals or len(parts)!=1 or not current:
                raise ValueError("Give one command with the target window focused.")
            app = executable(current[1])
            if clean.lower().startswith("minimi"):
                name = clean.partition(" ")[2].casefold()
                generic = re.fullmatch(r"(?:(?:the|this|my) )?(?:(?:active|current) )?(window|app|browser)", name)
                if generic and generic[1]=="browser" and app not in BROWSERS.values():
                    raise ValueError("Focus the browser before minimizing it.")
                if not generic and name not in ("","it","this") and KNOWN_EXES.get(app_query(name))!=app:
                    raise ValueError("Focus the named app before minimizing it.")
                op,arg = "minimize",app
            else:
                if app not in BROWSERS.values():
                    raise ValueError("Focus a browser tab to refresh it.")
                op,arg = "refresh",""
        elif re.fullmatch(r"open (?:(?:a|the|any|first|the first|new|a new|my|another) )?(?:chat|conversation)",clean,re.I):
            raise ValueError("Name a visible chat, for example Open chat with Ria.")
        elif m:=re.fullmatch(r"open (?:the )?(?:(?:chat|conversation) (?:with )?(.+?)|(.+?)(?:['’]s)? (?:chat|conversation))",clean,re.I):
            op,arg = "chat",m[1] or m[2]
            if not ((current and executable(current[1])=="whatsapp.exe") or
                    (goals and goals[-1].payload[0]=="open" and goals[-1].payload[2].casefold()=="whatsapp")):
                raise ValueError("Focus WhatsApp first, or name a visible list item.")
        elif m:=re.fullmatch(r"open (?:the )?(link|item|tab) (.+)",clean,re.I):
            op,arg = m[1].casefold(),m[2]
            if op=="tab":
                op = "select_tab"
        elif m:=re.fullmatch(r"close (?:the )?(.+)",clean,re.I):
            expected = KNOWN_EXES.get(app_query(m[1]))
            if not current or not expected or executable(current[1])!=expected or i!=len(parts)-1:
                raise ValueError("Focus the named app and ask to close its window.")
            op,arg = "close",""
        elif re.fullmatch(r"(?:(?:create|make|start|open) (?:a )?)?new (?:note|node)",clean,re.I):
            if not current or executable(current[1])!="notepad.exe":
                raise ValueError("Focus the note editor first.")
            op,arg = "tab",""
        elif m:=re.fullmatch(r"(open|start|launch|bring up|switch to)\s+(.+)",clean,re.I):
            goal = window_goal(m[1],m[2])
            if goal.payload[0]=="open" and i<len(parts)-1 and goal.payload[2].lower() not in KNOWN_EXES:
                raise ValueError("Open this app separately, then speak with it focused.")
            goals.append(goal)
            current = None
            continue
        elif m:=re.fullmatch(r"(type|press|scroll|click) (.+)",clean,re.I):
            op,arg = m[1].lower(),m[2].strip()
            if len(arg)>300 or not arg.isprintable():
                raise ValueError("Use one printable line of up to 300 characters.")
            if op=="press":
                chord(arg)
            if op=="scroll":
                arg = re.sub(r"^(?:it|the page) ","",arg.casefold())
                if not re.fullmatch(r"(?:up|down)(?: (?:a little|a bit|slightly|a lot|more|far|way))?", arg):
                    raise ValueError("Say scroll up or scroll down.")
        elif not goals:
            return None
        else:
            raise ValueError("Unrecognized step. Rephrase the request.")
        if not goals and not current:
            raise ValueError("Speak with the target focused or name the window first.")
        if current:
            hwnd,bound = current
            if bound[0]==os.getpid() or not bound[1] or identity(hwnd)[:2]!=bound:
                raise ValueError("The selected window changed.")
        else:
            hwnd,bound = None,None
        where = bound[1] if bound else "previous window"
        goals.append(Goal("Windows",f"{op.title()} {arg!r} in {where}",(op,arg,hwnd,bound)))
        current = None
        if op=="type":
            break
    return tuple(goals)


INTENT_SYSTEM = """Rewrite a spoken Windows task into a JSON object {"steps":[...]}.
Each string is one of: open Notepad, open browser, new tab, list ITEM, ITEM, append ITEM,
or type TEXT. Commas in a list separate items within one string. Copy values literally.
Use one step per action in order. Honor corrections. Resolve 'here' locally by omitting open.
Do not introduce apps, keys, clicks, commands, content, or extra actions.
Return an empty steps array if ambiguous, negated, or any part is unsupported."""


def _contextual_plan(text,target,key,routes,turn=None):
    """Flash can normalize spoken workflows. Authority and window binding stay local."""
    eligible = (key and len(text)<=1400 and re.search(r"\b(?:notepad|browser|tab|list)\b",text,re.I)
                and not re.search(r"\b(?:never|not|don['’]?t|delete|send|save|click|press|close|"
                                  r"cancel|submit|upload|stop|share|shell|run|calculate|draw)\b",text,re.I))
    try:
        goals = direct_plan(text,target)
    except ValueError:
        if not eligible or quick_command(strip_lead(text)):
            raise
        goals = None
    if goals or not eligible:
        return goals
    routes.add(FLASH)
    steps = language_steps(text,key,INTENT_SYSTEM,turn=turn)
    evidence = text.casefold()
    for step in steps:
        name = step.casefold()
        if name in ("open notepad","open browser","new tab"):
            if not re.search(r"\b"+name.split()[1]+r"\b",evidence):
                raise ValueError("Unrequested window action.")
        elif name.startswith(("type ","list ","append ")):
            values = name.split(" ",1)[1]
            items = [values] if name.startswith("type ") else values.split(",")
            if any(not v.strip() or v.strip() not in evidence for v in items):
                raise ValueError("Draft contents didn't match your words.")
        else:
            raise ValueError("Unsupported action in the suggested plan.")
    if len(set(steps))!=len(steps):
        raise ValueError("Please state repeated actions separately.")
    result = direct_plan(" then ".join(steps),target)
    if not result or len(result)!=len(steps) or any(
            g.payload[0] not in ("open","tab","list","append","type") for g in result):
        raise ValueError("Unclear action boundary. Please split the request.")
    return result


def contextual_plan(text,target,key,routes,*,trace=None,turn=None):
    """Plan a turn, optionally traced: wraps selection in a "selection" span and
    carries the turn ID into any provider request.  Default None is a no-op and
    leaves existing call sites and tests unchanged."""
    if turn is None and trace is not None:
        turn = trace.begin_turn()
    if turn is None:
        return _contextual_plan(text,target,key,routes)
    with turn.span("selection"):
        return _contextual_plan(text,target,key,routes,turn=turn)


post_message = api(user,"PostMessageW",w.BOOL,w.HWND,w.UINT,w.WPARAM,w.LPARAM)


def _keyboard_fallback_navigate(hwnd, bound, address, stop, *, need_new_tab=True):
    """Reliable focus -> Ctrl+T/Ctrl+L -> type URL -> Enter fallback on COM/UIA failures."""
    if executable(bound) not in BROWSERS.values():
        raise RuntimeError("Need a supported browser.")
    if foreground() != hwnd and not activate(hwnd):
        stop.wait(0.05)
    mouse = Mouse(hwnd, stop, time.monotonic() + 8, bind_mode="cua_keyboard")

    def _send_chord(key_combo):
        keys = chord(key_combo)
        events = [
            Input(1, Payload(key=KeyboardInput(key=k, flags=f)))
            for f, seq in ((0, keys), (2, reversed(keys)))
            for k in seq
        ]
        mouse.check()
        emit(*events)

    if need_new_tab:
        _send_chord("ctrl+t")
        stop.wait(0.25)
    _send_chord("ctrl+l")
    stop.wait(0.15)
    mouse.check()
    mouse.type_text(address)
    _send_chord("enter")
    stop.wait(0.2)


def browser_visit(hwnd, bound, address, stop, *, new_tab=True):
    from urllib.parse import urlsplit
    from app import live_youtube

    expected = urlsplit(address)
    if executable(bound) not in BROWSERS.values() or website(address)!=address:
        raise RuntimeError("Need a supported browser and HTTPS host.")

    def binding():
        fresh = identity(hwnd)[:2]
        if stop.is_set() or foreground()!=hwnd or fresh[0]!=bound[0]:
            raise RuntimeError("Browser focus changed.")
        return fresh

    def press(key):
        run_direct(Goal("Windows",key,("press",key,hwnd,binding())),stop,require_focus=True)

    tab_opened = not new_tab
    try:
        count = tab_count(hwnd)
        if not count:
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=new_tab)
            return
        if new_tab:
            press("ctrl+t")
            tab_opened = True
            observe(lambda: tab_count(hwnd) == count + 1, stop, "New tab not confirmed.")
            target_count = count + 1
        else:
            target_count = count
        press("ctrl+l")
        binding()
        field = u.GetFocusedControl()
        if (not field or field.IsPassword or field.ControlTypeName!="EditControl"
                or not re.search(r"\b(?:address|location|url)\b",field.Name,re.I)):
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=False)
            return
        pattern = field.GetValuePattern()
        mouse = Mouse(hwnd,stop,time.monotonic()+3)
        if not pattern or not field.HasKeyboardFocus:
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=False)
            return
        if new_tab and pattern.Value:
            # Some browsers pre-populate or carry text into a new tab's omnibox; select/replace via keyboard.
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=False)
            return
        mouse.check()
        pattern.SetValue(address)
        current_val = (pattern.Value or "").strip()
        if current_val != address and not _host_matches(current_val, expected.hostname):
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=False)
            return
        if not field.HasKeyboardFocus:
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=False)
            return
        mouse.check()
        press("enter")

        def loaded():
            binding()
            try:
                url = pattern.Value
                focused = field.HasKeyboardFocus
                tabs_now = tab_count(hwnd)
            except Exception as exc:
                if live_youtube._is_com_error(exc):
                    return True
                raise
            if focused or (tabs_now and tabs_now != target_count):
                return False
            if _host_matches(url, expected.hostname):
                return True
            parsed = urlsplit(url or "")
            if expected.hostname=="youtube.com" and not parsed.scheme:
                # Chromium can hide the scheme in the unfocused address bar.
                return bool(_safe_youtube_doc(hwnd, binding))
            return False

        observe(loaded,stop,"New tab opened. Destination unconfirmed.",5)
    except Exception as exc:
        if live_youtube._is_com_error(exc):
            _keyboard_fallback_navigate(hwnd, bound, address, stop, need_new_tab=not tab_opened)
            return
        raise


def app_binding(hwnd, expected):
    try:
        bound = identity(hwnd)[:2]
        if executable(bound) == expected:
            return hwnd, bound
    except (RuntimeError, psutil.Error):
        pass  # A splash screen can disappear during enumeration.


def app_windows(expected):
    """Visible top-level app windows, excluding owned dialogs."""
    hwnd = top_window(None)
    seen, matches = set(), set()
    while hwnd and hwnd not in seen:
        seen.add(hwnd)
        if is_visible(hwnd) and not next_window(hwnd, 4) and app_binding(hwnd, expected):
            matches.add(hwnd)
        hwnd = next_window(hwnd, 2)
    return matches


def launch_verified(goal, expected, stop, verify):
    original = foreground()
    before = app_windows(expected)
    run_direct(goal, stop)
    # Give the shell first chance. Recover once, without fighting a user switch.
    retry_at = time.monotonic() + .8
    attempted = False
    detail = "No matching window appeared."

    def opened():
        nonlocal retry_at, attempted, detail
        active = foreground()
        match = app_binding(active, expected)
        if match and foreground() == active and not is_minimized(active):
            return match
        if active != original:
            detail = "The foreground window changed during launch."
            return
        if attempted or time.monotonic() < retry_at:
            return
        retry_at = time.monotonic() + .3
        windows = app_windows(expected)
        candidates = (windows - before) or windows
        if len(candidates) != 1:
            detail = (f"{len(candidates)} matching windows appeared." if candidates else
                      "No matching window appeared.")
            return
        detail = "The candidate window changed before activation."
        hwnd = candidates.pop()
        if not app_binding(hwnd, expected) or stop.is_set() or foreground() != original:
            return
        attempted = True
        if is_minimized(hwnd):
            restore_window(hwnd, 9)
            if stop.wait(.15):
                return
        if foreground() == original and app_binding(hwnd, expected) and not stop.is_set():
            accepted = activate(hwnd)
            detail = ("Activation requested but focus was not confirmed." if accepted else
                      "Windows declined the foreground request.")
        # Only a subsequent foreground read can authorize dependent input.

    timeout = f"Windows didn't focus {goal.payload[2]}."
    try:
        return verify(opened, stop, timeout, 8)
    except RuntimeError as exc:
        if str(exc) != timeout:
            raise
        raise RuntimeError(f"{timeout} {detail} Select its window and retry.") from None


def _run_sequence(goals, stop, progress, *, turn=None, inverses=None):
    def verify(*args):
        with turn.span("verification") if turn else nullcontext():
            return observe(*args)
    current = None
    for i,goal in enumerate(goals):
        if stop.is_set():
            raise RuntimeError("Stopped.")
        progress(i,"Windows",None)
        op,arg,*binding = goal.payload
        if i and goals[i-1].payload[0] in decision_router.DISPATCH_PROVEN_OPS:
            raise RuntimeError("Effect unverified. Dependent steps stopped.")
        if op=="visit":
            run_direct(goal,stop)
            current = None
        elif op=="open":
            name = binding[0].lower()
            expected = KNOWN_EXES.get(name)
            if expected:
                current = launch_verified(goal, expected, stop, verify)
            else:
                run_direct(goal,stop)
                current = None
        else:
            if not binding[0] and not current:
                raise RuntimeError("No verified window for this step.")
            hwnd,bound = binding if binding[0] else current
            def check():
                if stop.is_set() or foreground()!=hwnd or identity(hwnd)[:2]!=bound:
                    raise RuntimeError("Focus or document changed. I stopped.")
            if op=="minimize":
                check()
                if executable(bound)!=arg:
                    raise RuntimeError("The named app changed.")
                Mouse(hwnd,stop,time.monotonic()+2).check()
                if not restore_window(hwnd,6):  # SW_MINIMIZE
                    raise RuntimeError("Windows rejected the minimize request.")
                verify(lambda:is_minimized(hwnd),stop,"Minimize not confirmed.")
                current = None
            elif op=="refresh":
                check()
                if executable(bound) not in BROWSERS.values():
                    raise RuntimeError("Focus a browser tab to refresh it.")
                run_direct(Goal("Windows","Refresh",("press","ctrl+r",hwnd,bound)),stop,require_focus=True)
            elif op=="playback":
                from app import live_youtube
                check()
                if executable(bound) not in BROWSERS.values():
                    raise RuntimeError("Focus YouTube in a supported browser.")
                live_youtube.playback(hwnd, arg, stop, check)
            elif op=="window_state":
                check()
                zoom = arg == "maximize"
                if bool(is_maximized(hwnd)) != zoom:
                    if not restore_window(hwnd, 3 if zoom else 9):
                        raise RuntimeError("Window state change rejected.")
                    verify(lambda: bool(is_maximized(hwnd)) == zoom, stop, "Window state unconfirmed.")
            elif op=="close_tab":
                check()
                if executable(bound) not in BROWSERS.values():
                    raise RuntimeError("Focus a browser tab first.")
                count = tab_count(hwnd)
                if count < 2:
                    raise RuntimeError("Cannot confirm multiple tabs. Left the window open.")
                check()
                run_direct(Goal("Windows","Close tab",("press","ctrl+w",hwnd,bound)),stop,require_focus=True)
                verify(lambda: tab_count(hwnd)==count-1,stop,"Tab close unconfirmed. Check the browser.")
            elif op=="form":
                from app import live_forms
                check()
                live_forms.apply(arg,hwnd,stop,verify)
            elif op=="navigate":
                check()
                inverse = interface.apply(arg,hwnd,stop)
                if inverse and inverses is not None:
                    inverses.append(inverse)
            elif op=="browser_visit":
                check()
                browser_visit(hwnd,bound,arg,stop)
            elif op=="youtube":
                from app import live_youtube
                check()
                if executable(bound) not in BROWSERS.values():
                    raise RuntimeError("Focus a supported browser.")
                live_youtube.execute(hwnd,bound,arg,stop,browser_visit)
            elif op=="focus":
                run_direct(goal,stop)
            else:
                if i==0 and foreground()!=hwnd:
                    # Only the controller may temporarily cover the bound app.
                    if identity(foreground())[0]!=os.getpid() or capture_target()!=(hwnd,bound):
                        raise RuntimeError("Foreground changed. I stopped.")
                    run_direct(Goal("Windows","Focus",("focus","",hwnd,bound)),stop)
                check()
                if op=="collection":
                    windows_collection.apply_edit(arg,stop,verify=verify)
                elif op=="close":
                    if _hwnd_pid(hwnd) == os.getpid():
                        raise RuntimeError("Cannot close AakashDive UI.")
                    Mouse(hwnd,stop,time.monotonic()+2).check()
                    check()
                    if not post_message(hwnd,0x0010,0,0):
                        raise RuntimeError("Windows rejected the close request.")
                    verify(lambda:not is_window(hwnd),stop,"Close requested. Check for a save prompt.")
                    current = None
                elif op=="tab":
                    if executable(bound) not in {"notepad.exe",*BROWSERS.values()}:
                        raise RuntimeError("New tabs require Notepad or a supported browser.")
                    count = observe(lambda:tab_count(hwnd),stop,"Can't verify tabs in this window.")
                    run_direct(Goal("Windows","New tab",("press","ctrl+t",hwnd,bound)),stop,require_focus=True)
                    verify(lambda:tab_count(hwnd)==count+1,stop,"New tab was not confirmed. Check the app.")
                elif op=="incognito":
                    if executable(bound) not in BROWSERS.values():
                        raise RuntimeError("Incognito windows require a supported browser.")
                    new_hwnd, new_bound, _confirmed = _open_incognito_window(hwnd, bound, stop, tor=(arg == "tor"))
                    hwnd, bound = new_hwnd, new_bound
                else:
                    note = executable(bound)=="notepad.exe"
                    if op in ("list","append") and not note:
                        raise RuntimeError("Put the cursor in a Notepad document for list edits.")
                    if note and op in ("type","list","append"):
                        field = u.GetFocusedControl()
                        before = editor_text(field)
                        if op=="list" and before:
                            raise RuntimeError("Open a new tab for a fresh list or say append.")
                        if op=="append" and before:
                            run_direct(Goal("Windows","End",("press","ctrl+end",hwnd,bound)),stop,require_focus=True)
                            arg = "\n"+arg
                        if editor_text(field)!=before:
                            raise RuntimeError("The draft changed.")
                    inverse = run_direct(Goal("Windows",goal.title,(op,arg,hwnd,bound)),stop,require_focus=True)
                    if inverses is not None and isinstance(inverse,selection_restore.Inverse):
                        inverses.append(inverse)
                    if note and op in ("type","list","append"):
                        def written():
                            after = editor_text(field)
                            if op!="type":
                                return after==before+arg
                            return len(after)==len(before)+len(arg) and any(
                                after[:j]+after[j+len(arg):]==before for j in range(len(before)+1)
                                if after.startswith(arg,j))
                        verify(written,stop,"Edit unconfirmed. Check the draft before retrying.")
            if op not in ("close","minimize"):
                fresh = identity(hwnd)[:2]
                if foreground()!=hwnd or fresh[0]!=bound[0] or stop.is_set():
                    raise RuntimeError("The foreground app changed.")
                current = hwnd,fresh
        progress(i,"Windows",True)
    return current


def run_sequence(goals, stop, progress, *, trace=None, turn=None):
    """Execute a bound sequence, optionally traced with an "actuation" span that
    carries the turn ID and source timestamp.  Default None is a no-op and leaves
    existing call sites and tests unchanged."""
    if turn is None and trace is not None:
        turn = trace.begin_turn()
    if turn is None:
        return _run_sequence(goals, stop, progress)
    with turn.span("actuation"):
        return _run_sequence(goals, stop, progress, turn=turn)


def goals_to_proposals(goals, observation, target_tag):
    """Convert deterministic goals into versioned proposals bound to one observation.

    `target_tag` is an opaque tag or a callable(goal) -> tag. Goal payloads stay
    private to the executor; proposals carry only op names and opaque tags, bound
    to the captured window, process instance, document and observation revision.
    """
    result = []
    for goal in goals:
        tag = target_tag(goal) if callable(target_tag) else target_tag
        result.append(decision_router.proposal_from_goal(goal, observation, tag))
    return tuple(result)


def _goal_target(goal, current):
    """Private binding: the (hwnd, bound) a goal acts on, or (None, None)."""
    if goal.payload[0]=="open" or len(goal.payload)<4:
        return None, None
    hwnd, bound = goal.payload[2], goal.payload[3]
    if hwnd:
        return hwnd, bound
    return current if current else (None, None)


def run_routed(goals, stop, progress, *, trace=None, turn=None, epoch=0,
               observer=None, dispatch=None, readback=None, approved_targets=None, inverses=None):
    """Run rules through one guarded writer. Injected dispatch has no implicit readback."""
    if turn is None and trace is not None:
        turn = trace.begin_turn()
    turn_id = int(re.sub(r"\D", "", turn.id) or 0) if turn else 0
    observer = observer or WindowObserver()
    receipts = []
    current = None
    for i, goal in enumerate(goals):
        if stop.is_set():
            raise RuntimeError("Stopped.")
        progress(i, "Windows", None)
        op, arg = goal.payload[:2]
        hwnd, bound = _goal_target(goal, current)
        if op in ("open","visit"):
            # Opening an app has no prior window. Bind to its approved app ID.
            tag = decision_router.opaque_tag("app", arg)
            snap = Snapshot(0, 0, 0, turn_id, epoch, tag, "", "", "", False)
            fresh = snap
        else:
            if not hwnd or not bound:
                raise RuntimeError("No verified window for this step.")
            snap = observer.snapshot(hwnd, turn=turn_id, epoch=epoch)
            if approved_targets is not None and i in approved_targets and approved_targets[i] != snap.target_tag:
                raise RuntimeError("Target changed since planning.")
            goal = Goal(goal.app, goal.title, (op, arg, hwnd, bound))
        observation = decision_router.observe(turn_id, epoch, snap)
        proposal = decision_router.suggest(observation, {(op, snap.target_tag)},
                                            pending=[(goal, snap.target_tag)])
        if op not in ("open","visit"):
            fresh = observer.snapshot(hwnd, turn=turn_id, epoch=epoch)
        verdict = decision_router.validate(proposal, fresh, decision_router.permit_for(proposal))
        if isinstance(verdict, decision_router.Block):
            raise RuntimeError(f"Step blocked ({verdict.reason}). New decision required.")

        confirmed = None
        def emit(step, token):
            nonlocal current, confirmed
            if dispatch is not None:
                dispatch(goal, token)
                return
            # Preserve native preconditions and actual app-specific readbacks.
            verified_selection = []
            current = _run_sequence((goal,), token, lambda *_: None, turn=turn, inverses=verified_selection)
            if verified_selection and inverses is not None and i==len(goals)-1:
                inverses.extend(verified_selection)
            if (op in ("tab", "incognito", "close", "minimize", "focus", "restore_selection", "collection", "browser_visit", "form", "youtube",
                       "playback", "window_state", "close_tab")
                    or (op=="navigate" and arg.direction) or verified_selection or (op == "open" and current)
                    or (op in ("list", "append", "type") and executable(bound) == "notepad.exe")):
                confirmed = step.proposal.expected_effect

        with turn.span("actuation") if turn else nullcontext():
            record = decision_router.dispatch_once(verdict, stop, emit)
        if stop.is_set() or record.status == "blocked":
            raise RuntimeError("Stopped.")
        change = readback(goal, record) if readback else confirmed
        receipt = decision_router.reconcile(record, change)
        receipts.append(receipt)
        if not decision_router.chain_allows(receipt):
            current = None
            if i+1 < len(goals) or op not in (*decision_router.DISPATCH_PROVEN_OPS, "open", "visit", "type", "navigate", "refresh", *NAV_ROLES):
                raise RuntimeError("Effect unverified. Dependent steps stopped; check the app before retrying.")
        elif dispatch is not None and hwnd:
            current = hwnd, bound
        progress(i, "Windows", True)
    return current, tuple(receipts)


NAV_ROLES = {"chat":("ListItemControl","DataItemControl","TreeItemControl"),
             "item":("ListItemControl","DataItemControl","TreeItemControl","MenuItemControl"),
             "link":("HyperlinkControl",), "select_tab":("TabItemControl",)}


def matches_control(c, op, arg):
    if op in NAV_ROLES and c.ControlTypeName not in NAV_ROLES[op]:
        return False
    name = c.Name.strip().casefold()
    if op=="chat":
        name = re.split(r"[\r\n,]",name,maxsplit=1)[0].strip()
    return name==arg.casefold() and c.IsEnabled and not c.IsOffscreen


def run_direct(goal, stop, *, require_focus=False):
    try:
        return _run_direct_impl(goal, stop, require_focus=require_focus)
    except Exception as exc:
        if stop.is_set():
            raise
        if _is_uia_com_error(exc):
            raise RuntimeError("Window automation disconnected transiently.") from exc
        raise


def _run_direct_impl(goal, stop, *, require_focus=False):
    def check():
        if stop.is_set() or time.monotonic()>deadline:
            raise RuntimeError("Stopped.")
    deadline = time.monotonic()+12
    check()
    if goal.payload[0]=="visit":
        url = website(goal.payload[1])
        check()
        os.startfile(url)
        return
    if goal.payload[0]=="open":
        os.startfile("shell:AppsFolder\\"+goal.payload[1])
        return
    op, arg, hwnd, bound = goal.payload
    if identity(hwnd)[:2]!=bound:
        raise RuntimeError("Window changed since preview.")
    if require_focus and foreground()!=hwnd:
        raise RuntimeError("Foreground changed. I stopped.")
    check()
    if is_minimized(hwnd):
        user.ShowWindowAsync(hwnd, 9)
        stop.wait(.25)
    check()
    if not require_focus and foreground()!=hwnd and not activate(hwnd) and foreground()!=hwnd:
        check()
        u.ControlFromHandle(hwnd).SetFocus()
    for _ in range(20):
        if foreground()==hwnd:
            break
        check()
        stop.wait(.05)
    if not require_focus:
        stop.wait(.08)
    check()
    mouse = Mouse(hwnd, stop, deadline)
    if mouse.bound[:2]!=bound:
        raise RuntimeError("Window changed during activation.")
    if op=="restore_selection":
        if not isinstance(arg,selection_restore.Inverse):
            raise RuntimeError("No previous selection.")
        nodes = (c for c,_ in u.WalkControl(u.ControlFromHandle(hwnd),maxDepth=18))
        selection_restore.restore(arg,nodes,lambda:WindowObserver().snapshot(hwnd),mouse.check)
    elif op=="click" or op in NAV_ROLES:
        if op=="chat" and executable(bound)!="whatsapp.exe":
            raise RuntimeError("The chat window changed.")
        for attempt in range(3):
            matches = []
            for c, depth in u.WalkControl(u.ControlFromHandle(hwnd), maxDepth=18):
                check()
                if matches_control(c,op,arg):
                    matches.append(c)
                    if len(matches)>1:
                        break
            if len(matches)==1:
                break
            if attempt < 2:
                stop.wait(.1*(attempt+1))
        if len(matches)!=1:
            raise RuntimeError("Need one visible control with that exact accessible name.")
        c = matches[0]
        prior = selection_restore.before_click(c) if op in ("chat","select_tab","item") else None
        point = (c.BoundingRectangle.xcenter(), c.BoundingRectangle.ycenter())
        mouse.glide(point)
        if not matches_control(c,op,arg) or (c.BoundingRectangle.xcenter(), c.BoundingRectangle.ycenter())!=point:
            raise RuntimeError("Target changed before click.")
        mouse.press()
        if prior and not stop.is_set():
            return selection_restore.after_click(c,prior,WindowObserver().snapshot(hwnd).target_tag)
    elif op=="scroll":
        from app.scroll_context import ScrollCommand, resolve_scroll_target
        from app.scroll_profiles import ease_wheel_deltas, select_scroll_profile

        direction = "up" if arg.lower().startswith("up") else "down"
        exe = executable(bound)
        title = bound[1] if len(bound) > 1 else ""
        s_target = resolve_scroll_target(
            ScrollCommand(direction=direction),
            hwnd=hwnd,
            app_exe=exe,
            window_title=title,
        )
        profile = select_scroll_profile(
            app_exe=exe,
            window_title=title,
            goal=arg,
            norm_x=round(s_target.fx * 1000),
            direction=direction,
            section=s_target.section,
        )
        if profile.mode == "key" and profile.key:
            keys = chord(profile.key)
            events = [
                Input(1, Payload(key=KeyboardInput(key=k, flags=f)))
                for f, seq in ((0, keys), (2, reversed(keys)))
                for k in seq
            ]
            mouse.check()
            emit(*events)
        else:
            px, py = compute_scroll_point(mouse.bound[2], s_target)
            mouse.glide((px, py))
            total_delta = profile.total_notches * (120 if direction == "up" else -120)
            deltas = ease_wheel_deltas(total_delta, profile.steps)
            for idx, delta in enumerate(deltas):
                check()
                mouse.check(mouse.last)
                emit(Input(0, Payload(mouse=MouseInput(data=int(delta) & 0xFFFFFFFF, flags=0x800))))
                if idx + 1 < len(deltas) and profile.interval_ms > 0:
                    stop.wait(profile.interval_ms / 1000.0)
    elif op=="press":
        keys = chord(arg)
        events = [Input(1,Payload(key=KeyboardInput(key=k,flags=f)))
                  for f,seq in [(0,keys),(2,reversed(keys))] for k in seq]
        mouse.check()
        emit(*events)
    elif op in ("type","list","append"):
        field = u.GetFocusedControl()
        if not field or field.IsPassword or field.ControlTypeName not in ("EditControl","DocumentControl"):
            raise RuntimeError("Focus a non-password text editor first.")
        for ch in arg:
            if not field.HasKeyboardFocus or field.IsPassword:
                raise RuntimeError("Text focus changed.")
            if field.ControlTypeName=="DocumentControl":
                # Modern Notepad changes its title to the first line while typing.
                current = identity(hwnd)
                if (current[0]==bound[0] and current[2]==mouse.bound[2] and current!=mouse.bound
                        and executable(bound)=="notepad.exe" and field.HasKeyboardFocus):
                    mouse.bound = current
            data = ch.encode("utf-16-le")
            events = [Input(1,Payload(key=KeyboardInput(scan=int.from_bytes(data[i:i+2],"little"),flags=f)))
                      for i in range(0,len(data),2) for f in (4,6)]
            if ch=="\n":
                events = [Input(1,Payload(key=KeyboardInput(key=13,flags=f))) for f in (0,2)]
            mouse.check()
            emit(*events)
            stop.wait(.004)
