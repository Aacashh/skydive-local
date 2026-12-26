"""Zero-GPU clarifying question gate and interactive follow-up resolver.

Pure Python stdlib, CPU-only (<5 ms per call). Intercepts only:
  - Case A: Garbled / low-coherence ASR transcripts (fuzzy/phonetic match to
    known apps or common UI phrases, or short incoherent utterances with no
    recognizable action verb, URL, or app/window target).
  - Case B: Ambiguous app/scope commands (e.g. generic "search for X" with no
    browser/chat focused, "open settings" inside a browser, "new chat" outside
    a chat app, or browser tab/refresh commands on Desktop with >1 browser open).

Unambiguous commands always return ``None`` immediately.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import time
from typing import Any, Optional, Sequence, Tuple

__all__ = [
    "Clarification",
    "PendingClarification",
    "assess_command",
    "resolve_clarification",
]

# Known apps: (canonical display name, exe stems / aliases, rewrite verb phrase)
_KNOWN_APPS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("Brave", ("brave", "brave browser", "brave.exe"), "Open Brave browser"),
    ("Chrome", ("chrome", "google chrome", "chrome.exe"), "Open Google Chrome"),
    ("Edge", ("edge", "microsoft edge", "msedge", "msedge.exe"), "Open Microsoft Edge"),
    ("Firefox", ("firefox", "mozilla firefox", "firefox.exe"), "Open Firefox"),
    ("WhatsApp", ("whatsapp", "what's app", "whats app", "what's up", "whatsapp.exe", "whatsapp.root.exe"), "Open WhatsApp"),
    ("ChatGPT", ("chatgpt", "chat gpt", "chatgpt.exe"), "Open ChatGPT"),
    ("Notepad", ("notepad", "note pad", "notepad.exe"), "Open Notepad"),
    ("Settings", ("settings", "windows settings", "system settings", "systemsettings.exe"), "Open Windows Settings"),
    ("YouTube", ("youtube", "you tube"), "Open YouTube"),
    ("Explorer", ("explorer", "file explorer", "explorer.exe"), "Open File Explorer"),
    ("Paint", ("paint", "ms paint", "mspaint", "mspaint.exe"), "Open Paint"),
    ("Calculator", ("calculator", "calc", "calculatorapp.exe"), "Open Calculator"),
    ("Discord", ("discord", "discord.exe"), "Open Discord"),
    ("Slack", ("slack", "slack.exe"), "Open Slack"),
    ("Telegram", ("telegram", "telegram.exe"), "Open Telegram"),
    ("Teams", ("teams", "ms-teams.exe", "teams.exe"), "Open Teams"),
    ("Spotify", ("spotify", "spotify.exe"), "Open Spotify"),
    ("VS Code", ("vs code", "vscode", "code", "code.exe", "visual studio code"), "Open VS Code"),
    ("Terminal", ("terminal", "powershell", "cmd", "windowsterminal.exe"), "Open Terminal"),
)

_BROWSER_MAP: dict[str, str] = {
    "brave.exe": "Brave",
    "brave": "Brave",
    "chrome.exe": "Chrome",
    "chrome": "Chrome",
    "google chrome": "Chrome",
    "msedge.exe": "Edge",
    "msedge": "Edge",
    "edge": "Edge",
    "microsoft edge": "Edge",
    "firefox.exe": "Firefox",
    "firefox": "Firefox",
    "mozilla firefox": "Firefox",
    "vivaldi.exe": "Vivaldi",
    "vivaldi": "Vivaldi",
    "opera.exe": "Opera",
    "opera": "Opera",
}

_CHAT_MAP: dict[str, str] = {
    "whatsapp.exe": "WhatsApp",
    "whatsapp.root.exe": "WhatsApp",
    "whatsapp": "WhatsApp",
    "chatgpt.exe": "ChatGPT",
    "chatgpt": "ChatGPT",
    "discord.exe": "Discord",
    "discord": "Discord",
    "slack.exe": "Slack",
    "slack": "Slack",
    "telegram.exe": "Telegram",
    "telegram": "Telegram",
    "teams.exe": "Teams",
    "ms-teams.exe": "Teams",
    "teams": "Teams",
}

_SHELL_EXES = frozenset({
    "",
    "desktop",
    "unknown",
    "explorer.exe",
    "explorer",
    "progman",
    "workerw",
    "shell_traywnd",
    "shell_secondarytraywnd",
})

# Phonetic/edit-distance targets for common garbled ASR phrases.
# Tuple: (match phrases, suggested rewrite, display question label)
_FUZZY_TARGETS: Tuple[Tuple[Tuple[str, ...], str, str], ...] = (
    (("brave browser", "open brave browser", "brave"), "Open Brave browser", "Open Brave browser"),
    (("whatsapp", "open whatsapp"), "Open WhatsApp", "Open WhatsApp"),
    (("chatgpt", "open chatgpt"), "Open ChatGPT", "Open ChatGPT"),
    (("notepad", "open notepad"), "Open Notepad", "Open Notepad"),
    (("youtube", "open youtube"), "Open YouTube", "Open YouTube"),
    (("file explorer", "open explorer"), "Open File Explorer", "Open File Explorer"),
    (("windows settings", "open settings"), "Open Windows Settings", "Open Windows Settings"),
    (("explore tab", "go to explore tab", "go to the explore tab", "export tab", "explore"), "Go to the Explore tab", "Go to the Explore tab"),
    (("go back",), "Go back", "Go back"),
    (("new tab",), "New tab", "New tab"),
    (("refresh", "refresh page", "refresh the page"), "Refresh the page", "Refresh the page"),
    (("scroll down",), "Scroll down", "Scroll down"),
    (("scroll up",), "Scroll up", "Scroll up"),
    (("incognito", "incognito tab", "open incognito", "open incognito tab"), "Open an incognito tab", "Open an incognito tab"),
)

# Valid desktop action verbs that indicate intentional commands.
_ACTION_VERBS = frozenset({
    "open", "launch", "start", "run", "close", "quit", "exit", "kill",
    "focus", "switch", "bring", "show", "hide", "go", "navigate", "visit",
    "browse", "click", "double", "right", "triple", "tap", "press", "hit",
    "push", "type", "write", "enter", "input", "paste", "copy", "cut",
    "undo", "redo", "save", "delete", "remove", "clear", "erase", "select",
    "highlight", "search", "find", "lookup", "look", "scroll", "swipe",
    "zoom", "back", "forward", "refresh", "reload", "minimize", "minimise",
    "maximize", "maximise", "restore", "snap", "pin", "unpin", "play",
    "pause", "resume", "stop", "mute", "unmute", "volume", "louder",
    "quieter", "send", "reply", "message", "text", "call", "draft", "note",
    "draw", "paint", "sketch", "illustrate", "doodle", "introduce", "compose",
    "dictate", "rewrite", "polish", "calculate", "compute", "solve", "remember",
    "forget", "recall", "fill", "check", "uncheck", "toggle", "enable",
    "disable", "turn", "set", "change", "edit", "rename", "create", "add",
    "new", "take", "screenshot", "capture", "download", "upload", "share",
    "print", "drag", "drop", "hover", "move", "wait", "read", "explain",
    "describe", "summarize", "list", "help", "repeat", "cancel", "skip",
    "next", "previous", "prev", "lock", "unlock", "sleep", "restart",
    "shut", "sign", "log", "login", "logout", "submit", "confirm", "apply",
    "continue", "follow", "unfollow", "like", "subscribe", "bookmark",
    "download", "install", "uninstall", "update", "replace", "actually",
})

# Single short UI control nouns that are valid standalone commands.
_UI_NOUNS = frozenset({
    "settings", "home", "explore", "inbox", "chats", "chat", "tabs", "tab",
    "menu", "file", "edit", "view", "history", "downloads", "bookmarks",
    "extensions", "profile", "account", "notifications", "search", "top",
    "bottom", "up", "down", "left", "right", "submit", "continue", "confirm",
    "apply", "done", "cancel", "back", "forward", "refresh", "reload",
    "incognito", "private", "inprivate", "comments", "sidebar", "feed", "tweets",
    "yes", "no", "yeah", "yep", "nope", "sure", "ok", "okay", "thanks",
})

_CANCEL_WORDS = frozenset({
    "no", "nope", "nah", "cancel", "never mind", "nevermind", "skip",
    "stop", "forget it", "leave it", "nothing", "abort", "none",
})

_CONFIRM_WORDS = frozenset({
    "yes", "yeah", "yep", "yup", "correct", "sure", "do it", "right",
    "exactly", "please do", "go ahead", "affirmative", "that one", "ya",
})

_ORDINALS = {
    "first": 0, "first one": 0, "1": 0, "one": 0, "option 1": 0, "the first": 0, "the first one": 0,
    "second": 1, "second one": 1, "2": 1, "two": 1, "option 2": 1, "the second": 1, "the second one": 1,
    "third": 2, "third one": 2, "3": 2, "three": 2, "option 3": 2, "the third": 2, "the third one": 2,
}

_URL_RE = re.compile(
    r"(?:https?://\S+|\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|org|net|io|ai|edu|gov|co|in|uk|dev|app|gg|me|tv|xyz)\b)",
    re.I,
)
_SEARCH_RE = re.compile(
    r"^(?:please[, ]+)?(?:search|find|look up)(?:\s+(?P<target>[a-z0-9 ._-]+?))?\s+(?:for|about)\s+(?P<query>.+?)[.!?]*$",
    re.I,
)
_SEARCH_BARE_RE = re.compile(
    r"^(?:please[, ]+)?search\s+(?P<query>.+?)[.!?]*$",
    re.I,
)
_SEARCH_IN_RE = re.compile(
    r"^(?:please[, ]+)?(?:search|find|look up)\s+(?:in|on)\s+(?P<target>[a-z0-9 ._-]+?)(?:\s+for\s+(?P<query>.+))?[.!?]*$",
    re.I,
)
_SETTINGS_RE = re.compile(
    r"^(?:please[, ]+)?(?:(?:open|go to|show)(?:\s+the)?\s+)?settings[.!?]*$",
    re.I,
)
_CHAT_SCOPE_RE = re.compile(
    r"^(?:please[, ]+)?(?:(?:open|go to|start|create)(?:\s+(?:a|the))?\s+(?:new\s+|(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|last|latest|top|previous|next)\s+)?chat|new\s+chat|check\s+(?:my\s+)?chats|open\s+chat)[.!?]*$",
    re.I,
)
_BROWSER_NAV_RE = re.compile(
    r"^(?:please[, ]+)?(?:refresh(?:\s+the\s+page|\s+page)?|reload(?:\s+the\s+page|\s+page)?|new\s+tab|next\s+tab|previous\s+tab|prev\s+tab|close\s+tab|go\s+back|go\s+forward)[.!?]*$",
    re.I,
)
_LEAD_FILLER_RE = re.compile(
    r"^(?:(?:please|hey|ok|okay|um|uh|ah|oh|i'm in|im in|i am in|open|launch|go to|goto|switch to|show|the|a|my)[, ]+)+",
    re.I,
)
_EXACT_VERB_PREFIX_RE = re.compile(
    r"^(?:open|go to|navigate(?: to)?|visit|scroll|click|double click|right click|search|find|remember|forget|refresh|reload|minimize|maximize|close|quit|type|press|play|pause|take a screenshot|switch to|focus|drag|select|copy|paste|undo|redo|save|delete|introduce|paint|sketch|illustrate|doodle|compose|dictate|rewrite|polish|reply|draft)\b",
    re.I,
)

# Sites/apps that make "search <site> for <X>" unambiguous.
_SEARCH_TARGET_WORDS = frozenset({
    "youtube", "google", "bing", "duckduckgo", "brave", "chrome", "edge",
    "firefox", "whatsapp", "chatgpt", "discord", "slack", "telegram",
    "teams", "spotify", "netflix", "amazon", "reddit", "twitter", "x",
    "github", "wikipedia", "maps", "gmail", "outlook", "explorer", "files",
    "windows", "settings", "web", "browser", "online", "internet", "ebay",
    "instagram", "linkedin", "tiktok", "twitch", "stack overflow",
})


@dataclass(frozen=True)
class Clarification:
    """A concise clarifying question produced before executing an action."""

    question: str
    original_goal: str
    candidates: Tuple[str, ...] = ()
    suggested_rewrite: str = ""
    reason: str = ""


@dataclass(frozen=True)
class PendingClarification:
    """Active clarification awaiting a short voice/text follow-up."""

    clarification: Clarification
    created_at: float
    ttl_s: float = 30.0


def _clean_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def _normalize(text: str) -> str:
    t = (text or "").casefold().replace("’", "'")
    t = re.sub(r"[^a-z0-9'. ]+", " ", t)
    return " ".join(t.split()).strip(" .!?,")


def _strip_filler(norm: str) -> str:
    stripped = _LEAD_FILLER_RE.sub("", norm).strip()
    return stripped or norm


def _skeleton(text: str) -> str:
    """Compact phonetic consonant skeleton for noisy ASR matching."""
    t = re.sub(r"[^a-z]", "", (text or "").casefold())
    if not t:
        return ""
    t = t.replace("ph", "f").replace("ck", "k").replace("qu", "k").replace("q", "k")
    t = t.replace("x", "ks").replace("z", "s").replace("d", "t").replace("c", "k")
    t = t.replace("ow", "o").replace("w", "v").replace("p", "b")
    # Remove vowels except an initial vowel to keep words like "explore"/"exportable" aligned.
    head = t[0]
    tail = re.sub(r"[aeiouy]+", "", t[1:])
    s = head + tail
    # Collapse consecutive duplicate characters.
    return re.sub(r"(.)\1+", r"\1", s)


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _truncate_words(text: str, max_words: int = 14) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:-") + "?"


def _short_quote(text: str, max_words: int = 4) -> str:
    clean = text.strip().rstrip(".!?,")
    words = clean.split()
    if len(words) > max_words:
        return " ".join(words[:max_words])
    return clean


def _window_entry_exe(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip().casefold()
    exe = getattr(entry, "exe", "") or ""
    return str(exe).strip().casefold()


def _window_entry_title(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip().casefold()
    title = getattr(entry, "title", "") or ""
    return str(title).strip().casefold()


def _canonical_known_alias_set(installed_apps: Sequence[str] = ()) -> set[str]:
    names: set[str] = set()
    for canon, aliases, _ in _KNOWN_APPS:
        names.add(canon.casefold())
        for a in aliases:
            names.add(a.casefold())
            names.add(a.casefold().removesuffix(".exe"))
    for app in installed_apps:
        s = _normalize(str(app))
        if s:
            names.add(s)
    return names


def _classify_open_windows(open_windows: Sequence[Any]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return unique (open_browsers, open_chat_apps) preserving discovery order."""
    browsers: list[str] = []
    chats: list[str] = []
    for entry in open_windows or ():
        exe = _window_entry_exe(entry)
        title = _window_entry_title(entry)
        for key in (exe, exe.removesuffix(".exe"), title):
            if not key:
                continue
            b = _BROWSER_MAP.get(key)
            if b and b not in browsers:
                browsers.append(b)
            c = _CHAT_MAP.get(key)
            if c and c not in chats:
                chats.append(c)
        # Substring fallback for window titles like "Google Chrome - New Tab"
        if title:
            for k, b in _BROWSER_MAP.items():
                if len(k) >= 4 and k in title and b not in browsers:
                    browsers.append(b)
            for k, c in _CHAT_MAP.items():
                if len(k) >= 5 and k in title and c not in chats:
                    chats.append(c)
    return tuple(browsers), tuple(chats)


def _match_foreground_browser(app_exe: str, window_title: str) -> Optional[str]:
    exe = (app_exe or "").strip().casefold()
    if exe in _BROWSER_MAP:
        return _BROWSER_MAP[exe]
    stem = exe.removesuffix(".exe")
    if stem in _BROWSER_MAP:
        return _BROWSER_MAP[stem]
    title = (window_title or "").strip().casefold()
    for k, name in _BROWSER_MAP.items():
        if len(k) >= 4 and k in title and exe in ("", "unknown"):
            return name
    return None


def _is_chat_app(app_exe: str, window_title: str) -> bool:
    exe = (app_exe or "").strip().casefold()
    if exe in _CHAT_MAP or exe.removesuffix(".exe") in _CHAT_MAP:
        return True
    title = (window_title or "").strip().casefold()
    return any(k in title for k in ("whatsapp", "chatgpt", "discord", "slack", "telegram", "teams"))


def _is_search_capable_fg(app_exe: str, window_title: str) -> bool:
    return (
        _match_foreground_browser(app_exe, window_title) is not None
        or _is_chat_app(app_exe, window_title)
        or (app_exe or "").strip().casefold() in ("spotify.exe", "systemsettings.exe")
    )


def _is_shell_or_desktop(app_exe: str, window_title: str) -> bool:
    exe = (app_exe or "").strip().casefold()
    if exe in _SHELL_EXES:
        return True
    title = (window_title or "").strip().casefold()
    return title in ("program manager", "desktop")


def _query_memory_preference(
    memory_retriever,
    goal: str,
    *,
    app_exe: str = "",
    window_title: str = "",
    slot_hints: Sequence[str] = (),
) -> Optional[str]:
    """Return a preferred app/value from memory if one exists for the given slot hints."""
    if memory_retriever is None or not hasattr(memory_retriever, "retrieve"):
        return None
    try:
        res = memory_retriever.retrieve(
            goal,
            app_exe=app_exe,
            window_title=window_title,
            allow_personal=True,
        )
    except Exception:
        return None
    hints_cf = tuple(h.casefold() for h in slot_hints)
    for scored in getattr(res, "items", ()) or ():
        item = getattr(scored, "item", None)
        if item is None:
            continue
        if getattr(item, "kind", "") != "preference":
            continue
        slot = str(getattr(item, "slot_key", "")).casefold()
        val = str(getattr(item, "value", "")).strip()
        if not val:
            continue
        if not hints_cf or any(h in slot for h in hints_cf):
            return val
    # Fallback: check formatted lines like "[pref] pref.browser=brave"
    for line in getattr(res, "lines", ()) or ():
        low = str(line).casefold()
        if "[pref]" in low and "=" in low:
            slot_part, _, val_part = low.partition("=")
            if not hints_cf or any(h in slot_part for h in hints_cf):
                val = val_part.strip()
                if val:
                    return val
    return None


def _fuzzy_asr_match(
    clean: str,
    norm: str,
    installed_apps: Sequence[str] = (),
) -> Optional[Clarification]:
    """Detect phonetically/edit-distance garbled app or UI phrases."""
    # Exact match to any known clean phrase/alias -> never flag as garbled!
    known_exact = _canonical_known_alias_set(installed_apps)
    core = _strip_filler(norm)
    if core in known_exact or norm in known_exact:
        return None
    if _URL_RE.search(clean):
        return None

    words = norm.split()
    core_words = core.split()
    if len(words) > 6:
        return None

    # Exact canonical UI commands are never garbled.
    for phrases, _, _ in _FUZZY_TARGETS:
        if norm in phrases or core in phrases:
            return None

    # If the utterance starts with a clear verb and has a real multi-word object
    # (e.g. "Click on Drake's video", "Search YouTube for Drake", "Go to the business tab"),
    # skip fuzzy matching so genuine UI navigation never gets rewritten to an unrelated app.
    if words and words[0] in _ACTION_VERBS:
        if len(core_words) >= 2 and core_words[0] in _KNOWN_APP_WORDS:
            return None
        if len(core_words) >= 2 and (set(core_words) & _UI_NOUNS):
            return None
        if words[0] in ("click", "double", "right", "type", "write", "enter", "search", "find", "remember", "forget", "scroll", "play", "pause", "minimize", "maximize", "close", "press", "hit", "copy", "paste", "save", "delete", "select", "drag", "draw", "note", "calculate", "fill", "refresh", "reload", "send", "reply"):
            return None

    # Check phonetic + edit distance against curated fuzzy targets.
    norm_sk = _skeleton(norm)
    core_sk = _skeleton(core)
    best: Optional[Tuple[float, str, str]] = None

    for phrases, rewrite, label in _FUZZY_TARGETS:
        for phrase in phrases:
            # Skip short single-word targets when comparing long phrases unless close.
            if len(phrase) <= 5 and abs(len(core) - len(phrase)) > 2:
                continue
            phrase_core = _strip_filler(phrase)
            p_sk = _skeleton(phrase)
            pc_sk = _skeleton(phrase_core)
            scores = [
                _sim(norm, phrase),
                _sim(core, phrase_core),
            ]
            if len(norm_sk) >= 4 and len(p_sk) >= 4:
                scores.append(_sim(norm_sk, p_sk))
            if len(core_sk) >= 4 and len(pc_sk) >= 4:
                scores.append(_sim(core_sk, pc_sk))
            # Check individual token alignment for multi-word targets like "Brave browser"
            # vs "Open, Drew Brozo" or "Bree, bro" (both tokens must align meaningfully).
            if " " in phrase_core and len(core_words) >= 2:
                pw = phrase_core.split()
                if len(pw) == 2 and len(core_words) >= 2:
                    t1_raw = _sim(core_words[0], pw[0])
                    t2_raw = _sim(core_words[1], pw[1])
                    t1_sk = _sim(_skeleton(core_words[0]), _skeleton(pw[0]))
                    t2_sk = _sim(_skeleton(core_words[1]), _skeleton(pw[1]))
                    s1 = max(t1_raw, t1_sk)
                    s2 = max(t2_raw, t2_sk)
                    if min(s1, s2) >= 0.55:
                        scores.append(0.5 * (s1 + s2))
            score = max(scores)
            # Tight threshold to avoid false positives on unrelated real words.
            # Require stronger match when the text isn't structurally close.
            if score >= 0.72:
                # Extra guard: don't match short real words like "open paint" to "open brave".
                if core in known_exact:
                    continue
                if best is None or score > best[0]:
                    best = (score, rewrite, label)

    # Also check installed_apps (only for "open ..." style short utterances).
    if words and words[0] in ("open", "launch", "start") and installed_apps and len(core_words) <= 3:
        for app in installed_apps:
            app_norm = _normalize(str(app))
            if not app_norm or app_norm == core or len(app_norm) < 4:
                continue
            score = max(_sim(core, app_norm), _sim(core_sk, _skeleton(app_norm)))
            if 0.74 <= score < 1.0:
                rewrite = f"Open {str(app).strip()}"
                if best is None or score > best[0]:
                    best = (score, rewrite, rewrite)

    if best is None:
        return None
    _, rewrite, label = best
    # Don't suggest rewriting to what the user essentially already said.
    if _normalize(rewrite) == norm:
        return None
    question = _truncate_words(f"Did you mean '{label}'?")
    return Clarification(
        question=question,
        original_goal=clean,
        candidates=(label,),
        suggested_rewrite=rewrite,
        reason="asr_fuzzy",
    )


_KNOWN_APP_WORDS = frozenset(
    tok
    for canon, aliases, _ in _KNOWN_APPS
    for tok in (canon.casefold(), *(a.casefold().removesuffix(".exe") for a in aliases))
    if " " not in tok
)


def _has_known_target(norm: str, open_windows: Sequence[Any], installed_apps: Sequence[str]) -> bool:
    tokens = set(norm.split())
    if tokens & _KNOWN_APP_WORDS:
        return True
    if tokens & _UI_NOUNS:
        return True
    for entry in open_windows or ():
        exe = _window_entry_exe(entry).removesuffix(".exe")
        title = _window_entry_title(entry)
        if exe and len(exe) >= 3 and exe in norm:
            return True
        if title and any(len(w) >= 4 and w in title for w in tokens):
            return True
    for app in installed_apps or ():
        an = _normalize(str(app))
        if an and len(an) >= 3 and (an == norm or an in norm):
            return True
    return False


def _assess_unclear_utterance(
    clean: str,
    norm: str,
    open_windows: Sequence[Any],
    installed_apps: Sequence[str],
) -> Optional[Clarification]:
    """Flag short utterances with no valid verb, URL, UI noun, or app/window match."""
    if not norm:
        return None
    words = norm.split()
    if len(words) > 4:
        return None
    if _URL_RE.search(clean):
        return None
    # Contains any recognizable action verb?
    if any(w in _ACTION_VERBS for w in words):
        return None
    # Contains any known app, UI control, open window, or installed app?
    if _has_known_target(norm, open_windows, installed_apps):
        return None
    # Pure number (e.g. "2", "42") could be a reply, not necessarily garbled.
    if all(w.isdigit() for w in words):
        return None

    quoted = _short_quote(clean, max_words=4)
    if len(quoted.split()) <= 2:
        question = f"Not sure what you meant by '{quoted}' — which app or action?"
    else:
        question = f"Which app or action? Heard '{quoted}'."
    return Clarification(
        question=_truncate_words(question, 14),
        original_goal=clean,
        reason="unclear_utterance",
    )


def _assess_ambiguous_scope(
    clean: str,
    *,
    app_exe: str,
    window_title: str,
    open_windows: Sequence[Any],
    memory_retriever=None,
) -> Optional[Clarification]:
    open_browsers, open_chats = _classify_open_windows(open_windows)
    fg_browser = _match_foreground_browser(app_exe, window_title)
    fg_chat = _is_chat_app(app_exe, window_title)
    fg_shell = _is_shell_or_desktop(app_exe, window_title)

    # 1) "open settings" / "settings" while a browser is focused.
    if _SETTINGS_RE.fullmatch(clean) and fg_browser:
        pref = _query_memory_preference(
            memory_retriever, clean, app_exe=app_exe, window_title=window_title,
            slot_hints=("settings",),
        )
        if pref:
            return None
        candidates = ("Windows Settings", f"{fg_browser} settings")
        return Clarification(
            question=_truncate_words(f"Windows Settings or {fg_browser} settings?"),
            original_goal=clean,
            candidates=candidates,
            reason="ambiguous_scope",
        )

    # 2) "search for <X>" / "search <X>" without naming an app/site.
    search_match = _SEARCH_RE.fullmatch(clean) or _SEARCH_IN_RE.fullmatch(clean)
    if search_match is not None:
        target_raw = (search_match.groupdict().get("target") or "").strip().casefold()
        # Already names a target app/site (e.g. "Search YouTube for Drake")?
        if target_raw and any(tok in _SEARCH_TARGET_WORDS for tok in target_raw.split()):
            return None
        if target_raw and _has_known_target(target_raw, open_windows, ()):
            return None
        if not fg_browser and not fg_chat and not _is_search_capable_fg(app_exe, window_title):
            pref = _query_memory_preference(
                memory_retriever, clean, app_exe=app_exe, window_title=window_title,
                slot_hints=("search_app", "search_engine", "browser", "messenger"),
            )
            if pref:
                return None
            candidates = tuple(dict.fromkeys((*open_browsers, *open_chats)))[:3]
            if len(candidates) >= 2:
                opts = " or ".join(candidates)
                return Clarification(
                    question=_truncate_words(f"Which app should I search in — {opts}?"),
                    original_goal=clean,
                    candidates=candidates,
                    reason="ambiguous_app",
                )
            if fg_shell:
                return Clarification(
                    question="Which app should I search in?",
                    original_goal=clean,
                    candidates=candidates,
                    reason="ambiguous_app",
                )
    elif _SEARCH_BARE_RE.fullmatch(clean):
        query_part = _SEARCH_BARE_RE.fullmatch(clean).group("query").strip().casefold()
        # Skip "search YouTube for ..." already handled above; skip single known targets.
        first_word = query_part.split()[0] if query_part else ""
        if first_word not in _SEARCH_TARGET_WORDS and not fg_browser and not fg_chat and not _is_search_capable_fg(app_exe, window_title):
            pref = _query_memory_preference(
                memory_retriever, clean, app_exe=app_exe, window_title=window_title,
                slot_hints=("search_app", "search_engine", "browser", "messenger"),
            )
            if pref:
                return None
            candidates = tuple(dict.fromkeys((*open_browsers, *open_chats)))[:3]
            if len(candidates) >= 2:
                opts = " or ".join(candidates)
                return Clarification(
                    question=_truncate_words(f"Which app should I search in — {opts}?"),
                    original_goal=clean,
                    candidates=candidates,
                    reason="ambiguous_app",
                )
            if fg_shell:
                return Clarification(
                    question="Which app should I search in?",
                    original_goal=clean,
                    candidates=candidates,
                    reason="ambiguous_app",
                )

    # 3) "open the Nth chat" / "new chat" when foreground is NOT a chat app.
    if _CHAT_SCOPE_RE.fullmatch(clean) and not fg_chat:
        pref = _query_memory_preference(
            memory_retriever, clean, app_exe=app_exe, window_title=window_title,
            slot_hints=("messenger", "chat_app"),
        )
        if pref:
            return None
        candidates = open_chats[:3] if open_chats else ("WhatsApp", "ChatGPT")
        if len(candidates) >= 2:
            opts = " or ".join(candidates)
            return Clarification(
                question=_truncate_words(f"Which app is that chat in — {opts}?"),
                original_goal=clean,
                candidates=candidates,
                reason="ambiguous_app",
            )
        return Clarification(
            question=_truncate_words(f"Did you mean {candidates[0]}?"),
            original_goal=clean,
            candidates=candidates,
            reason="ambiguous_app",
        )

    # 4) Browser navigation ("refresh", "new tab", "next tab", "go back") on Desktop
    # when multiple browsers are open.
    if _BROWSER_NAV_RE.fullmatch(clean) and fg_shell and len(open_browsers) >= 2:
        pref = _query_memory_preference(
            memory_retriever, clean, app_exe=app_exe, window_title=window_title,
            slot_hints=("browser",),
        )
        if pref:
            return None
        candidates = open_browsers[:3]
        opts = " or ".join(candidates)
        return Clarification(
            question=_truncate_words(f"Which browser — {opts}?"),
            original_goal=clean,
            candidates=candidates,
            reason="ambiguous_browser",
        )

    return None


def assess_command(
    text: str,
    *,
    app_exe: str = "",
    window_title: str = "",
    open_windows: Sequence[Any] = (),
    installed_apps: Sequence[str] = (),
    memory_retriever=None,
    scroll_active: bool = False,
) -> Optional[Clarification]:
    """Assess whether ``text`` is garbled/ambiguous and needs a short clarifying question.

    Returns ``None`` for clear, unambiguous commands.
    """
    clean = _clean_text(text)
    if not clean:
        return None
    norm = _normalize(clean)
    if not norm:
        return None

    # Never intercept explicit memory / pause / confirmation words.
    first = norm.split()[0]
    if first in ("remember", "forget") or norm in _CANCEL_WORDS:
        return None
    # Never intercept clear scroll or ongoing scroll continuation utterances
    # ("keep scrolling", "down down down", "down down down keep going", "more", "keep going", etc.).
    try:
        from app.scroll_context import ScrollSession, parse_scroll_command
        sess = None
        if scroll_active:
            sess = ScrollSession()
            sess.record_scroll(direction="down", app_exe=app_exe, window_title=window_title)
        if parse_scroll_command(clean, sess, app_exe=app_exe, window_title=window_title) is not None:
            return None
    except Exception:
        pass
    # Explicit URLs are always clear.
    if _URL_RE.search(clean) and first in ("go", "open", "visit", "navigate", "browse"):
        return None

    # Case B: Ambiguous target app / scope (checked before fuzzy so "open settings"
    # in Brave hits Case B cleanly rather than fuzzy-matching "Windows Settings").
    scope_q = _assess_ambiguous_scope(
        clean,
        app_exe=app_exe,
        window_title=window_title,
        open_windows=open_windows,
        memory_retriever=memory_retriever,
    )
    if scope_q is not None:
        return scope_q

    # Case A1: Garbled / phonetic ASR near-match.
    fuzzy = _fuzzy_asr_match(clean, norm, installed_apps=installed_apps)
    if fuzzy is not None:
        return fuzzy

    # Case A2: Short incoherent utterance with no valid verb, URL, or known target.
    unclear = _assess_unclear_utterance(clean, norm, open_windows, installed_apps)
    if unclear is not None:
        return unclear

    return None


def _match_candidate(reply_norm: str, candidates: Sequence[str]) -> Optional[str]:
    if not reply_norm or not candidates:
        return None
    # Ordinal selection ("first one", "second", "2", etc.).
    if reply_norm in _ORDINALS:
        idx = _ORDINALS[reply_norm]
        if 0 <= idx < len(candidates):
            return candidates[idx]
    stripped = re.sub(r"^(?:open|in|on|use|the)\s+", "", reply_norm).strip()
    # Exact match
    for cand in candidates:
        cn = _normalize(cand)
        if stripped == cn or reply_norm == cn:
            return cand
    # Unique token / prefix match (e.g. "windows" -> "Windows Settings", "brave" -> "Brave settings")
    matches = []
    for cand in candidates:
        cn = _normalize(cand)
        if stripped in cn.split() or cn.startswith(stripped):
            matches.append(cand)
    if len(matches) == 1:
        return matches[0]
    # Fuzzy match against candidates
    best_cand = None
    best_score = 0.0
    for cand in candidates:
        score = _sim(stripped, _normalize(cand))
        if score > best_score:
            best_score = score
            best_cand = cand
    if best_cand is not None and best_score >= 0.78:
        return best_cand
    return None


def _resolve_with_target(target: str, clar: Clarification) -> str:
    if clar.reason == "cua_ask":
        return f"{clar.original_goal} (clarification: {target})"
    if "settings" in target.casefold() or clar.reason == "unclear_utterance":
        return f"Open {target}"
    return f"In {target}, {clar.original_goal}"


def resolve_clarification(
    reply: str,
    pending: PendingClarification,
    *,
    now: Optional[float] = None,
) -> Tuple[str, Optional[str]]:
    """Resolve a user follow-up against an active ``PendingClarification``.

    Returns ``(action, resolved_command)`` where ``action`` is one of:
      - ``"expired"``: TTL elapsed -> caller should proceed with original reply.
      - ``"cancelled"``: user declined / skipped -> caller should cancel.
      - ``"resolved"``: rewrite/app answer produced ``resolved_command``.
      - ``"superseded"``: reply is a brand-new command -> caller should execute ``reply``.
    """
    current = time.monotonic() if now is None else float(now)
    if current - pending.created_at > pending.ttl_s:
        return ("expired", None)

    clean = _clean_text(reply)
    norm = _normalize(clean)
    if not norm or norm in _CANCEL_WORDS:
        return ("cancelled", None)

    clar = pending.clarification
    if norm in _CONFIRM_WORDS:
        if clar.suggested_rewrite:
            return ("resolved", clar.suggested_rewrite)
        if len(clar.candidates) == 1:
            return ("resolved", _resolve_with_target(clar.candidates[0], clar))
        if clar.reason == "cua_ask" and clar.original_goal:
            return ("resolved", f"{clar.original_goal} (user confirmed: {clean})")

    # Check if reply matches one of the presented candidates first (even if prefixed with "Open ...").
    cand_match = _match_candidate(norm, clar.candidates)
    if cand_match is not None:
        return ("resolved", _resolve_with_target(cand_match, clar))

    # Brand-new full command supersedes the pending clarification.
    if _EXACT_VERB_PREFIX_RE.match(clean):
        return ("superseded", clean)

    if clar.reason == "cua_ask" and clar.original_goal:
        return ("resolved", f"{clar.original_goal} (clarification: {clean})")

    words = norm.split()
    if len(words) <= 4:
        if "settings" in norm:
            return ("resolved", f"Open {clean.rstrip('.!?')}")
        if clar.reason == "unclear_utterance":
            return ("superseded", clean)
        # Treat short app/site answer (e.g. "Brave", "WhatsApp", "YouTube") as scoped answer.
        return ("resolved", _resolve_with_target(clean.rstrip(".!?"), clar))

    return ("superseded", clean)
