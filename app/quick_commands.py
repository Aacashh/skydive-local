"""Exact, single-command grammar shared by speech recognition and Windows routing."""
import re


_BROWSER = {
    "back": "alt+left", "go back": "alt+left", "go back a page": "alt+left",
    "forward": "alt+right", "go forward": "alt+right", "go forward a page": "alt+right",
    "go home": "alt home", "go to home": "alt home", "go to browser home": "alt home",
    "go to the browser home page": "alt home",
    "next tab": "ctrl+tab", "previous tab": "ctrl+shift+tab",
    "first tab": "ctrl+1", "last tab": "ctrl+9",
    "reopen closed tab": "ctrl+shift+t", "reopen last tab": "ctrl+shift+t",
    "address bar": "ctrl+l", "focus address bar": "ctrl+l", "focus the address bar": "ctrl+l",
    "go to the address bar": "ctrl+l", "find on page": "ctrl+f",
    "refresh": "ctrl+r", "refresh page": "ctrl+r",
    "refresh the page": "ctrl+r", "refresh this page": "ctrl+r",
    "reload": "ctrl+r", "reload page": "ctrl+r",
    "reload the page": "ctrl+r", "reload this page": "ctrl+r",
    "show downloads": "ctrl+j", "show history": "ctrl+h",
    "go to the top": "ctrl+home", "go to the bottom": "ctrl+end",
    "scroll to the top": "ctrl+home", "scroll to the bottom": "ctrl+end",
}
_APP = {
    "select all": "ctrl+a", "undo": "ctrl+z", "undo that": "ctrl+z", "redo": "ctrl+y",
    "copy": "ctrl+c", "copy that": "ctrl+c", "copy this": "ctrl+c",
    "copy selection": "ctrl+c", "copy selected text": "ctrl+c", "copy the text": "ctrl+c",
    "paste": "ctrl+v", "paste that": "ctrl+v", "paste it": "ctrl+v",
    "paste here": "ctrl+v", "paste it here": "ctrl+v", "paste that here": "ctrl+v",
    "paste the link": "ctrl+v", "paste the url": "ctrl+v",
    "paste from clipboard": "ctrl+v", "paste what you copied": "ctrl+v",
    "cut": "ctrl+x", "cut that": "ctrl+x",
    "save": "ctrl+s", "save file": "ctrl+s", "save this": "ctrl+s",
    "find": "ctrl+f", "press escape": "escape", "escape": "escape",
    "page up": "page up", "page down": "page down",
    "snap left": "win+left", "tile left": "win+left",
    "snap right": "win+right", "tile right": "win+right",
}
_PLAYER = {
    "next video": "next", "previous video": "previous",
    "play next video": "next", "play the next video": "next",
    "play previous video": "previous", "play the previous video": "previous",
    "full screen": "fullscreen", "fullscreen": "fullscreen",
    "enter full screen": "fullscreen", "exit full screen": "exit_fullscreen",
    "exit fullscreen": "exit_fullscreen", "make the video full screen": "fullscreen",
}


def quick_command(text):
    """Return (operation, argument) or None. Never match a prefix of a longer task."""
    key = " ".join(text.casefold().split()).rstrip(".!? ")
    key = re.sub(r"[, ]+(?:please|for me)$", "", key)
    media = re.fullmatch(
        r"(pause|stop|resume|play|mute|unmute) (?:the |this |my )?(?:current )?"
        r"(?:(?:you ?tube )?(?:video|player|playback)|you ?tube)(?: on you ?tube)?", key)
    if media:
        verb = media[1]
        return "playback", {"stop": "pause", "resume": "play"}.get(verb, verb)
    if key in _PLAYER:
        return "playback", _PLAYER[key]
    if key in _APP:
        return "press", _APP[key]
    if key in _BROWSER:
        return "browser_key", _BROWSER[key]
    if match := re.fullmatch(r"(?:switch|go) to (?:the )?(next|previous|first|last) tab", key):
        return "browser_key", _BROWSER[match[1]+" tab"]
    if match := re.fullmatch(r"(?:switch to |go to )?tab ([1-8])", key):
        return "browser_key", "ctrl+"+match[1]
    if re.fullmatch(r"(?:(?:open|create) )?(?:a )?new tab", key):
        return "tab", ""
    if re.fullmatch(
        r"(?:(?:open|start|launch|create) )?(?:a |an |the )?(?:new )?"
        r"(?:private (?:window|tab) with tor|tor (?:window|tab))",
        key,
    ):
        return "incognito", "tor"
    if re.fullmatch(
        r"(?:(?:open|start|launch|create) )?(?:a |an |the )?(?:new )?"
        r"(?:incognito(?: (?:tab|window|mode|browser))?|"
        r"private (?:tab|window|browsing|mode)|"
        r"in ?private(?: (?:tab|window|browsing|mode))?)",
        key,
    ):
        return "incognito", ""
    if re.fullmatch(r"close (?:(?:this|the|current|active) )?tab", key):
        return "close_tab", ""
    if match := re.fullmatch(r"(maximi[sz]e|restore)(?: (?:the |this |current |active )?(?:window|app))?", key):
        return "window_state", "restore" if match[1] == "restore" else "maximize"
    return None


def pending_media_verb(text):
    """Incomplete 'pause …' / 'stop …' needs the final transcript to identify its object."""
    return bool(re.match(r"^(?:pause|stop)\b(?!\s+(?:listening|agent|the agent)\b)", text, re.I))
