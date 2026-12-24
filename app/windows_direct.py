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
import time
from pathlib import Path
import psutil
from app.local_voice import strip_lead, WINDOW_COMMAND

import uiautomation as u
from app import decision_router
from app import selection_restore
from app import windows_collection
from app import interface
from app.native_plan import Goal, FLASH, language_steps
from app.windows_observer import (Snapshot, WindowObserver, capture_target, editor_text, executable,
                              is_visible, next_window,
                              is_minimized, is_window, observe, tab_count)
from app.windows_mouse import (Mouse, Input, KeyboardInput, MouseInput, Payload, emit,
                           foreground, identity, user, api, w)

activate = api(user, "SetForegroundWindow", w.BOOL, w.HWND)
top_window = api(user, "GetTopWindow", w.HWND, w.HWND)
restore_window = api(user, "ShowWindowAsync", w.BOOL, w.HWND, w.INT)
KEYS = {"enter":13, "tab":9, "escape":27, "space":32, "backspace":8,
        "up":38, "down":40, "left":37, "right":39, "home":36, "end":35,
        "delete":46, "page up":33, "page down":34}
MODS = {"control":17, "ctrl":17, "shift":16, "alt":18, "windows":91}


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


def website(name):
    host = re.sub(r" dot ", ".", name.casefold()).removeprefix("https://").removesuffix("/")
    if len(host)>253 or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",host):
        raise ValueError("Say a website hostname like x.com.")
    return "https://"+host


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


def run_window_command(text, target, stop, *, turn=None, epoch=0, typed=False):
    """Handle a single window request before starting a visual policy turn."""
    clean = strip_lead(text)
    if not WINDOW_COMMAND.fullmatch(clean) or SEPARATOR.search(clean):
        return None
    goals = direct_plan(clean, target)
    # A typed request can leave our own panel in front of the captured app.
    # Never steal focus from another app or rebind to a new target.
    if typed and not stop.is_set() and identity(foreground())[0] == os.getpid():
        activate(target[0])
    _, receipts = run_routed(goals, stop, lambda *_: None, turn=turn, epoch=epoch)
    if goals[0].payload[0] == "refresh":
        return "Refresh sent once. Page load unverified."
    if receipts[0].status != "verified":
        raise RuntimeError("Minimize not confirmed.")
    return "Window minimized."


def direct_plan(text, target=None):
    """Bind the first foreground action now. Bind dependent steps only after observed effects."""
    text = strip_lead(text)
    if len(text)>1400:
        raise ValueError("Split this into shorter requests.")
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
                if arg not in ("up","down"):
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
        if not eligible:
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


def browser_visit(hwnd,bound,address,stop):
    from urllib.parse import urlsplit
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
    count = tab_count(hwnd)
    if not count:
        raise RuntimeError("Cannot verify browser tabs.")
    press("ctrl+t")
    observe(lambda:tab_count(hwnd)==count+1,stop,"New tab not confirmed.")
    press("ctrl+l")
    binding()
    field = u.GetFocusedControl()
    if (not field or field.IsPassword or field.ControlTypeName!="EditControl"
            or not re.search(r"\b(?:address|location|url)\b",field.Name,re.I)):
        raise RuntimeError("Address bar not confirmed.")
    pattern = field.GetValuePattern()
    mouse = Mouse(hwnd,stop,time.monotonic()+3)
    if not pattern or not field.HasKeyboardFocus or pattern.Value:
        raise RuntimeError("Expected an empty address bar.")
    mouse.check()
    pattern.SetValue(address)
    if tab_count(hwnd)!=count+1 or not field.HasKeyboardFocus or pattern.Value!=address:
        raise RuntimeError("Address changed.")
    mouse.check()
    press("enter")
    def loaded():
        binding()
        url = pattern.Value
        parsed = urlsplit(url)
        if field.HasKeyboardFocus or tab_count(hwnd)!=count+1:
            return False
        if parsed.scheme=="https" and parsed.hostname in (expected.hostname,"www."+expected.hostname):
            return True
        if expected.hostname=="youtube.com" and not parsed.scheme:
            # Chromium can hide the scheme in the unfocused address bar.
            from app.live_youtube import document
            return bool(document(hwnd,binding))
        return False
    observe(loaded,stop,"New tab opened. Destination unconfirmed.",5)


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
            if (op in ("tab", "close", "minimize", "focus", "restore_selection", "collection", "browser_visit", "form", "youtube")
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
        x,y,r,b = mouse.bound[2]
        mouse.glide(((x+r)//2,(y+b)//2))
        mouse.check(mouse.last)
        emit(Input(0,Payload(mouse=MouseInput(data=360 if arg.lower()=="up" else -360,flags=0x800))))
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
