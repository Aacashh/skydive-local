"""Read-only window observation behind a snapshot boundary.

Every function here only READS window, process and document state; no host
input is ever emitted from this module. A fresh Snapshot binds the window
handle, process instance, document identity and an observation revision so the
decision router can detect stale proposals and changed targets. Literal titles
stay inside this module: only opaque tags cross into decision records.
"""
from dataclasses import dataclass
import os
import time

import psutil
import uiautomation as u

from app.decision_router import opaque_tag
from app.windows_focus import WindowSummary, is_shell_window, list_top_windows, safe_identity
from app.windows_mouse import foreground, identity, user, api, w

next_window = api(user,"GetWindow",w.HWND,w.HWND,w.UINT)
is_visible = api(user,"IsWindowVisible",w.BOOL,w.HWND)
is_minimized = api(user,"IsIconic",w.BOOL,w.HWND)
is_window = api(user,"IsWindow",w.BOOL,w.HWND)


def capture_target():
    hwnd = foreground()
    # The task panel can cover the user's app during typed preview or speech.
    # Skip only our own windows and invisible/minimized surfaces.
    seen = set()
    while hwnd and hwnd not in seen and len(seen)<100:
        seen.add(hwnd)
        if is_visible(hwnd) and not is_minimized(hwnd):
            if is_shell_window(hwnd):
                if len(seen)==1:
                    return None
                hwnd = next_window(hwnd,2)
                continue
            try:
                bound = identity(hwnd)[:2]
            except RuntimeError:
                try:
                    pid, title, _, cls = safe_identity(hwnd)
                    if is_shell_window(hwnd, cls):
                        if len(seen)==1:
                            return None
                        hwnd = next_window(hwnd,2)
                        continue
                    bound = (pid, title)
                except RuntimeError:
                    if len(seen)==1:
                        return None
                    hwnd = next_window(hwnd,2)
                    continue
            if bound[0]!=os.getpid():
                if bound[1]=="Program Manager":
                    return None
                return hwnd,bound
        hwnd = next_window(hwnd,2)
    return None


def observe(test, stop, message, seconds=2):
    """Poll a read-only `test` until it returns a truthy result or time runs out."""
    end = time.monotonic()+seconds
    while not stop.is_set():
        result = test()
        if result:
            return result
        if time.monotonic()>=end or stop.wait(.055):
            break
    raise RuntimeError("Stopped." if stop.is_set() else message)


def tab_count(hwnd):
    # Limit traversal to app chrome. Never walk the contents of a browser document.
    pending = [(u.ControlFromHandle(hwnd),0)]
    count = 0
    while pending:
        node,depth = pending.pop()
        if node.ControlTypeName=="TabItemControl":
            count += 1
        elif depth<12 and node.ControlTypeName not in ("DocumentControl","EditControl"):
            pending.extend((child,depth+1) for child in node.GetChildren())
    return count


def editor_text(field):
    if not field or field.IsPassword or not field.HasKeyboardFocus or field.ControlTypeName not in ("EditControl","DocumentControl"):
        raise RuntimeError("Focus the Notepad editor first.")
    text = field.GetTextPattern().DocumentRange.GetText(8193)
    if len(text)>8192:
        raise RuntimeError("This draft is too long to verify.")
    return text.replace("\r\n","\n").replace("\r","\n").rstrip("\n")


def executable(bound):
    name = psutil.Process(bound[0]).name().lower()
    # The Store version hosts its main window in WhatsApp.Root.exe.
    return "whatsapp.exe" if name == "whatsapp.root.exe" else name


def process_instance(pid):
    """Distinguish process instances so a reused pid or title cannot rebind."""
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error as exc:
        raise RuntimeError("Cannot verify the process instance.") from exc


@dataclass(frozen=True)
class Snapshot:
    """One fresh, read-only observation of a bound window.

    `revision` counts observations (every snapshot increments it);
    `state_version` bumps only when the observed target state changes. Tags are
    opaque hashes: window handle + process instance + document identity for
    `target_tag`, so identical window names or a reused process cannot rebind.
    """
    hwnd: int
    revision: int
    state_version: int
    turn: int
    epoch: int
    target_tag: str
    foreground_tag: str
    scope_tag: str
    document_tag: str
    focused: bool
    bounds: tuple = (0,0,0,0)


class WindowObserver:
    """Produces fresh read-only snapshots; never mutates anything."""

    def __init__(self):
        self._revision = 0
        self._state_version = 0
        self._last_state = None

    def snapshot(self, hwnd=None, *, turn=0, epoch=0):
        """Capture a fresh snapshot of `hwnd` (or the current target window)."""
        if hwnd is None:
            captured = capture_target()
            if captured is None:
                raise RuntimeError("No target window is available.")
            hwnd = captured[0]
        pid, title, bounds = identity(hwnd)
        instance = process_instance(pid)
        fore = foreground()
        try:
            fpid = identity(fore)[0]
            foreground_tag = opaque_tag("foreground",fore,fpid,process_instance(fpid))
        except RuntimeError:
            try:
                fpid = safe_identity(fore)[0]
                foreground_tag = opaque_tag("foreground",fore,fpid,process_instance(fpid))
            except RuntimeError:
                foreground_tag = opaque_tag("foreground",fore)
        # The window title carries the document identity (Notepad renames the
        # title to the first line while typing); the handle and process instance
        # keep identical names and reused processes distinct.
        target_tag = opaque_tag("target",hwnd,pid,instance,title)
        state = target_tag,foreground_tag,bounds
        self._revision += 1
        if state!=self._last_state:
            self._state_version += 1
            self._last_state = state
        return Snapshot(hwnd=hwnd,revision=self._revision,
                        state_version=self._state_version,turn=turn,epoch=epoch,
                        target_tag=target_tag,foreground_tag=foreground_tag,
                        scope_tag=opaque_tag("scope",pid,instance),
                        document_tag=opaque_tag("document",hwnd,pid,instance,title),
                        focused=fore==hwnd,bounds=bounds)
