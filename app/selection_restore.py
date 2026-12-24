"""A short-lived inverse for one verified UIA selection. Never use global undo."""
import ctypes as ct
from dataclasses import dataclass
import time
from app.windows_guard import user, api
from ctypes import wintypes as w


class LastInput(ct.Structure):
    _fields_ = [("size",w.UINT),("tick",w.DWORD)]


_read_input = api(user,"GetLastInputInfo",w.BOOL,ct.POINTER(LastInput))


def input_tick():
    info = LastInput(ct.sizeof(LastInput),0)
    if not _read_input(ct.byref(info)):
        raise RuntimeError("Cannot verify last input.")
    return info.tick


def key(control):
    ident = tuple(control.GetRuntimeId())
    if not ident:
        raise ValueError("No accessible element ID.")
    return ident,control.ControlTypeName,control.Name.partition("\n")[0].split(",")[0]


def selection(node):
    group = node.GetSelectionItemPattern().SelectionContainer
    pattern = group.GetSelectionPattern()
    if pattern.CanSelectMultiple:
        raise ValueError("Selection is not exclusive.")
    selected = pattern.GetSelection()
    if len(selected)>1 or (not selected and pattern.IsSelectionRequired):
        raise ValueError("Ambiguous selection.")
    return tuple(group.GetRuntimeId()),tuple(map(key,selected))


@dataclass(frozen=True)
class Inverse:
    target_tag: str
    group: tuple
    prior: tuple
    chosen: tuple
    tick: int
    expires: float


def before_click(node):
    try:
        group,prior = selection(node)
        chosen = key(node)
        if group and prior!=(chosen,):
            return group,prior,chosen
    except Exception:
        # Many UIA providers expose no selection pattern. No rollback in that case.
        return None


def after_click(node, before, target_tag):
    if before:
        group,prior,chosen = before
        try:
            if key(node)==chosen and selection(node)==(group,(chosen,)):
                return Inverse(target_tag,group,prior,chosen,input_tick(),time.monotonic()+12)
        except Exception:
            return None


def restore(inverse, nodes, snapshot, check):
    """Reacquire elements in the new COM apartment. Refuse a stale or reused row."""
    def guard():
        snap = snapshot()
        if (time.monotonic()>inverse.expires or snap.target_tag!=inverse.target_tag
                or not snap.focused or input_tick()!=inverse.tick):
            raise RuntimeError("Selection changed or expired. No automatic undo.")
        check()
    guard()
    wanted = {inverse.chosen,*inverse.prior}
    found = {}
    for c in nodes:
        check()
        if c.ControlTypeName!=inverse.chosen[1] or not c.IsEnabled or c.IsOffscreen:
            continue
        ident = key(c)
        if ident in wanted:
            if ident in found:
                raise RuntimeError("Ambiguous selection.")
            found[ident] = c
    if set(found)!=wanted:
        raise RuntimeError("Previous selection is unavailable.")
    current = found[inverse.chosen]
    if selection(current)!=(inverse.group,(inverse.chosen,)):
        raise RuntimeError("The selection changed.")
    if inverse.prior:
        previous = found[inverse.prior[0]]
        if selection(previous)!=(inverse.group,(inverse.chosen,)):
            raise RuntimeError("The previous item moved.")
        action = previous.GetSelectionItemPattern().Select
    else:
        action = current.GetSelectionItemPattern().RemoveFromSelection
    guard()
    action()
    if selection(current)!=(inverse.group,inverse.prior):
        raise RuntimeError("Could not verify the restored selection. Check the app.")
