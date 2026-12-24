"""Focused native multiline Edit/RichEdit adapter for conversational collections."""
import ctypes as ct
from ctypes import wintypes as w
import time

import uiautomation as u

from app.conversation import Speech
from app.windows_mouse import Mouse, Input, Payload, KeyboardInput, emit, ancestor, api, foreground, user, cursor
from app.windows_observer import capture_target, observe, process_instance


class GuiInfo(ct.Structure):
    _fields_ = [("size", w.DWORD), ("flags", w.DWORD)] + [
        (name, w.HWND) for name in ("active", "focus", "capture", "menu", "move", "caret")
    ] + [("bounds", w.RECT)]


gui_info = api(user, "GetGUIThreadInfo", w.DWORD, w.DWORD, ct.POINTER(GuiInfo))
class_name = api(user, "GetClassNameW", ct.c_int, w.HWND, w.LPWSTR, ct.c_int)
style = api(user, "GetWindowLongW", w.LONG, w.HWND, ct.c_int)


def editor_id(target):
    # No UIA traversal, document text or COM calls on the microphone thread.
    if not target or foreground() != target[0]:
        return None
    info = GuiInfo()
    info.size = ct.sizeof(info)
    if not gui_info(0, ct.byref(info)) or not info.focus or ancestor(info.focus, 2) != target[0]:
        return None
    name = ct.create_unicode_buffer(128)
    if not class_name(info.focus, name, len(name)):
        return None
    kind = name.value.casefold()
    flags = style(info.focus, -16)
    # ES_MULTILINE, ES_PASSWORD and ES_READONLY. Never send Return to a
    # single-line field, web view or arbitrary focused window.
    if (kind != "edit" and not kind.startswith("richedit")) or not flags & 4 or flags & 0x820:
        return None
    pid = target[1][0]
    return target[0], pid, process_instance(pid), info.focus


def capture_speech():
    from app.interface import onset_path
    onset = time.monotonic()
    target = capture_target()
    try:
        editor = editor_id(target)
    except RuntimeError:
        editor = None
    try:
        point = cursor()
        return target, Speech(onset, editor, point, process_instance(target[1][0]) if target else None,
                              onset_path(target[0],point) if target else None)
    except RuntimeError:
        return None, Speech(onset, None)


def current_target(edit):
    target = capture_target()
    if not edit.editor or editor_id(target) != edit.editor:
        raise RuntimeError("Return to the original multiline editor and say Resume list.")
    return target


def read(field):
    if (not field or not field.HasKeyboardFocus or field.IsPassword or
            field.ControlTypeName not in ("EditControl", "DocumentControl")):
        raise RuntimeError("Cannot verify editor focus.")
    value = field.GetTextPattern().DocumentRange.GetText(8193)
    if len(value) > 8192:
        raise RuntimeError("Draft too long to check.")
    # RichEdit may expose one implicit paragraph terminator to UI Automation.
    return value.removesuffix("\r").replace("\r\n", "\n").replace("\r", "\n")


def apply_edit(edit, stop, verify=observe):
    hwnd, bound = current_target(edit)
    mouse = Mouse(hwnd, stop, time.monotonic() + 3)
    field = u.GetFocusedControl()
    if not field or field.NativeWindowHandle != edit.editor[-1]:
        raise RuntimeError("Cannot identify the focused native editor.")
    before = read(field)
    if edit.reconcile and before == edit.after:
        current_target(edit)
        return
    if before != edit.before:
        raise RuntimeError("Draft changed. Check the original list before resuming.")
    if before == edit.after:
        return
    pattern = field.GetTextPattern()
    span = pattern.DocumentRange
    if edit.replace_last:
        if before.rpartition("\n")[2].partition(" ")[2] != edit.replace_last:
            raise RuntimeError("The previous item is no longer at the end.")
        span = span.FindText(edit.replace_last, True, False)
        if not span or span.GetText(-1) != edit.replace_last:
            raise RuntimeError("Cannot verify the last item.")
        prefix = before[:-len(edit.replace_last)]
    else:
        span.MoveEndpointByRange(0, span, 1, waitTime=0)
        prefix = before
    if not edit.after.startswith(prefix):
        raise RuntimeError("Unexpected edit range.")
    # One bounded SendInput batch avoids a title transition between characters.
    events = []
    suffix = edit.after[len(prefix):]
    if len(suffix) > 600:
        raise RuntimeError("Split the draft into shorter edits.")
    for ch in suffix:
        if ch == "\n":
            events.extend(Input(1, Payload(key=KeyboardInput(key=13, flags=f))) for f in (0, 2))
        else:
            data = ch.encode("utf-16-le")
            events.extend(Input(1, Payload(key=KeyboardInput(
                scan=int.from_bytes(data[i:i+2], "little"), flags=f)))
                for i in range(0, len(data), 2) for f in (4, 6))
    current_target(edit)
    mouse.check()
    span.Select(waitTime=0)
    selected = pattern.GetSelection()
    if (len(selected) != 1 or not selected[0].Compare(span)
            or selected[0].GetText(-1) != edit.replace_last or read(field) != before):
        raise RuntimeError("Editor selection changed.")
    current_target(edit)
    mouse.check()
    edit.attempted.set()
    emit(*events)
    def matches():
        current_target(edit)
        return read(field) == edit.after
    verify(matches, stop, "Edit unconfirmed. Check the draft and say Resume list.")
