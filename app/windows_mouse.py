"""Physical Windows input. No clipboard, hotkey macros or application-provided commands."""
import ctypes as ct
from ctypes import wintypes as w
import math
import os
import time

from app.windows_guard import user, api

foreground = api(user,"GetForegroundWindow",w.HWND)
at_point = api(user,"WindowFromPoint",w.HWND,w.POINT)
ancestor = api(user,"GetAncestor",w.HWND,w.HWND,w.UINT)
position = api(user,"GetCursorPos",w.BOOL,ct.POINTER(w.POINT))
metric = api(user,"GetSystemMetrics",ct.c_int,ct.c_int)
pressed = api(user,"GetAsyncKeyState",ct.c_short,ct.c_int)
title = api(user,"GetWindowTextW",ct.c_int,w.HWND,w.LPWSTR,ct.c_int)
class_name = api(user,"GetClassNameW",ct.c_int,w.HWND,w.LPWSTR,ct.c_int)
rectangle = api(user,"GetWindowRect",w.BOOL,w.HWND,ct.POINTER(w.RECT))
process = api(user,"GetWindowThreadProcessId",w.DWORD,w.HWND,ct.POINTER(w.DWORD))
is_window = api(user,"IsWindow",w.BOOL,w.HWND)

_SHELL_WINDOW_CLASSES = frozenset({
    "WorkerW",
    "Progman",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Windows.UI.Core.CoreWindow",
    "XamlExplorerHostIslandWindow",
})
_VALID_BIND_MODES = ("strict", "cua_pointer", "cua_keyboard")


class MouseInput(ct.Structure):
    _fields_ = [("dx",w.LONG),("dy",w.LONG),("data",w.DWORD),("flags",w.DWORD),
                ("time",w.DWORD),("extra",ct.c_size_t)]


class KeyboardInput(ct.Structure):
    _fields_ = [("key",w.WORD),("scan",w.WORD),("flags",w.DWORD),
                ("time",w.DWORD),("extra",ct.c_size_t)]


class Payload(ct.Union):
    _fields_ = [("mouse",MouseInput),("key",KeyboardInput)]


class Input(ct.Structure):
    _fields_ = [("kind",w.DWORD),("data",Payload)]


send = api(user,"SendInput",w.UINT,w.UINT,ct.POINTER(Input),ct.c_int)


def emit(*items):
    if send(len(items),(Input*len(items))(*items),ct.sizeof(Input))!=len(items):
        raise RuntimeError("Windows rejected input. Check the app’s privilege level.")


def cursor():
    p = w.POINT()
    if not position(ct.byref(p)):
        raise RuntimeError("Cannot read the Windows pointer.")
    return p.x,p.y


def identity(hwnd, *, allow_empty_title=False):
    pid, r = w.DWORD(),w.RECT()
    text = ct.create_unicode_buffer(512)
    if not (process(hwnd,ct.byref(pid)) and rectangle(hwnd,ct.byref(r))):
        raise RuntimeError("The target window disappeared.")
    title_len = title(hwnd,text,512)
    if not title_len and not allow_empty_title:
        cls = ct.create_unicode_buffer(256)
        if not (class_name(hwnd,cls,256) and cls.value in _SHELL_WINDOW_CLASSES):
            raise RuntimeError("The target window disappeared.")
    return pid.value, (text.value.lstrip("*• ") if title_len else ""), (r.left,r.top,r.right,r.bottom)


def _virtual_desktop_coords(pt):
    out = []
    for j, coord in enumerate(pt):
        origin = metric(76 + j)
        extent = max(1, metric(78 + j))
        mapped = int((coord - origin + 0.5) * 65536 / extent)
        out.append(max(0, min(65535, mapped)))
    return out[0], out[1]


class Mouse:
    def __init__(self, hwnd, stop, deadline, *, cursor_tolerance_px=0, bind_mode="strict"):
        if bind_mode not in _VALID_BIND_MODES:
            raise ValueError(f"Unsupported bind_mode: {bind_mode!r}")
        self.hwnd = hwnd
        self.bind_mode = bind_mode
        if bind_mode == "strict":
            self.bound = identity(hwnd)
        elif bind_mode == "cua_pointer" and not hwnd:
            self.bound = (0, "", (0, 0, 0, 0))
        else:
            self.bound = identity(hwnd, allow_empty_title=True)
        self.stop = stop
        self.deadline = deadline
        self.last = cursor()
        self.down = False
        self.independent = False
        self.cursor_tolerance_px = max(0, int(cursor_tolerance_px))
        self.check()

    def _cursor_moved(self):
        cur = cursor()
        tol = getattr(self, "cursor_tolerance_px", 0)
        if tol <= 0:
            return cur != self.last
        return abs(cur[0] - self.last[0]) > tol or abs(cur[1] - self.last[1]) > tol

    def check(self, target=None):
        if self.stop.is_set() or time.monotonic()>=self.deadline or pressed(27)&0x8000:
            raise RuntimeError("Stopped. Check the current document before continuing.")
        mode = getattr(self, "bind_mode", "strict")
        if mode == "strict":
            if self.bound[0] == os.getpid():
                raise RuntimeError("The operator window cannot receive input.")
            if foreground()!=self.hwnd or identity(self.hwnd)!=self.bound:
                raise RuntimeError("The active window changed. I stopped.")
        elif mode == "cua_pointer":
            if self.hwnd and not is_window(self.hwnd):
                raise RuntimeError("The target window disappeared.")
            if target:
                pid = w.DWORD()
                hit = at_point(w.POINT(*target))
                if hit and process(hit, ct.byref(pid)) and pid.value == os.getpid():
                    raise RuntimeError("The operator window covers the target.")
        elif mode == "cua_keyboard":
            if self.bound[0] == os.getpid():
                raise RuntimeError("The operator window cannot receive keyboard input.")
            if foreground()!=self.hwnd:
                raise RuntimeError("The active window changed. I stopped.")
            if identity(self.hwnd, allow_empty_title=True)[0]!=self.bound[0]:
                raise RuntimeError("The active window changed. I stopped.")
        if (not getattr(self,"independent",False) and self._cursor_moved()) or any(pressed(k)&0x8000 for k in (2,4,16,17,18,91,92)):
            raise RuntimeError("You have control. I stopped.")
        if bool(pressed(1)&0x8000)!=self.down:
            raise RuntimeError("The mouse button changed. I stopped.")
        if mode == "strict" and target and ancestor(at_point(w.POINT(*target)),2)!=self.hwnd:
            raise RuntimeError("Something is covering the target. Move it aside and try again.")

    def glide(self, end, drawing=False):
        start = self.last
        n = max(1,math.ceil(math.dist(start,end)/(5 if drawing else 40)))
        for i in range(1,n+1):
            t = i/n
            if not drawing:
                t = t*t*(3-2*t)
            pt = tuple(round(a+t*(b-a)) for a,b in zip(start,end))
            self.check(pt if drawing or i==n else None)
            # Paint's pointer history needs actual motion events throughout a drag.
            x,y = _virtual_desktop_coords(pt)
            emit(Input(0,Payload(mouse=MouseInput(dx=x,dy=y,flags=0xE001))))
            self.last = pt
            time.sleep(.009 if drawing else .011)
        self.check(end)

    def press(self, points=()):
        self.check(self.last)
        try:
            emit(Input(0,Payload(mouse=MouseInput(flags=2))))
            self.down = True
            time.sleep(.035)
            for pt in points:
                self.glide(pt,True)
            self.check(self.last)
        finally:
            if self.down:
                emit(Input(0,Payload(mouse=MouseInput(flags=4))))
                self.down = False
        time.sleep(.075)

    def write(self, text, focused, read):
        for index,ch in enumerate(text):
            self.check(None if getattr(self,"independent",False) else self.last)
            if not focused():
                raise RuntimeError("The editor lost focus. I stopped typing.")
            data = ch.encode("utf-16-le")
            events = [Input(1,Payload(key=KeyboardInput(scan=int.from_bytes(data[i:i+2],"little"),flags=f)))
                      for i in range(0,len(data),2) for f in (4,6)]
            self.check(None if getattr(self,"independent",False) else self.last)
            emit(*events)
            for _ in range(25):
                time.sleep(.025)
                observed = read()
                if observed==text[:index+1]:
                    break
                if observed!=text[:index]:
                    raise RuntimeError("Unexpected text appeared. Check your draft.")
            else:
                raise RuntimeError("Notepad did not confirm the last character.")

    def type_text(self, text, *, chunk_size=32, delay=0.004, chat_safe_newlines=False):
        """Fast batched Unicode input for real-time CUA steps without per-char UIA polling."""
        if not text:
            return
        chunk_size = max(1, int(chunk_size))
        for offset in range(0, len(text), chunk_size):
            chunk = text[offset:offset + chunk_size]
            self.check()
            events = []
            for ch in chunk:
                if ch == "\n":
                    if chat_safe_newlines:
                        # Shift+Enter inserts a newline without prematurely sending in chat apps.
                        events.extend([
                            Input(1, Payload(key=KeyboardInput(key=16, flags=0))),
                            Input(1, Payload(key=KeyboardInput(key=13, flags=0))),
                            Input(1, Payload(key=KeyboardInput(key=13, flags=2))),
                            Input(1, Payload(key=KeyboardInput(key=16, flags=2))),
                        ])
                    else:
                        events.extend(Input(1, Payload(key=KeyboardInput(key=13, flags=f))) for f in (0, 2))
                elif ch == "\t":
                    events.extend(Input(1, Payload(key=KeyboardInput(key=9, flags=f))) for f in (0, 2))
                elif ch == "\r":
                    continue
                else:
                    data = ch.encode("utf-16-le")
                    events.extend(
                        Input(1, Payload(key=KeyboardInput(scan=int.from_bytes(data[i:i+2], "little"), flags=f)))
                        for i in range(0, len(data), 2) for f in (4, 6)
                    )
            if events:
                emit(*events)
                if delay > 0 and offset + chunk_size < len(text):
                    self.stop.wait(delay)
        self.check()
