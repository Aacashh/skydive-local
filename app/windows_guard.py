"""Windows process lifetime and independent Stop signal for the local fixture."""
import ctypes as ct
from ctypes import wintypes as win
from threading import Event, Lock, Thread
from time import perf_counter

kernel = ct.WinDLL("kernel32", use_last_error=True)
user = ct.WinDLL("user32", use_last_error=True)


def api(library, name, result, *arguments):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


create_job = api(kernel, "CreateJobObjectW", win.HANDLE, ct.c_void_p, win.LPCWSTR)
set_job_info = api(kernel, "SetInformationJobObject", win.BOOL, win.HANDLE, ct.c_int,
                   ct.c_void_p, win.DWORD)
assign_job = api(kernel, "AssignProcessToJobObject", win.BOOL, win.HANDLE, win.HANDLE)
close_handle = api(kernel, "CloseHandle", win.BOOL, win.HANDLE)
register = api(user, "RegisterHotKey", win.BOOL, win.HWND, ct.c_int, win.UINT, win.UINT)
unregister = api(user, "UnregisterHotKey", win.BOOL, win.HWND, ct.c_int)
peek = api(user, "PeekMessageW", win.BOOL, ct.POINTER(win.MSG), win.HWND,
           win.UINT, win.UINT, win.UINT)
post = api(user, "PostThreadMessageW", win.BOOL, win.DWORD, win.UINT, win.WPARAM, win.LPARAM)
thread_id = api(kernel, "GetCurrentThreadId", win.DWORD)


class BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", win.DWORD),
        ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t), ("active", win.DWORD),
        ("affinity", ct.c_size_t), ("priority", win.DWORD), ("scheduling", win.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("limits", BasicLimits), ("io", ct.c_uint64 * 6),
        ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
        ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t),
    ]


class InferenceJob:
    """Close one handle to stop this private Ollama server and its model workers."""

    def __init__(self, process):
        self.lock = Lock()
        self.handle = create_job(None, None)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        settings = ExtendedLimits()
        settings.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not set_job_info(self.handle, 9, ct.byref(settings), ct.sizeof(settings)) or not assign_job(
                self.handle, int(process._handle)):
            error = ct.get_last_error()
            self.close()
            raise ct.WinError(error)

    def close(self):
        with self.lock:
            if self.handle:
                close_handle(self.handle)
                self.handle = None


class EmergencyKey:
    """Use Ctrl+Alt+F10 for fixtures, or Ctrl+E and F8 for the voice panel."""

    WM_HOTKEY = 0x0312
    ID = 0x4B1

    def __init__(self, stop, *, voice=None):
        self.voice = voice
        self.stop = stop
        self.ready = Event()
        self.quit = Event()
        self.error = None
        self.tid = None
        self.thread = Thread(target=self._listen, name="emergency-hotkey", daemon=True)

    def _listen(self):
        self.tid = thread_id()
        message = win.MSG()
        peek(ct.byref(message), None, 0, 0, 0)
        bindings = [(0x4003, 0x79)] if self.voice is None else [(0x4002, ord("E")), (0x4000, 0x77)]
        owned = []
        try:
            for index, (mods, key) in enumerate(bindings, self.ID):
                if not register(None, index, mods, key):
                    self.error = ct.WinError(ct.get_last_error())
                    self.ready.set()
                    return
                owned.append(index)
            self.ready.set()
            while not self.quit.wait(.005):
                if peek(ct.byref(message), None, self.WM_HOTKEY, self.WM_HOTKEY, 1):
                    if message.wParam == self.ID:
                        self.stop("Ctrl+E" if self.voice else "Ctrl+Alt+F10")
                        return
                    if self.voice and message.wParam == self.ID+1:
                        self.voice()
        finally:
            for index in owned:
                unregister(None, index)
            if not self.quit.is_set() and not self.error:
                self.stop("hotkey listener ended")

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(3) or self.error:
            self.quit.set()
            raise RuntimeError(f"Stop hotkey unavailable. {self.error or 'Listener timeout'}")
        return self

    def test_message(self):
        """Exercise our own message queue without sending physical input."""
        start = perf_counter()
        if not post(self.tid, self.WM_HOTKEY, self.ID, 0):
            raise ct.WinError(ct.get_last_error())
        return start

    def __exit__(self, *exc):
        self.quit.set()
        self.thread.join(timeout=1)
