"""Local Live session history and low-frequency NVIDIA board readings."""
import ctypes as ct
from psutil import virtual_memory
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import time


LOGS = Path(__file__).resolve().parent.parent / "runs" / "live-logs"
SAMPLE_INTERVAL_S = 2.0


def line(stamp, kind, message, turn_id):
    number = " #" + turn_id.removeprefix("turn-") if turn_id else ""
    return stamp + number + "  " + kind + "  " + " ".join(message.split()) + "\n"


class Memory(ct.Structure):
    _fields_ = [("version", ct.c_uint), ("total", ct.c_uint64), ("reserved", ct.c_uint64),
                ("free", ct.c_uint64), ("used", ct.c_uint64)]


class Board:
    def __init__(self):
        self.lib = ct.WinDLL("nvml.dll", winmode=0x800)  # System32 only
        self.device = ct.c_void_p()
        if self.lib.nvmlInit_v2():
            raise OSError("NVML unavailable")
        if self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.device)):
            self.close()
            raise OSError("No NVIDIA device")

    def read(self):
        info = Memory(version=ct.sizeof(Memory) | (2 << 24))
        if self.lib.nvmlDeviceGetMemoryInfo_v2(self.device, ct.byref(info)):
            raise OSError("No memory reading")
        return info.used, info.total

    def close(self):
        self.lib.nvmlShutdown()


class SessionLog:
    def __init__(self, folder=LOGS):
        self.path = folder / datetime.now().strftime("live-%Y%m%d-%H%M%S-%f.log")
        self.queue = SimpleQueue()
        self.vram = "GPU VRAM  …"
        self.status = "Starting log"
        self.ram = "RAM unavailable"
        self.bars = (None, None)
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=3)

    def _run(self):
        board = stream = None
        try:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                stream = self.path.open("x", encoding="utf-8", buffering=1)
                stream.write(f"Live started {datetime.now().isoformat(timespec='seconds')}\n")
                self.status = "Saving logs"
            except OSError:
                self.status = "Log unavailable"
            try:
                board = Board()
            except (AttributeError, OSError):
                self.vram = "GPU VRAM unavailable"
            peak = ram_peak = -1
            ram_summary = "unavailable"
            summary = "unavailable"

            def write(text):
                if stream and self.status == "Saving logs":
                    try:
                        stream.write(text)
                    except OSError:
                        self.status = "Log unavailable"

            def sample():
                nonlocal peak, summary, ram_peak, ram_summary
                ram = None
                try:
                    mem = virtual_memory()
                    used = mem.total - mem.available
                    ram = (used, mem.total)
                    self.ram = (f"RAM  {used >> 20:,} / {mem.total >> 20:,} MiB"
                                f" ({used/mem.total:.1%}, {mem.available >> 20:,} MiB available)")
                    if used > ram_peak:
                        ram_peak = used
                        ram_summary = self.ram + " at " + datetime.now().isoformat(timespec="milliseconds")
                        write(f"New RAM peak  {ram_summary}\n")
                except OSError:
                    self.ram = "RAM unavailable"
                if board is None:
                    self.bars = (ram, None)
                    return
                try:
                    used, total = board.read()
                except (AttributeError, OSError):
                    self.vram = "GPU VRAM unavailable"
                    self.bars = (ram, None)
                    return
                self.vram = (f"GPU VRAM  {used >> 20:,} / {total >> 20:,} MiB"
                             f" ({used/total:.1%}, {(total-used) >> 20:,} MiB unused incl. reserved)")
                self.bars = (ram, (used, total))
                if used > peak:
                    peak = used
                    when = datetime.now().isoformat(timespec="milliseconds")
                    summary = f"{used >> 20:,} / {total >> 20:,} MiB at {when}"
                    # Persist new highs even if Live later exits abnormally.
                    write(f"New GPU VRAM peak  {summary}\n")

            sample()
            last_sample = time.monotonic()
            while True:
                try:
                    entry = self.queue.get(timeout=SAMPLE_INTERVAL_S)
                except Empty:
                    sample()
                    last_sample = time.monotonic()
                    continue
                if entry is None:
                    sample()
                    write(f"Session peak RAM  {ram_summary}\n")
                    write(f"Session peak GPU VRAM  {summary}\n")
                    break
                now = time.monotonic()
                if now - last_sample >= SAMPLE_INTERVAL_S:
                    sample()
                    last_sample = now
                write(line(*entry).rstrip("\n") + f"  |  {self.vram}  |  {self.ram}\n")
        finally:
            if board:
                board.close()
            if stream:
                stream.close()
