"""OS-free user-command priority preemption and cancellation primitives.

Guarantees that a newer user voice/typed command (or standalone stop command)
immediately cancels any active execution epoch, invokes registered socket/model
abort hooks safely, and invalidates stale results.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, List, Optional

__all__ = [
    "CancellationToken",
    "PriorityCommand",
    "PreemptionController",
    "is_stop_only_command",
]

_STOP_ONLY_RE = re.compile(
    r"^(?:(?:hey|ok|okay|please|um|uh|ah|aakashdive|aakash|skydive)[, ]+)*"
    r"(?:"
    r"stop(?:\s+(?:it|that|this|everything|scrolling|the\s+scroll|the\s+scrolling))?(?:\s+(?:now|right\s+now|immediately|right\s+there|here|there))?|"
    r"cancel(?:\s+(?:it|that|this|everything|scrolling))?(?:\s+(?:now|right\s+now|immediately))?|"
    r"abort(?:\s+(?:it|that|this|scrolling))?(?:\s+(?:now|immediately))?|"
    r"halt(?:\s+(?:it|that|this|scrolling))?(?:\s+(?:now|immediately))?|"
    r"pause(?:\s+(?:it|that|this|scrolling|the\s+scroll))?(?:\s+(?:now|immediately))?|"
    r"freeze(?:\s+(?:there|here|right\s+there))?|"
    r"(?:that'?s|that\s+is)?\s*enough|"
    r"never\s*mind|"
    r"forget\s+it|"
    r"quit\s+(?:it|that|scrolling)|"
    r"hold\s+(?:on|it|up)(?:[, ]+stop)?|"
    r"wait[, ]+stop"
    r")"
    r"(?:[, ]+please)?[.!?]*$",
    re.IGNORECASE,
)


class CancellationToken:
    """Epoch-scoped cancellation token wrapping ``threading.Event`` with abort hooks."""

    def __init__(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._hooks: List[Callable[[], Any]] = []
        self._cancelled = False
        self._reason = ""

    @property
    def is_cancelled(self) -> bool:
        return self.event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def register_abort(self, fn: Callable[[], Any]) -> None:
        """Register an abort callback. Invoked immediately if already cancelled."""
        run_now = False
        with self._lock:
            if self._cancelled:
                run_now = True
            else:
                self._hooks.append(fn)
        if run_now:
            self._call_hook(fn)

    @staticmethod
    def _call_hook(fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception:
            pass

    def cancel(self, reason: str = "") -> None:
        """Cancel this token idempotently and invoke all registered abort hooks safely."""
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            self._reason = str(reason or "")
            hooks = list(self._hooks)
            self._hooks.clear()
            self.event.set()
        for fn in hooks:
            self._call_hook(fn)


@dataclass(frozen=True)
class PriorityCommand:
    """A high-priority user command queued to preempt the active execution."""

    text: str
    source: str = "voice"
    target: Any = None
    end: float = 0.0
    speech: Any = None
    turn: Any = None
    arrival: float = 0.0

    def __post_init__(self) -> None:
        if self.arrival == 0.0:
            object.__setattr__(self, "arrival", time.monotonic())


class PreemptionController:
    """Thread-safe epoch guard and latest-command-wins preemption coordinator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch = 0
        self._active_token: Optional[CancellationToken] = None
        self._pending: Optional[PriorityCommand] = None

    @property
    def active_token(self) -> Optional[CancellationToken]:
        with self._lock:
            return self._active_token

    @property
    def current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def has_pending(self) -> bool:
        with self._lock:
            return self._pending is not None

    def begin_execution(self, epoch: Optional[int] = None) -> CancellationToken:
        """Start a new execution epoch and return its ``CancellationToken``."""
        old_token: Optional[CancellationToken] = None
        with self._lock:
            if epoch is None:
                self._epoch += 1
                new_epoch = self._epoch
            else:
                new_epoch = int(epoch)
                if new_epoch > self._epoch:
                    self._epoch = new_epoch
                else:
                    self._epoch = max(self._epoch + 1, new_epoch) if new_epoch == self._epoch else new_epoch
            old_token = self._active_token
            token = CancellationToken(new_epoch)
            self._active_token = token
        if old_token is not None and not old_token.is_cancelled:
            old_token.cancel("superseded")
        return token

    def preempt(self, cmd: PriorityCommand) -> Optional[CancellationToken]:
        """Cancel the active execution and queue ``cmd`` (latest command wins)."""
        with self._lock:
            token = self._active_token
            self._pending = cmd
        if token is not None:
            token.cancel(f"preempted:{(cmd.text or '').strip()[:60]}")
        return token

    def cancel_only(self, reason: str = "user_stop") -> Optional[CancellationToken]:
        """Cancel the active execution and drop any pending preempting command."""
        with self._lock:
            token = self._active_token
            self._pending = None
        if token is not None:
            token.cancel(reason)
        return token

    def is_current(self, epoch: int) -> bool:
        """True iff ``epoch`` is still the active, uncancelled execution epoch."""
        with self._lock:
            if epoch != self._epoch:
                return False
            if self._active_token is not None and self._active_token.is_cancelled:
                return False
            return True

    def pop_next(self) -> Optional[PriorityCommand]:
        """Atomically pop and clear the pending priority command, if any."""
        with self._lock:
            cmd = self._pending
            self._pending = None
            return cmd


def is_stop_only_command(text: str) -> bool:
    """Return True if ``text`` is a standalone stop/cancel/pause command."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return False
    return bool(_STOP_ONLY_RE.fullmatch(clean))
