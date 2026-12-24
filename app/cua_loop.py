"""Closed-loop real-time CUA orchestrator (`observe -> decide -> guard -> act -> verify`).

Features:
  - O(1) visual context per step: sends only the current `ScreenFrame` + rolling
    ring buffer of the last `max_history` (default 8) compact `StepSummary` lines.
  - Streaming RIL execution hook: executes chained sub-actions immediately as the
    backend yields them via `on_action(action)` (on `>` / `»`), while supporting
    non-streaming backends cleanly without double execution.
  - Unchanged / dirty-frame loop breaker preventing repeated stuck clicks.
  - Immediate barge-in cancellation (`cancel()` sets `stop` AND calls
    `backend.cancel_inflight()` to abort blocked sockets/inference in ms).
  - Full `turn_trace.Trace` span recording (`perception`, `policy`, `actuation`).
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
import threading
import time
from typing import Callable, Deque, List, Optional, Tuple

from cua_protocol import (
    AgentAction,
    AgentObservation,
    PolicyBackend,
    StepReceipt,
    StepSummary,
    format_ril,
    format_ril_subaction,
)

DEFAULT_MAX_STEPS = 15
DEFAULT_MAX_HISTORY = 8
DEFAULT_MAX_UNCHANGED_REPEATS = 2
DEFAULT_MAX_CONSECUTIVE_UNCHANGED = 3


def _repeat_key(action, obs):
    """Identify equivalent inputs even when the policy changes notation."""
    if action.op == "key":
        keys = set(action.keys.lower().replace("control", "ctrl").split("+"))
        if keys in ({"ctrl", "r"}, {"f5"}, {"ctrl", "shift", "r"}, {"ctrl", "f5"}, {"shift", "f5"}):
            return "refresh"
        if keys in ({"win", "down"}, {"windows", "down"}):
            return "minimize"
        if keys & {"tab", "left", "right", "up", "down", "pagedown", "pageup", "backspace"}:
            return None
    elif action.op in ("click", "double", "right"):
        if action.target_id is not None:
            node = next((n for n in obs.nodes if n.id == action.target_id), None)
        else:
            node = min((n for n in obs.nodes if n.contains_norm(action.x, action.y)),
                       key=lambda n: (n.box[2]-n.box[0]) * (n.box[3]-n.box[1]), default=None)
        if node and node.role.lower() in ("button", "buttoncontrol"):
            name = node.name.casefold().strip()
            if name in ("reload", "refresh", "reload this page", "refresh this page"):
                return "refresh"
            if name in ("minimize", "minimise"):
                return "minimize"
            return (action.op, node.role, node.name, node.box)
    elif action.op not in ("open", "url", "type"):
        return None
    return format_ril_subaction(action)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one closed-loop CUA goal execution."""

    status: str  # "done" | "ask" | "blocked" | "stopped" | "stuck" | "max_steps" | "error"
    goal: str
    steps: int
    receipts: Tuple[StepReceipt, ...]
    message: str = ""
    turn_id: str = ""
    epoch: int = 0
    elapsed_ms: float = 0.0


class CuaRunner:
    """Runs one goal to completion in a closed observe-decide-act-verify loop."""

    def __init__(
        self,
        perception,
        actuator,
        backend: PolicyBackend,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_history: int = DEFAULT_MAX_HISTORY,
        max_unchanged_repeats: int = DEFAULT_MAX_UNCHANGED_REPEATS,
        max_consecutive_unchanged: int = DEFAULT_MAX_CONSECUTIVE_UNCHANGED,
        streaming_dispatch: bool = True,
        on_step: Optional[Callable[[int, AgentObservation, StepReceipt], None]] = None,
    ) -> None:
        self.perception = perception
        self.actuator = actuator
        self.backend = backend
        self.max_steps = max(1, int(max_steps))
        self.max_history = max(1, int(max_history))
        self.max_unchanged_repeats = max(1, int(max_unchanged_repeats))
        self.max_consecutive_unchanged = max(1, int(max_consecutive_unchanged))
        self.streaming_dispatch = bool(streaming_dispatch)
        self.on_step = on_step

        self._lock = threading.Lock()
        self._active_stop: Optional[threading.Event] = None
        self._epoch = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def cancel(self) -> None:
        """Immediately cancel the active CUA turn and abort any in-flight backend call."""
        with self._lock:
            stop = self._active_stop
        if stop is not None:
            stop.set()
        try:
            self.backend.cancel_inflight()
        except Exception:
            pass

    def run(
        self,
        goal: str,
        *,
        stop: Optional[threading.Event] = None,
        trace=None,
        turn=None,
        include_ui: bool = True,
        som: bool = False,
        timeout_s: float = 90.0,
    ) -> RunResult:
        """Execute `goal` in a closed loop until done, ask, blocked, stuck, stopped, or max_steps."""
        started = time.monotonic()
        deadline = started + max(1.0, float(timeout_s))
        stop_ev = stop if stop is not None else threading.Event()

        with self._lock:
            if self._active_stop is not None and self._active_stop is not stop_ev:
                self._active_stop.set()
                try:
                    self.backend.cancel_inflight()
                except Exception:
                    pass
            self._active_stop = stop_ev
            self._epoch += 1
            epoch = self._epoch

        if turn is None and trace is not None:
            turn = trace.begin_turn()
        turn_id = getattr(turn, "id", f"turn-{epoch}")

        history: Deque[StepSummary] = deque(maxlen=self.max_history)
        all_receipts: List[StepReceipt] = []
        last_unchanged_ril = ""
        repeat_unchanged_count = 0
        consecutive_unchanged = 0
        steps_taken = 0
        last_input_at = None
        last_command = None
        command_count = 0

        if hasattr(self.perception, "reset"):
            try:
                self.perception.reset()
            except Exception:
                pass

        def finish(status: str, message: str = "") -> RunResult:
            with self._lock:
                if self._active_stop is stop_ev:
                    self._active_stop = None
            return RunResult(
                status=status,
                goal=goal,
                steps=steps_taken,
                receipts=tuple(all_receipts),
                message=message,
                turn_id=turn_id,
                epoch=epoch,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 2),
            )

        for step in range(1, self.max_steps + 1):
            if stop_ev.is_set():
                return finish("stopped", "Cancelled")
            if time.monotonic() >= deadline:
                return finish("error", "Goal timed out")

            steps_taken = step
            with (turn.span("perception") if turn is not None else nullcontext()):
                obs = self.perception.capture(
                    goal,
                    turn_id=turn_id,
                    epoch=epoch,
                    step=step,
                    max_steps=self.max_steps,
                    history=tuple(history),
                    include_ui=include_ui,
                    som=som,
                )

            if stop_ev.is_set():
                return finish("stopped", "Cancelled after perception")
            if last_input_at is not None:
                captured = obs.frame.ts if obs.frame else time.monotonic()
                obs = replace(obs, since_input_ms=max(0, round((captured-last_input_at)*1000)))

            def dispatch(action, settle):
                nonlocal last_input_at, last_command, command_count
                # Check before sending input, including inside a streamed chain.
                # Animations, waits and cursor motion do not prove progress.
                if action.op not in ("wait", "move", "ask", "done"):
                    command = _repeat_key(action, obs)
                    command_count = command_count + 1 if command == last_command else 1
                    last_command = command
                    limit = 1 if command in ("refresh", "minimize") or action.op in ("type", "open", "url") else 2
                    if command and command_count > limit:
                        return StepReceipt(action, "blocked", detail="Repeated input stopped. Check the window before retrying.")
                with (turn.span("actuation") if turn is not None else nullcontext()):
                    receipt = self.actuator.execute(action, obs, stop_ev, verify_settle=settle)
                if action.op not in ("wait", "move", "ask", "done"):
                    last_input_at = time.monotonic()
                return receipt

            streamed_receipts: List[StepReceipt] = []
            stream_halted = False

            def handle_streamed(action: AgentAction) -> None:
                nonlocal stream_halted
                if stream_halted or stop_ev.is_set():
                    stream_halted = True
                    return
                # Only settle-verify on the last action of a chain if we knew it was last;
                # for streamed intermediate actions, skip long settle polling to keep chains fast
                # (we still do full settle verification if it's a single-action or terminal op).
                receipt = dispatch(action, False)
                streamed_receipts.append(receipt)
                all_receipts.append(receipt)
                if self.on_step is not None:
                    self.on_step(step, obs, receipt)
                if receipt.status in ("done", "ask", "blocked", "failed", "stopped"):
                    stream_halted = True
                    if receipt.status in ("blocked", "stopped"):
                        try:
                            self.backend.cancel_inflight()
                        except Exception:
                            pass

            try:
                with (turn.span("selection") if turn is not None else nullcontext()):
                    actions = self.backend.decide(
                        obs,
                        stop_ev,
                        on_action=handle_streamed if self.streaming_dispatch else None,
                    )
            except Exception as exc:
                if stop_ev.is_set():
                    return finish("stopped", "Cancelled during policy call")
                if streamed_receipts and streamed_receipts[-1].status == "blocked":
                    return finish("blocked", streamed_receipts[-1].detail)
                return finish("error", str(exc) or type(exc).__name__)

            if stop_ev.is_set():
                return finish("stopped", "Cancelled")

            if not actions and not streamed_receipts:
                return finish("error", "Backend returned no RIL actions")

            # Execute any actions not already dispatched via streaming callback.
            step_receipts: List[StepReceipt] = list(streamed_receipts)
            remaining = actions[len(streamed_receipts):]
            for idx, action in enumerate(remaining):
                if stream_halted or stop_ev.is_set():
                    break
                is_last = idx == len(remaining) - 1
                receipt = dispatch(action, is_last)
                step_receipts.append(receipt)
                all_receipts.append(receipt)
                if self.on_step is not None:
                    self.on_step(step, obs, receipt)
                if receipt.status in ("done", "ask", "blocked", "failed", "stopped"):
                    break

            # If all actions were streamed without a final settle check, run a single fast settle
            # verification on the final non-terminal, non-wait action so loop detection stays accurate.
            if streamed_receipts and not remaining and not stream_halted:
                last_r = step_receipts[-1]
                if last_r.action.op not in ("done", "ask", "wait", "move") and hasattr(self.actuator, "_verify_settle"):
                    before_hwnd = obs.hwnd
                    delta, focused = self.actuator._verify_settle(obs, before_hwnd, stop_ev)
                    if stop_ev.is_set():
                        return finish("stopped", "Cancelled during verification")
                    threshold = getattr(self.actuator, "pixel_change_threshold", 0.35)
                    has_probe = getattr(self.actuator, "quick_frame_fn", None) is not None
                    if focused or delta >= threshold:
                        new_status = "changed"
                    elif has_probe:
                        new_status = "unchanged"
                    else:
                        new_status = last_r.status
                    updated = StepReceipt(
                        action=last_r.action,
                        status=new_status,
                        pixel_delta=delta,
                        focus_changed=focused,
                        detail=last_r.detail,
                        elapsed_ms=last_r.elapsed_ms,
                    )
                    step_receipts[-1] = updated
                    all_receipts[-1] = updated

            if not step_receipts:
                return finish("stopped", "Cancelled")

            executed_actions = [r.action for r in step_receipts]
            step_ril = format_ril(executed_actions)
            final_receipt = step_receipts[-1]
            history.append(StepSummary(step=step, ril=step_ril, status=final_receipt.status, detail=final_receipt.detail))

            # Terminal outcomes.
            if final_receipt.status == "done":
                return finish("done", final_receipt.detail or "Completed")
            if final_receipt.status == "ask":
                return finish("ask", final_receipt.detail)
            if final_receipt.status == "blocked":
                return finish("blocked", final_receipt.detail)
            if final_receipt.status == "failed":
                return finish("error", final_receipt.detail)
            if final_receipt.status == "stopped":
                return finish("stopped", final_receipt.detail or "Cancelled")

            # Unchanged / dirty-frame loop breaker (ignore deliberate `wait` actions).
            is_wait_only = all(a.op == "wait" for a in executed_actions)
            if final_receipt.status == "unchanged" and not is_wait_only:
                consecutive_unchanged += 1
                if step_ril == last_unchanged_ril:
                    repeat_unchanged_count += 1
                else:
                    last_unchanged_ril = step_ril
                    repeat_unchanged_count = 1
                if (
                    repeat_unchanged_count >= self.max_unchanged_repeats
                    or consecutive_unchanged >= self.max_consecutive_unchanged
                ):
                    return finish(
                        "stuck",
                        f"Screen unchanged after repeated action {step_ril}. Please check the window.",
                    )
            else:
                if not is_wait_only:
                    consecutive_unchanged = 0
                    last_unchanged_ril = ""
                    repeat_unchanged_count = 0

        return finish("max_steps", f"Reached max steps ({self.max_steps}) without completion.")
