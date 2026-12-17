"""Shared restricted target grammar. All values originate in the fixture."""
from dataclasses import dataclass
import json
from threading import Event, Lock
from time import perf_counter

TARGETS = ("A", "B", "C", "D")
CHOICES = (*TARGETS, "ASK")
SCHEMA = {"type": "string", "enum": list(CHOICES)}
LABELS = ("Shipping city", "Billing city", "Shipping postal code", "Billing postal code")


def prompt(command):
    return (f"Request: {command}\nLook at the form. Which row should be edited? "
            'Return only the quoted row ID "A", "B", "C" or "D". '
            'Match both the section and the field. Return "ASK" for ambiguity, '
            'submission, cancellation or a missing field.')


def parse_output(text):
    try:
        result = json.loads(text)
    except ValueError:
        return None
    return result if result in CHOICES else None


@dataclass(frozen=True)
class Edit:
    field: str
    value: str
    words: str
    clip: str


STEPS = (
    Edit("Shipping city", "London", "Fill in the shipping city with London", "london"),
    Edit("Shipping postal code", "12345", "Fill in the shipping postal code with one two three four five", "postal"),
    Edit("Shipping city", "Paris", "The new shipping city is Paris", "paris"),
    Edit("Shipping postal code", "75001", "Fill in the shipping postal code with seven five zero zero one", "corrected"),
)
CONFIRMED = {step.words.casefold(): step for step in STEPS}


def confirmed_edit(text):
    return CONFIRMED.get(" ".join(text.casefold().split()))


def unique_target(field, labels):
    """Return a row only when the confirmed field occurs exactly once."""
    if field is None or len(labels) != len(TARGETS) or labels.count(field) != 1:
        return "ASK"
    return TARGETS[labels.index(field)]


class Gate:
    """The only path to a fixture write. A stopped gate cannot reopen."""

    def __init__(self, clock=perf_counter):
        self.lock = Lock()
        self.stopped = Event()
        self.reason = None
        self.revoked_at = None
        self.revision = 0
        self.clock = clock
        self.pending = None
        self.writes = 0
        self.draft_start = 0

    def new_draft(self):
        with self.lock:
            if self.stopped.is_set():
                raise PermissionError("Stop latched")
            self.revision += 1
            self.pending = None
            self.draft_start = self.writes

    def stop(self, reason):
        with self.lock:
            if self.stopped.is_set():
                return False
            self.reason = reason
            self.revoked_at = self.clock()
            self.pending = None
            self.revision += 1
            self.stopped.set()
            return True

    def observe(self, edit, rows):
        with self.lock:
            if self.stopped.is_set() or edit not in STEPS:
                raise PermissionError("A confirmed synthetic edit is required.")
            self.revision += 1
            self.pending = (self.revision, edit, tuple(rows), self.clock() + 10)
            return self.revision

    def commit(self, revision, choice, rows, write):
        with self.lock:
            pending = self.pending
            if self.stopped.is_set() or not pending or revision != pending[0]:
                raise PermissionError("Revoked or stale decision.")
            self.pending = None
            _, edit, before, expiry = pending
            if self.clock() > expiry or tuple(rows) != before:
                raise PermissionError("The form changed or the decision expired.")
            if choice not in TARGETS or len(rows) != 4 or self.writes - self.draft_start >= len(STEPS):
                raise PermissionError("Unrecognized action or exhausted edit budget.")
            index = TARGETS.index(choice)
            if choice != unique_target(edit.field, [row[0] for row in rows]):
                raise PermissionError("The selected field is outside the approved scope.")
            write(index, edit.value)
            self.writes += 1
