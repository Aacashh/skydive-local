"""Offline address drafts. The only writable state is a tuple owned by Draft."""
from dataclasses import dataclass
import re
from unicodedata import normalize
from threading import Event, Lock
from time import monotonic

from form_policy import LABELS, TARGETS, unique_target

START = tuple(zip(LABELS, ("Glasgow", "Bristol", "37902", "48226")))
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
DIGITS["oh"] = "0"
REPEAT = {"double": 2, "triple": 3}
RESERVED = frozenset("""
    submit send stop cancel delete clear reset and then or also instead with from to
    not no actually wait change edit set update shipping billing postal code please is
    the undo redo save go back confirm click proceed never mind don't dont scratch but
    fill replace correct enter use apply close discard ignore skip abort revert pause
    """.split()) | DIGITS.keys() | REPEAT.keys()
FIELD = r"(?:(?:the|my) )?(?P<field>(?:shipping|billing) (?:city|postal code))"
NEW = r"(?P<new>(?:st\. )?[\w '-]+)"
OLD = r"(?P<old>(?:st\. )?[\w '-]+)"
GRAMMAR = tuple(re.compile(pattern) for pattern in (
    rf"(?:set|change|update) {FIELD} (?:to|as) {NEW}",
    rf"fill (?:in )?{FIELD} with {NEW}",
    rf"the new {FIELD} is {NEW}",
    rf"use {NEW} for {FIELD}",
    rf"enter {NEW} as {FIELD}",
    rf"{FIELD} should be {NEW} instead of {OLD}",
    rf"{FIELD} (?:is|should be) {NEW}",
    rf"replace {OLD} with {NEW} in {FIELD}",
    rf"(?:change|correct|update) {FIELD} from {OLD} to {NEW}",
))


def value_for(field, raw):
    if field.endswith("city"):
        words = re.split("[ '-]", raw.replace("st. ", "st "))
        if (not 2 <= len(raw) <= 32 or len(words) > 4 or "don't" in raw.split()
                or any(not w.isalpha() or w in RESERVED for w in words)):
            raise ValueError("Use one city name, such as New Delhi. Give corrections separately.")
        return raw.title()
    raw = re.sub(r"(?<=[0-9])-(?=[0-9])", "", raw)
    parts = []
    words = iter(raw.split())
    for word in words:
        count = REPEAT.get(word, 1)
        if count > 1:
            word = next(words, "")
        part = DIGITS.get(word, word)
        if count > 1 and not re.fullmatch("[0-9]", part):
            raise ValueError("Follow double or triple with one digit.")
        parts.append(part * count)
    digits = "".join(parts)
    if not re.fullmatch("[0-9]{5,6}", digits):
        raise ValueError("Use five or six digits, such as 02139 or 110001.")
    return digits


def resolve(text, rows):
    if len(text) > 256:
        raise ValueError("Use a short command for one field.")
    command = " ".join(normalize("NFC", text).lower().replace("’", "'").split()).rstrip(".?!")
    command = re.sub(r"^(?:(?:can|could|would) you )?(?:please,? )?", "", command)
    command = re.sub(r",? please$", "", command)
    command = re.sub(r"\b(?:zip ?code|pin ?code|postcode|post code|zip|pin)\b", "postal code", command)
    command = re.sub(r"(?<=\d),(?=\d{3}$)", "", command)
    command = re.sub(r"(?<=\d), (?=\d)", " ", command)
    if len(command) <= 160:
        for pattern in GRAMMAR:
            match = pattern.fullmatch(command)
            if not match:
                continue
            field = match["field"].capitalize()
            target = unique_target(field, [label for label, _ in rows])
            if target == "ASK":
                raise ValueError("This field is missing or appears twice. Check the draft.")
            index = TARGETS.index(target)
            old = match.groupdict().get("old")
            if old and value_for(field, old) != rows[index][1]:
                raise ValueError("The current value differs. Check the draft and try again.")
            return index, value_for(field, match["new"])
    raise ValueError("Name one field and value. Try “Set shipping city to York”.")


@dataclass(frozen=True)
class Preview:
    rows: tuple
    index: int
    value: str
    expires: float
    undo: bool = False


class Draft:
    def __init__(self, rows=START, clock=monotonic):
        self.rows = tuple((k, v) for k, v in rows)
        self.clock = clock
        self.lock = Lock()
        self.stopped = Event()
        self.pending = None
        self.last_edit = None

    def stop(self, reason="Stop"):
        with self.lock:
            if self.stopped.is_set():
                return
            self.reason = reason
            self.stopped.set()
            self.pending = None
            self.last_edit = None

    def cancel(self):
        with self.lock:
            self.pending = None

    def preview(self, text):
        with self.lock:
            self.pending = None
            if self.stopped.is_set():
                raise PermissionError("Draft stopped.")
            index, value = resolve(text, self.rows)
            if value == self.rows[index][1]:
                raise ValueError("That value is already in the draft.")
            self.pending = Preview(self.rows, index, value, self.clock() + 10)
            return self.pending

    def preview_undo(self):
        with self.lock:
            self.pending = None
            if self.stopped.is_set():
                raise PermissionError("Draft stopped.")
            if not self.last_edit:
                raise ValueError("No recent edit to undo.")
            rows, index, previous = self.last_edit
            if rows != self.rows:
                raise ValueError("The draft changed. Check the fields.")
            self.pending = Preview(rows, index, previous, self.clock() + 10, undo=True)
            return self.pending

    def confirm(self, proposal):
        with self.lock:
            if not proposal or proposal is not self.pending or self.stopped.is_set():
                raise PermissionError("No active preview.")
            self.pending = None
            if proposal.rows != self.rows or self.clock() >= proposal.expires:
                raise PermissionError("Preview expired or draft changed. Preview again.")
            i = proposal.index
            field = self.rows[i][0]
            if unique_target(field, [k for k, _ in self.rows]) != TARGETS[i]:
                raise PermissionError("Field is no longer unique.")
            self.rows = self.rows[:i] + ((field, proposal.value),) + self.rows[i+1:]
            self.last_edit = None if proposal.undo else (self.rows, i, proposal.rows[i][1])
