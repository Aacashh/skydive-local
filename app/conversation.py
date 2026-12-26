"""Session-local turn reducer. The panel owns this state on its event thread."""
from collections import deque
from dataclasses import dataclass, field, replace
from threading import Event
import re
import time

from app.local_voice import command, strip_lead
from app.creative import intent as creative_intent


@dataclass(frozen=True)
class Speech:
    onset: float
    editor: tuple | None
    pointer: tuple | None = None
    instance: float | None = None
    pointed: object = None


@dataclass(frozen=True)
class Edit:
    operation: int
    editor: tuple
    before: str
    after: str
    replace_last: str = ""
    reconcile: bool = False
    attempted: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass
class Collection:
    label: str
    editor: tuple | None
    numbered: bool = False
    items: tuple = ()
    verified: tuple = ()
    pending: Edit | None = None
    blocked: bool = False
    duplicate: str = ""
    last_end: float = 0
    title: str = ""
    verified_title: str = ""
    verified_numbered: bool = False
    question: str = ""

    def render(self, items, *, verified=False):
        numbered = self.verified_numbered if verified else self.numbered
        title = self.verified_title if verified else self.title
        lines = [title] if title else []
        lines.extend((f"{i}. " if numbered else "- ") + item for i,item in enumerate(items,1))
        return "\n".join(lines)


@dataclass(frozen=True)
class Correction:
    old: str
    new: str
    label: str = ""
    raw: str = ""
    source: str = "correction"


@dataclass(frozen=True)
class Decision:
    command: str = ""
    edit: Edit | None = None
    message: str = ""
    correction: Correction | None = None


class Utterances:
    """Only join an incomplete verb to a compatible, nearby noun phrase."""
    def __init__(self):
        self.pending = None
        self.form_source = None
        self.sources = ()

    def accept(self, raw, target, speech, end):
        prior, self.pending = self.pending, None
        source, self.form_source = self.form_source, None
        self.sources = (end,)
        text = strip_lead(raw).rstrip(".!?").strip()
        if (target and speech.instance and
                (m := re.fullmatch(r"use (?:the )?([\w -]{1,60}) for this form",text,re.I))
                and not re.search(r"\b(?:not|stop|never|cancel|then)\b", text, re.I)):
            self.form_source = m[1],target,speech.instance,end
            return ""
        if source and re.fullmatch(r"fill (?!.*\bfrom\b)[\w -]+",text,re.I):
            name,window,instance,last = source
            if target==window and speech.instance==instance and 0<=speech.onset-last<=15:
                self.sources = last,end
                return text+" from "+name
        if re.fullmatch(r"show|find|open|launch|switch to|open (?:the )?(?:tab|link|item)|"
                        r"(?:open|start) (?:the |a |a new )?(?:chat|conversation) (?:with|by)", text, re.I):
            self.pending = text, target, speech.instance, end
            return ""
        if prior:
            verb, window, instance, last = prior
            if (0 <= speech.onset-last <= 2.5 and target == window and speech.instance == instance
                    and fragment(raw.strip().rstrip(".")) and not re.search(r"\b(?:then|and|or)\b",text,re.I)):
                self.sources = last, end
                return verb+" "+text
        if re.fullmatch(r"([\w .'-]+),\s*open \1",text,re.I) and not re.search(r"\b(?:never|not|don't)\b",text,re.I):
            return text.split(",",1)[1].strip()
        return raw


START = re.compile(
    r"(?:(?:start (?:making|writing|creating)|make|write|create|start|begin) "
    r"(?:(?:a|my|the|another) )?(?:new )?(?:(bulleted|numbered) )?(?:(\w+) )?list|list)"
    r"\b(?:\s+of\s+|[\s,:]+)?(.*)", re.I)
SWITCH = re.compile(
    r"(?:(?:in |another |new ).*?\btab\b|show|search|find|go|move|select|back|"
    r"all chats|my profile|send|delete|save|undo|remove|read|copy|paste|change|"
    r"open|launch|type|press|click|draw|scroll|switch|close|start|write|resume|finish)\b", re.I)


def split_items(value):
    return tuple(s.strip() for s in re.split(r",\s*(?:and\s+)?|\s+and\s+", value, flags=re.I)
                 if s.strip())


def collection_start(text):
    match = START.fullmatch(text)
    if not match:
        return None
    style, label, rest = match.groups()
    rest = re.sub(r"^for me(?:[, ]+|$)", "", rest, flags=re.I)
    rest = re.sub(r"^these (?:things|items)[:, ]+", "", rest, flags=re.I)
    parts = re.split(r"(?:[, ]+|^)(?:starting with|beginning with|start with|with|first item is) |:\s*",
                     rest, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        label, rest = parts[0] or label, parts[1]
    elif re.search(r"\blist of ", text, re.I) and not re.search(r",| and ", rest, re.I):
        label, rest = rest, ""
    label = re.sub(r"\s+for me$", "", label or "items", flags=re.I)
    return label, split_items(rest), (style or "").lower() == "numbered"


def fragment(value):
    # Short declarative spans only. Questions, instructions and chatter stay out.
    return (len(value) <= 80 and 1 <= len(value.split()) <= 4
            and re.fullmatch(r"[\w'’%/+-]+(?: [\w'’%/+-]+)*", value)
            and not SWITCH.match(value) and not command(value)
            and not re.search(r"\b(?:never ?mind|don't|do not|cancel|stop|instead)\b", value, re.I)
            and not re.match(r"(?:i|we|you|he|she|they|it|this|that|what|when|who|why|how|"
                             r"can|could|would|should|is|are|do|don't|please|no|yes|maybe|"
                             r"thanks?|thank|okay|ok|hey|hello|bye|sorry|uh|um|hmm|actually|"
                             r"never|nevermind|cancel|pause|stop|done|scratch|wait|hold)\b", value, re.I))


class Session:
    def __init__(self):
        self.active = None
        self.suspended = deque(maxlen=8)
        self.history = deque(maxlen=256)
        self.phase = "idle"
        self.operation = 0
        self.last_source = -1
        self.clip_ids = deque(maxlen=256)
        self.source = None
        self.inflight = None
        self.message_draft = ""
        self.last_correction = None

    def received(self, end, speech, arrival, clip_id=None):
        # The decoder consumes one FIFO. Clip end is unique even without tracing.
        if end <= self.last_source or (clip_id is not None and clip_id in self.clip_ids):
            return False
        if clip_id is not None:
            self.clip_ids.append(clip_id)
        self.last_source = end
        self.history.append(("heard", end, speech.onset, arrival, clip_id))
        return True

    def mark(self, phase):
        self.phase = phase
        self.history.append((phase, self.source, self.operation, time.monotonic()))

    def suspend(self):
        if self.active:
            self.active.duplicate = ""
            self.suspended.append(self.active)
            self.active = None
            self.mark("suspended")

    def status(self):
        task = self.active
        if not task:
            return "List paused · say Resume list" if self.suspended else ""
        if task.blocked:
            return f"{len(task.items)} drafted · check the editor and say Resume list"
        if task.duplicate:
            return f"Already added {task.duplicate}. Add again? Say yes or no."
        if task.question:
            return task.question
        return f"Adding {task.label} · {len(task.verified)} verified · say Done to finish"

    def propose(self, task, speech, resume=False):
        if resume and not task.editor:
            task.editor = speech.editor
        if not task.editor or task.editor != speech.editor or (task.blocked and not resume):
            task.blocked = True
            self.mark("blocked")
            return Decision(message=self.status())
        before = task.render(task.verified,verified=True)
        after = task.render(task.items)
        if task.pending:
            # First reconcile the precise unresolved operation. Later fragments
            # stay in the draft until the user explicitly resumes again.
            edit = replace(task.pending, reconcile=True)
        else:
            last = task.verified[-1] if before and not after.startswith(before + "\n") and before != after else ""
            edit = Edit(self.operation, task.editor, before, after, last)
        self.inflight = edit
        self.mark("preparing")
        return Decision(edit=edit, message=" · ".join(task.items[-4:]) or "Checking editor")

    def resolve(self, text, speech, end):
        if self.inflight:
            raise RuntimeError("Wait for the current edit to settle.")
        self.source = end
        self.operation += 1
        self.last_correction = None
        self.mark("resolving")
        clean = text.strip().rstrip(".!").strip()
        key = clean.casefold()
        task = self.active
        if key in ("never mind", "nevermind", "discard draft", "clear draft", "cancel draft"):
            self.message_draft = ""
            if key in ("discard draft", "clear draft", "cancel draft"):
                return Decision(message="Draft discarded.")
            if task:
                # Never reissue a withdrawn change on resume. A late commit
                # will fail the old-content check and require human review.
                task.pending = None
                task.items = task.verified
                task.title = task.verified_title
                task.numbered = task.verified_numbered
                task.blocked = False
            self.suspend()
            return Decision(command="never mind")
        if key in ("go back","previous selection","back to the previous selection"):
            return Decision(command="never mind",message="restore")
        if key in ("resume list", "resume the list", "continue list", "resume", "continue the list"):
            if not task and self.suspended:
                self.active = task = self.suspended.pop()
            if not task:
                return Decision(message="No paused list.")
            task.last_end = end
            return self.propose(task, speech, resume=True)
        if task and key in ("done", "finish", "finish list", "that's all", "end list"):
            self.active = None
            self.mark("finished")
            return Decision(message=f"List ended · {len(task.verified)} verified" +
                            (" · unverified draft discarded" if task.blocked else ""))
        if task and key in ("pause list", "hold on", "wait"):
            self.suspend()
            return Decision(message=self.status())
        if re.search(r"\b(?:never ?mind|don't|do not|cancel|stop)\b", clean, re.I) and not command(text):
            return Decision(message="No action taken.")
        lead = re.sub(r"^let['’]s\s+", "", strip_lead(clean), flags=re.I)
        lead = re.sub(r"^how about you (?=draw|paint|write|compose|sketch)", "", lead, flags=re.I)
        if creative_intent(lead) or re.match(r"^(?:fill|draw|sketch|illustrate|paint)\b", lead, re.I):
            self.suspend()
            return Decision(command=lead)
        if re.fullmatch(r"(?:i['’]ll )?set (?:the )?title of (?:the |this )?list to .+",lead,re.I):
            if not task:
                return Decision(message="Start a list in a blank editor first, then say Set the title to …")
            lead = re.sub(r"^i['’]ll ", "", lead, flags=re.I)
        if task and key in ("below", "below it", "underneath"):
            return Decision(message="Items go below the title. "+self.status())
        if task and (m := re.fullmatch(
                r"(?:make|set|change) (?:the )?title(?: of (?:the |this )?list)?(?: to)?[, ]+"
                r"([\w '-]+?)(?:,? and (?:then )?(?:start|use) (?:a )?(?:bullet points?|bullets)(?: below)?)?",lead,re.I)):
            if task.blocked or task.pending or task.verified or task.verified_title:
                return Decision(message="Check the draft first. I won't overwrite existing lines.")
            if speech.editor != task.editor or not speech.editor or len(m[1])>80 or speech.onset-task.last_end>45:
                return Decision(message="Check the original editor and title.")
            task.title = m[1]
            task.last_end = end
            if "bullet" in key:
                task.numbered = False
            return self.propose(task,speech)
        if re.match(r"(?:start|make|create|write|begin)\b.*\blist\b",lead,re.I):
            if re.search(r"\b(?:suggest|recommend|ideas|can you|could you)\b",lead,re.I):
                return Decision(message="Suggestions are unavailable in Live. Say Start a list, then dictate items.")
            if m := re.fullmatch(r"(.+?\blist) (?:in|on|inside) (?:the )?(?:open |active )?(.+)",lead,re.I):
                if not speech.editor or (m[2].casefold() not in ("editor","document","window","here")
                        and m[2].casefold() not in getattr(self,"window_title","").casefold()):
                    return Decision(message="Focus the requested blank editor and repeat.")
                lead = m[1]
            lead = re.sub(r"\blist of all (?:of )?the (.+?) (?:which|that) I want$",r"list of \1",lead,flags=re.I)
            lead = re.sub(r"\blist now$", "list",lead,flags=re.I)
        start = collection_start(lead)
        if start:
            label, items, numbered = start
            if (len(clean) > 600 or not clean.isprintable() or "?" in clean
                    or any(command(item) or SWITCH.match(item) for item in items)):
                return Decision(message="Please start a list separately from other commands.")
            self.suspend()
            self.active = task = Collection(label, speech.editor, numbered, items=items, last_end=end)
            return self.propose(task, speech)
        parsed = command(text)
        if task and re.match(r"^(?:starting|beginning|start) with ",lead,re.I):
            clean = re.split(r"[.!?]\s+",lead,maxsplit=1)[0].split(" ",2)[-1]
            if clean!=lead.split(" ",2)[-1]:
                task.question = "I heard “"+clean[:60]+"”. Repeat just the item to confirm."
                return Decision(message=task.question)
            parsed = ""
        if task and task.question and key in ("yes","no"):
            return Decision(message=task.question)
        if m := re.fullmatch(r"(?:start )?(?:typing|writing|drafting|type|write|draft) (?:a |the )?(?:new )?message\b[.:, ]*(.*)",lead,re.I):
            self.suspend()
            self.message_draft = (m[1]+text.strip()[len(clean):])[:600] if m[1] else ""
            return Decision(message="Draft only · "+self.message_draft[:160]+" · Verify the recipient before dictating.")
        if not task and re.fullmatch(r"(?:where|how) (?:can|do) i .+",lead,re.I):
            return Decision(command=lead)
        if key in ("show draft", "show the draft", "show my draft", "read draft", "read the draft", "read my draft", "read it back"):
            return Decision(message=self.message_draft or "No pending message.")
        if re.match(r"(?:in (?:another|a new) tab|all chats|my profile|slow down on charts|show |find |select |take me to |[\w ]+, (?:start|open) (?:a )?(?:new )?chat)",lead,re.I):
            self.suspend()
            return Decision(command=lead)
        explicit = re.fullmatch(r"(?:add another|add|append|another) (.+?)(?: to (?:the|this|that) list)?", clean, re.I)
        correction = re.fullmatch(r"(?:no[, ]+)?(?:actually|i meant|make that|scratch that)[, ]+(.+)", clean, re.I)
        if not task and self.suspended and explicit:
            return Decision(message="Resume the list before adding items.")
        if (parsed and not (task and explicit)) or SWITCH.match(strip_lead(clean)):
            self.suspend()
            corr = None
            if parsed and parsed.startswith("replace: "):
                corr = Correction(old="", new=parsed.removeprefix("replace: "), label="", raw=clean)
                self.last_correction = corr
            return Decision(command=parsed.removeprefix("replace: "), message="No supported command.",
                            correction=corr)
        if not task:
            if re.fullmatch(r"[\w.-]+\.[a-z]{2,}[.]?", clean, re.I):
                return Decision(message="No site opened. Say Go to followed by the exact website.")
            return Decision(message="No command recognized. Try Open Brave, Go to x.com or Click Settings.")
        if speech.onset - task.last_end > 45:
            self.suspend()
            return Decision(message=self.status())
        if task.duplicate and key in ("no", "no thanks"):
            task.duplicate = ""
            return Decision(message=self.status())
        confirmed = task.duplicate if key == "yes" else ""
        value = confirmed or ((correction or explicit)[1] if correction or explicit else clean)
        values = split_items(value)
        if not values or len(value) > 300 or not all(fragment(v) for v in values):
            return Decision(message="No clear list item.")
        if task.editor and speech.editor != task.editor:
            self.suspend()
            return Decision(message="Editor changed · list paused.")
        task.last_end = end
        task.question = ""
        task.duplicate = ""
        corr = None
        if correction:
            if len(values) != 1 or not task.items or task.pending:
                return Decision(message="Check the last item before correcting it.")
            corr = Correction(old=task.items[-1], new=values[0], label=task.label, raw=clean)
            self.last_correction = corr
            items = task.items[:-1] + values
        elif (not confirmed and not re.match(r"(?:add )?another ", clean, re.I)
              and any(v.casefold() in {item.casefold() for item in task.items} for v in values)):
            task.duplicate = value
            self.mark("clarifying")
            return Decision(message=self.status())
        else:
            items = task.items + values
        if len(task.render(items)) > 8000:
            return Decision(message="List too long to verify.")
        task.items = items
        decision = self.propose(task, speech)
        return replace(decision, correction=corr) if corr else decision

    def dispatched(self):
        self.mark("acting")

    def settle(self, verified):
        if self.inflight:
            edit, self.inflight = self.inflight, None
            task = self.active
            if verified:
                task.pending = None
                lines = edit.after.splitlines()
                task.verified_title = task.title
                task.verified_numbered = task.numbered
                task.verified = tuple(line.partition(" ")[2] for line in lines[bool(task.title):])
            elif edit.attempted.is_set():
                # Only reconcile effects that could have reached the editor.
                # A failed precondition cannot grant ownership of existing text.
                task.pending = edit
            task.blocked = not verified or task.verified != task.items
            self.mark("blocked" if task.blocked else "awaiting")
        else:
            self.mark("finished" if verified else "unconfirmed")
