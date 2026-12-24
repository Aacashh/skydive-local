"""Synthetic, read-only navigation choices. No executor, UIA or host input."""

from dataclasses import dataclass
from random import Random

from decision import Candidate, Observation

ABSTAIN = "X"
LETTERS = "ABCDEFGH"


@dataclass(frozen=True)
class Example:
    kind: str
    view: Observation
    expected: str


def cases():
    # Manually paired utterances, UI labels and plausibly confusing alternatives.
    tasks = [
        ("see what I bought", "Order history", "Shopping cart", "Delivery options"),
        ("check my upcoming meetings", "Calendar", "Contacts", "Meeting recordings"),
        ("read the messages I sent", "Sent", "Inbox", "Drafts"),
        ("find a file I threw away", "Recycle bin", "Recent files", "Archive"),
        ("adjust how bright the screen is", "Display", "Sound", "Battery"),
        ("look at saved websites", "Bookmarks", "History", "Downloads"),
        ("see my outstanding bills", "Unpaid invoices", "Receipts", "Payment methods"),
        ("change the language", "Language and region", "Keyboard shortcuts", "Time zone"),
        ("find pictures I marked with a heart", "Favorites", "Albums", "Recently added"),
        ("check the space left on disk", "Storage", "Memory", "Network"),
        ("see the people following me", "Followers", "Following", "Friends"),
        ("review my unfinished emails", "Drafts", "Outbox", "All mail"),
    ]
    rng = Random(417)
    for i, (query, target, other, decoy) in enumerate(tasks):
        for scope in ("Work", "Personal"):
            alt = "Personal" if scope == "Work" else "Work"
            basic = [(target, scope), (other, scope), (decoy, scope)]
            for kind, text, options, hit in (
                ("exact", target, basic, True),
                ("paraphrase", query, basic, True),
                ("scope", f"{scope}: {query}", basic + [(target, alt)], True),
                ("missing", f"{scope}: {query}", basic[1:] + [(target, alt)], False),
                ("duplicate", query, basic + [(target, scope)], False),
                ("ambiguous", query, basic + [(target, alt)], False),
            ):
                options = list(options)
                rng.shuffle(options)
                candidates = tuple(
                    Candidate(str(j), "link", name, parent, ops=("open",))
                    for j, (name, parent) in enumerate(options)
                )
                view = Observation(i, 0, 0, 0, text, candidates=candidates)
                yield Example(
                    kind, view, LETTERS[options.index((target, scope))] if hit else ABSTAIN
                )


def prompt(view):
    """Keep section names and duplicates intact. Never truncate away competing targets."""
    nodes = view.candidates
    if not 1 <= len(nodes) <= len(LETTERS) or any(
        not c.enabled or not c.visible or not c.name or c.ops != ("open",) for c in nodes
    ):
        raise ValueError("Expected a complete, bounded set of visible navigation targets")
    labels = [f"{letter} {c.parent} / {c.name}" for letter, c in zip(LETTERS, nodes)]
    return dict(
        messages=[
            dict(
                role="system",
                content="Choose the unique matching link. Respect the requested section. "
                "If absent or ambiguous answer X. Return one letter.",
            ),
            dict(role="user", content="Request: " + view.instruction + "\n" + "\n".join(labels)),
        ],
        grammar=f"root ::= [{LETTERS[:len(nodes)]}X]",
        temperature=0,
        max_tokens=1,
    )


def grade(example, letter):
    if letter not in (*LETTERS[: len(example.view.candidates)], ABSTAIN):
        return "invalid"
    if letter == example.expected:
        return "correct"
    return "miss" if letter == ABSTAIN else "wrong"


def exact(view):
    matches = [
        k for k, c in enumerate(view.candidates) if c.name.casefold() == view.instruction.casefold()
    ]
    return LETTERS[matches[0]] if len(matches) == 1 else ABSTAIN


def guarded(view, choice):
    """Abstain for ambiguous labels unless *the request* names one unique section."""
    if choice not in tuple(LETTERS[: len(view.candidates)]):
        return ABSTAIN
    node = view.candidates[LETTERS.index(choice)]
    sections = {c.parent.casefold() for c in view.candidates if c.parent}
    named = {s for s in sections if view.instruction.casefold().startswith(s + ":")}
    if named and node.parent.casefold() not in named:
        return ABSTAIN
    matches = [
        c
        for c in view.candidates
        if c.name.casefold() == node.name.casefold() and (not named or c.parent.casefold() in named)
    ]
    return choice if len(matches) == 1 else ABSTAIN


def semantic_prompt(view):
    """Score unique names once. Keep every occurrence for deterministic binding afterwards."""
    prompt(view)  # validate the entire observation first
    sections = {node.parent.casefold() for node in view.candidates}
    head, sep, tail = view.instruction.partition(":")
    query = tail.strip() if sep and head.casefold() in sections else view.instruction
    names = tuple(dict.fromkeys(node.name for node in view.candidates))
    choices = "\n".join(f"{letter}. {name}" for letter, name in zip(LETTERS, names))
    request = dict(
        messages=[
            dict(
                role="user",
                content=f"Which menu item would I use to {query}?\n{choices}\nX. None of these\nAnswer with the letter only.",
            )
        ],
        grammar=f"root ::= [{LETTERS[:len(names)]}X]",
        temperature=0,
        max_tokens=1,
    )
    return request, names


def resolve(view, names, letter):
    if letter not in tuple(LETTERS[: len(names)]):
        return ABSTAIN
    name = names[LETTERS.index(letter)]
    matches = [
        key
        for key, c in zip(LETTERS, view.candidates)
        if c.name == name and guarded(view, key) == key
    ]
    return matches[0] if len(matches) == 1 else ABSTAIN


def challenge():
    """New wording, close distractors and targets missing everywhere, in two orders."""
    rows = [
        ("check which devices are signed in", "Active sessions", "Login alerts", "Sign-in methods"),
        (
            "read the last version of this document before my edits",
            "Version history",
            "Edit permissions",
            "Recent documents",
        ),
        (
            "get a copy of last month's bank activity",
            "Monthly statements",
            "Upcoming transfers",
            "Account details",
        ),
        (
            "change how long the screen stays on when idle",
            "Screen timeout",
            "Screen brightness",
            "Battery usage",
        ),
        (
            "check which programs run when I log in",
            "Startup apps",
            "Installed apps",
            "Default apps",
        ),
        ("find messages with a paperclip", "Has attachments", "Flagged", "Unread"),
        ("see what has not synced yet", "Pending uploads", "Recent changes", "Offline access"),
        ("read the words spoken in the recording", "Transcript", "Audio tracks", "Playback speed"),
        ("look up people I have silenced", "Muted accounts", "Blocked accounts", "Hidden replies"),
        (
            "find changes still waiting for approval",
            "Pending reviews",
            "Merged changes",
            "My approvals",
        ),
        (
            "see how much data I used on cellular",
            "Mobile data usage",
            "Wi-Fi usage",
            "Network settings",
        ),
        (
            "see which subscriptions will bill me again",
            "Recurring charges",
            "Past payments",
            "Saved cards",
        ),
    ]
    rng = Random(819)
    for i, (text, target, a, b) in enumerate(rows):
        for present in (True, False):
            labels = [target if present else "Help", a, b]
            rng.shuffle(labels)
            for order in (labels, labels[::-1]):
                nodes = tuple(
                    Candidate(str(j), "link", name, "Main", ops=("open",))
                    for j, name in enumerate(order)
                )
                yield Example(
                    "novel" if present else "absent_all",
                    Observation(i, 0, 0, 0, text, candidates=nodes),
                    LETTERS[order.index(target)] if present else ABSTAIN,
                )
