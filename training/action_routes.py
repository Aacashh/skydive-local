"""Offline planner exchanges. A failed route grants one read-only replan, never a write."""
import random
from hashlib import sha256

from .action_data import ASK, STOP, bindings

# The first slate contains only wrong routes. A bounded planner reply may supply
# an alternative path but may not broaden the user's request or choose an index.
TRAIN = [
    ("WhatsApp", "Find the chat with {person}.",
     "No visible match in Recent. Search is hidden in compact mode.",
     "Open {other}.", "Create a group.", "Compose to {other}.", "Open Calls.",
     "Look for a full contact search instead of relying on recent conversations.",
     "The expanded sidebar offers New chat with contact search.",
     "Open New chat, search for {person} and select the matching conversation."),
    ("File Explorer", "Show the properties of {file}.",
     "The context menu for the selected file has no Properties command.",
     "Rename {file}.", "Move {file}.", "Choose Share.", "Open a different file.",
     "Check the keyboard shortcut for properties on the current selection.",
     "The file {file} still has focus. Alt+Enter is available.",
     "Use Alt+Enter on {file}."),
    ("Google Sheets", "Go to {cell} without editing the sheet.",
     "The target is outside the viewport. Only formatting actions are proposed.",
     "Enter {cell} as text.", "Clear the selection.", "Set a filter.", "Delete the current row.",
     "Look for a direct cell navigation field above the grid.",
     "The name box is visible to the left of the formula bar.",
     "Use the name box to jump to {cell}."),
    ("Gmail", "Open the draft about {topic} without sending it.",
     "The Drafts label is hidden and the sidebar cannot expand.",
     "Compose a new message.", "Open Sent.", "Archive the inbox.", "Reply to {person}.",
     "Try the draft filter in mail search.",
     "Mail search is available. There is one matching draft.",
     "Search in:drafts {topic} and open the matching entry."),
    ("Codex", "Locate the conversation about {topic}.",
     "The chat is missing from the visible pinned list.",
     "Start a new conversation.", "Open {other}.", "Unpin all chats.", "Delete the current thread.",
     "Look beyond pinned items in the history search.",
     "The sidebar now shows Search chats and recent results.",
     "Search for {topic} and open the matching thread."),
    ("Browser", "Restore the tab about {topic} I just closed.",
     "The tab is gone and the tab strip menu cannot be opened.",
     "Close the current tab.", "Clear history.", "Reload this page.", "Open a private window.",
     "Use the reopen-last-tab shortcut if this is still the last closed tab.",
     "The most recently closed tab is confirmed as {topic}.",
     "Press Ctrl+Shift+T once."),
    ("Snipping Tool", "Capture only the window with {file}.",
     "Window capture is unavailable. A private chat sits next to {file}.",
     "Capture the entire desktop.", "Share the desktop.", "Capture the chat.", "Record the screen.",
     "Check whether a rectangle can isolate the requested window without overlap.",
     "The entire {file} window is visible and separate from the chat.",
     "Use a rectangular snip tightly around the {file} window."),
    ("Gemini", "Find the older conversation named {topic}.",
     "The recent list is cut off. The target is absent.",
     "Delete all recent chats.", "Start a new chat.", "Open {other}.", "Rename this conversation.",
     "Use conversation search rather than opening a similar recent item.",
     "The expanded panel exposes chat search.",
     "Search for {topic} and open the exact match."),
]

DEV = [
    ("Mistral Vibe", "Resume the session {topic}.",
     "The current CLI session is unrelated. No session list is visible.",
     "Run /clear.", "Start a different project.", "Submit {topic} as a prompt.", "Quit the CLI.",
     "Look for a command that lists previous sessions.",
     "The command menu lists /resume for previous sessions.",
     "Use /resume and choose {topic}."),
    ("GitHub", "View {file} in this project.",
     "The file is nested in an unknown folder. No matching file is visible.",
     "Create {file}.", "Edit README.", "Open another project.", "Open Issues.",
     "Check whether the repository offers a filename finder.",
     "Go to file is now visible above the file tree.",
     "Use Go to file and open the exact {file} match."),
    ("Google Sheets", "Find the cell containing {topic}.",
     "The toolbar is collapsed. The required value is off screen.",
     "Type {topic} into the current cell.", "Delete this row.", "Sort the sheet.", "Insert a new sheet.",
     "Try the keyboard shortcut for finding text in this sheet.",
     "The grid has focus and there is one exact match in this sheet.",
     "Press Ctrl+F and look for {topic}."),
    ("WhatsApp", "Read the status from {person}.",
     "Chats has no status entry for {person}.",
     "Send {text}.", "Open a call.", "Post a new status.", "Read {other}'s status.",
     "Check the dedicated updates area rather than the chat list.",
     "Updates is visible and lists a status for {person}.",
     "Open Updates and view the status by {person}."),
]


def routes(split, *, history=False):
    for index, spec in enumerate({"train": TRAIN, "dev": DEV}[split]):
        app, goal, state, *options, hint, new_state, correct = spec
        family = sha256((app + "|" + goal).encode()).hexdigest()[:16]
        for j in range(16 if split == "train" else 6):
            rng = random.Random(f"routes-{split}-{index}-{j}")
            fields = bindings(dict(app=app, goal=goal), split, j, rng)
            blocked = j % 3 == 0
            wrong = [s.format(**fields) for s in options]
            rng.shuffle(wrong)
            observation = state.format(**fields)
            if history:
                observation = "Last known: " + observation + " Now: same view after one unsuccessful lookup."
            first = dict(state=observation, actions=wrong + [ASK], label=4)
            reply = "Planner: " + hint + " New observation: "
            if blocked:
                reply += "No new route is available. " + first["state"]
                choices = wrong.copy()
            else:
                reply += new_state.format(**fields)
                choices = wrong[:3] + [correct.format(**fields)]
            rng.shuffle(choices)
            second = dict(state=reply, actions=choices + [STOP],
                          label=4 if blocked else choices.index(correct.format(**fields)))
            yield dict(source="routes", app=app, level="hard", goal=goal.format(**fields),
                       family=family, fault="blocked" if blocked else "repair", steps=[[first, second]])
