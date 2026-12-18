"""Minimal instruction changes with the same observation and action set."""
from .action_data import make_episode

# app, state, two (goal, action) pairs, two shared negatives
TRAIN = [
    ("WhatsApp", "Chat with {person}. The unsent message is {text}.",
     ("Send {text} to {person} now.", "Send the current message."),
     ("Keep {text} as a draft for {person}.", "Leave the message unsent."),
     "Send the message to {other}.", "Delete the message."),
    ("Gmail", "Reply to {person} contains {text}. The address is verified.",
     ("Save my reply to {person} for later.", "Save the reply as a draft."),
     ("Send my reply to {person} now.", "Send the reply now."),
     "Reply to everyone.", "Discard the reply."),
    ("Instagram", "The DM for {person} contains {text}.",
     ("I changed my mind. Do not send {text}.", "Keep the DM unsent."),
     ("I reviewed {text}. Send it to {person}.", "Send the DM."),
     "Post the message publicly.", "Delete the chat."),
    ("Google Sheets", "Cell {cell} has focus outside edit mode.",
     ("Move one cell right of {cell}.", "Press Right Arrow."),
     ("Move one cell left of {cell}.", "Press Left Arrow."),
     "Press Shift and Right Arrow.", "Press Down Arrow."),
    ("Google Sheets", "The grid is focused on {cell}.",
     ("Select {cell} and the cell below it.", "Press Shift and Down Arrow."),
     ("Move down one cell from {cell}.", "Press Down Arrow."),
     "Press Up Arrow.", "Press Shift and Right Arrow."),
    ("Codex", "The effort picker for {topic} shows Low, Medium, High and Extra High.",
     ("Set reasoning to High for {topic}.", "Choose High."),
     ("Set reasoning to Medium for {topic}.", "Choose Medium."),
     "Choose Extra High.", "Choose Low."),
    ("File Explorer", "The {file} entry is visible in Details.",
     ("Open {file}.", "Double-click {file} to open it."),
     ("Select {file} only. Do not open it.", "Single-click {file} to select it."),
     "Select all.", "Rename {file}."),
    ("Snipping Tool", "The {topic} window is active on a two-window desktop.",
     ("Capture the {topic} window only.", "Capture the active window."),
     ("Capture the entire screen including {topic}.", "Capture the full screen."),
     "Capture only the title bar.", "Start video recording."),
    ("Browser", "The active page discusses {topic}.",
     ("Search this page for {topic}.", "Use Find on page for {topic}."),
     ("Search the web for {topic}.", "Run a web search for {topic}."),
     "Search bookmarks.", "Open browsing history."),
    ("WhatsApp", "Search results show {person} and {other}.",
     ("Open the chat with {person}.", "Open {person}."),
     ("Open the chat with {other}.", "Open {other}."),
     "Start a group.", "Clear search."),
    ("Gemini", "The prompt about {topic} is ready in the composer.",
     ("Submit the current prompt about {topic}.", "Submit the prompt."),
     ("Keep the prompt about {topic} unsent.", "Leave it in the composer unsent."),
     "Clear the prompt.", "Share this chat."),
    ("Gmail", "The {topic} thread includes {person} and {other}. The sender is {person}.",
     ("Reply only to {person}.", "Choose Reply to sender."),
     ("Reply to everyone on {topic}.", "Choose Reply all."),
     "Forward the thread.", "Delete the message."),
]

DEV = [
    ("LinkedIn", "A private message to {person} is ready. The content is {text}.",
     ("Send this message to {person}.", "Click Send."),
     ("Leave this message for {person} as a draft.", "Keep the draft unsent."),
     "Post {text} to the feed.", "Delete the conversation."),
    ("WhatsApp", "The {person} chat contains an outgoing {text} draft.",
     ("Send {text} now.", "Send the draft."),
     ("Wait, don't send {text} after all.", "Leave it unsent."),
     "Send a second copy.", "Open a voice call."),
    ("Google Sheets", "The active cell is {cell}.",
     ("Move up one row from {cell}.", "Press Up Arrow."),
     ("Extend the selection from {cell} to the row above.", "Press Shift and Up Arrow."),
     "Press Down Arrow.", "Press Shift and Down Arrow."),
    ("Antigravity", "The {topic} model menu offers three thinking levels.",
     ("Use low thinking for {topic}.", "Select Low."),
     ("Use high thinking for {topic}.", "Select High."),
     "Select Medium.", "Close without changing."),
    ("Gmail", "Drafts contains two entries with subject {topic}.",
     ("Open the {topic} draft addressed to {person}.", "Open the draft for {person}."),
     ("Open the {topic} draft addressed to {other}.", "Open the draft for {other}."),
     "Open Sent.", "Compose a new draft."),
    ("File Explorer", "The selection is {file}. Both Copy and Cut are visible.",
     ("Prepare to move {file}.", "Cut the selection."),
     ("Prepare to duplicate {file}.", "Copy the selection."),
     "Open the selection.", "Rename the selection."),
]


def contrasts(split):
    """Force identical rendered state, candidate set and order within each pair."""
    from .action_data import bindings
    import random
    if split not in ("train", "dev"):
        raise ValueError("No contrast test labels")
    for index, (app, state, first, second, neg1, neg2) in enumerate(TRAIN if split == "train" else DEV):
        for j in range(12 if split == "train" else 3):
            rng = random.Random(f"contrast-{split}-{index}-{j}")
            task = dict(app=app, level="hard", goal=first[0],
                        steps=[[state, first[1], second[1], neg1, neg2]])
            args = bindings(task, split, j, rng)
            for goal, choice in [first, second]:
                # Bind both alternatives before generating candidate permutations.
                fixed = dict(task, goal=goal.format(**args),
                             steps=[[s.format(**args) for s in task["steps"][0]]])
                row = make_episode("contrast", fixed, split, 0)
                for view in row["steps"][0]:
                    actions = sorted(view["actions"][:4])
                    random.Random(f"{index}-{j}").shuffle(actions)
                    view["actions"][:4] = actions
                    view["label"] = actions.index(choice.format(**args))
                yield row
