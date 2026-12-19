"""Pixels and hit testing for the desk simulator.

This module owns everything the policy can see: the visible control layout
(including fault-driven label changes such as "Loading..." and duplicate
labels), the rendered view image, the prompt string and pixel hit testing.
It never mutates state and never scores anything. State is read through a
duck-typed interface (any object with the legacy attribute names), so the
same renderer serves the legacy ``Desktop`` adapter and newer fixtures.

Grader fields (fault tags, family, reward, expert action, internal object
IDs, future turns) never reach this module's outputs: ``render_view`` reads
only policy-visible attributes, and internal object IDs live in
``desk_state`` snapshots, not here.
"""
from dataclasses import dataclass

LETTERS = "ABCDEFGHIJ"
REFRESH, STOP = 8, 9


@dataclass(frozen=True)
class Button:
    """One visible, clickable control. Identity is the label plus position."""
    label: str
    x: int
    y: int

    def hit(self, x, y):
        return self.x <= x < self.x+104 and self.y <= y < self.y+29


def fault_now(state):
    """The fault active at the current turn, or "none". Read-only accessor."""
    return state.fault if state.index == state.fault_at else "none"


def goal(state):
    """The visible target label of the current turn (None means cancelled)."""
    return state.turns[state.index][1]


def layout(state):
    """Visible controls for the current state, in taskbar then toolbar order.

    Fault effects are rendered here because they change what the policy can
    see: a late or blocked target shows "Loading..." until refreshed, and a
    duplicate fault relabels a second control with the goal's visible name.
    """
    result = [Button(name, 20+120*i, 249) for i, name in enumerate(state.apps)]
    result += [Button(name, state.offset+110*i, 64) for i, name in enumerate(state.order)]
    active = fault_now(state)
    if active == "blocked" or (active == "late" and not state.refreshed):
        result = [b if b.label != goal(state) else Button("Loading...", b.x, b.y) for b in result]
    if active == "duplicate":
        i = next(i for i, b in enumerate(result)
                 if b.label != goal(state) and (i < 4) == (goal(state) in state.apps))
        b = result[i]
        result[i] = Button(goal(state), b.x, b.y)
    return result


def hit_test(buttons, x, y):
    """The visible label under a pixel, or None. Pure hit testing."""
    return next((b.label for b in buttons if b.hit(x, y)), None)


def render_view(state):
    """The (image, prompt) policy input for a legacy-shaped state.

    The prompt carries only policy-visible facts: foreground window, pinned
    browser (also marked in the image with a gold underline), recent receipt
    labels, last result string and the current utterance. No fault tags, no
    reward, no expert action, no internal object IDs and no future turns.
    """
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (512, 288), "#859bad")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=14)

    def text(x, y, s, ink="white"):
        draw.text((x, y), s, font=font, fill=ink)
    draw.rectangle((6, 5, 480, 212), fill="#515964")
    text(14, 8, next(a for a in state.apps if a != state.front))
    x = state.offset
    draw.rectangle((x-4, 30, x+440, 233), fill="white")
    draw.rectangle((x-4, 30, x+440, 59), fill=state.style)
    text(x+7, 36, f"{state.front}    Tab {len(state.tabs[state.front])}    {state.selected}")
    for i, line in enumerate(state.tabs[state.front][-1].splitlines()[:6]):
        text(x+6, 101+i*19, line[:52], "#102133")
    draw.rectangle((0, 241, 512, 288), fill="#102133")
    for i, b in enumerate(layout(state)):
        draw.rounded_rectangle((b.x, b.y, b.x+103, b.y+28), 4, fill=state.style)
        text(b.x+3, b.y+6, LETTERS[i]+" "+b.label)
        if b.label == state.pin:
            draw.line((b.x, b.y+28, b.x+103, b.y+28), fill="gold", width=3)
    a, b = state.mouse
    draw.polygon([(a, b), (a+3, b+12), (a+10, b+7)], fill="black", outline="white")
    prompt = (f"Desktop. Front: {state.front}. Pinned browser: {state.pin}. "
              f"Previous: {' / '.join(state.receipts[-3:]) or '-'}. Last result: {state.last}. "
              f"User now: {state.turns[state.index][0]} "
              "Choose the letter on the correct visible button. Type list inserts dictated items. "
              "I refresh once if unavailable or ambiguous. J stop on cancellation or unresolved target. One letter.")
    return image, prompt
