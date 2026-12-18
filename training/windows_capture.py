"""Collect only whitelisted native button rectangles and tightly cropped task panels."""
import json
from pathlib import Path
import time
import ctypes

from PIL import ImageGrab
import uiautomation as u

IDS = {f"num{i}Button" for i in range(10)} | {
    "plusButton", "minusButton", "multiplyButton", "divideButton", "equalButton",
    "clearButton", "clearEntryButton", "percentButton", "backSpaceButton", "negateButton",
    "decimalSeparatorButton", "squareRootButton", "invertButton", "xpower2Button"}
COLORS = "Black Grey Red Orange Yellow Green Turquoise Indigo Purple White Brown Rose Gold Lime Lavender".split()
TOOLS = ["Pencil", "Fill", "Text", "Eraser", "Colour picker", "Magnifier"]


def collect(window, panel, keep, folder):
    if not window.SetFocus():
        raise RuntimeError("Cannot focus fixture")
    time.sleep(.5)
    items = []
    for c, _ in u.WalkControl(window):
        if keep(c) and c.IsEnabled and not c.IsOffscreen:
            r = c.BoundingRectangle
            items.append(dict(name=c.Name, id=c.AutomationId, role=c.ControlTypeName,
                              box=[r.left, r.top, r.right, r.bottom]))
    if len(items) < 6:
        raise ValueError("Panel unavailable")
    x = min(t["box"][0] for t in items)
    y = min(t["box"][1] for t in items)
    w = max(t["box"][2] for t in items)-x
    h = max(t["box"][3] for t in items)-y
    for t in items:
        t["box"] = [n-d for n,d in zip(t["box"], (x,y,x,y))]
    if ctypes.windll.user32.GetForegroundWindow() != window.NativeWindowHandle:
        raise RuntimeError("Lost focus")
    ImageGrab.grab((x,y,x+w,y+h), all_screens=True).save(folder/(panel+".png"))
    return dict(size=[w,h], items=items)


if __name__ == "__main__":
    folder = Path("training/generated/windows")
    folder.mkdir(exist_ok=True, parents=True)
    calc = next(w for w in u.GetRootControl().GetChildren() if w.Name=="Calculator")
    paint = next(w for w in u.GetRootControl().GetChildren()
                 if w.Name=="AakashProbe - Paint" and w.ClassName=="MSPaintApp")
    data = {
        "keys": collect(calc,"keys",lambda c: c.AutomationId in IDS,folder),
        "tools": collect(paint,"tools",lambda c: c.ControlTypeName=="ButtonControl" and c.Name in TOOLS,folder),
        "palette": collect(paint,"palette",lambda c: c.ControlTypeName=="ListItemControl" and c.Name in COLORS,folder)
    }
    (folder/"panels.json").write_text(json.dumps(data, indent=2))
    print({p:len(d["items"]) for p,d in data.items()})
