"""Task-specific sensors and independent outcome checks for Windows 11."""
from pathlib import Path
import re
import subprocess
import time
import uuid
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageGrab
import psutil
import uiautomation as u

from app.drawing import trace
from app.windows_mouse import Mouse, foreground, identity, cursor
from windows_vision import Verifier, WORKFLOW
from training.windows_capture import IDS, COLORS, TOOLS

HOME = Path(__file__).resolve().parent.parent/"runs"/"windows"
CLASSES = {"Paint":"MSPaintApp","Notepad":"Notepad","Calculator":"ApplicationFrameWindow"}


def box(c):
    r = c.BoundingRectangle
    return r.left,r.top,r.right,r.bottom


def visible(c):
    x,y,r,b = box(c)
    return r-x>=6 and b-y>=6 and c.IsEnabled and not c.IsOffscreen


def wait_for(test, error, stop, seconds=2):
    end = time.monotonic()+seconds
    while not stop.is_set():
        value = test()
        if value:
            return value
        if time.monotonic()>=end:
            break
        time.sleep(.08)
    raise RuntimeError(error if not stop.is_set() else "Stopped.")


def open_app(app,stop,image=None,independent=False):
    target = "Dive-"+uuid.uuid4().hex[:12]
    previous = set()
    if app=="Calculator":
        previous = {w.NativeWindowHandle for w in u.GetRootControl().GetChildren()
                    if w.ClassName==CLASSES[app]}
        cmd = ["calc.exe"]
    else:
        HOME.mkdir(exist_ok=True,parents=True)
        if app=="Paint":
            path = HOME/(target+".png")
            with path.open("xb") as stream:
                (image if image is not None else Image.new("RGB",(640,400),"white")).save(stream,"PNG")
            if image is not None:
                with Image.open(path) as saved:
                    if saved.tobytes()!=image.tobytes():
                        raise RuntimeError("Drawing file did not match the canvas.")
            cmd = ["mspaint.exe",str(path)]
        else:
            path = HOME/(target+".txt")
            path.touch(exist_ok=False)
            cmd = ["notepad.exe",str(path)]
    def find():
        for w in u.GetRootControl().GetChildren():
            if w.ClassName!=CLASSES[app] or w.NativeWindowHandle in previous:
                continue
            name = w.Name
            if app=="Calculator" and name=="Calculator" or app!="Calculator" and name.startswith(target):
                return w
    if stop.is_set():
        raise RuntimeError("Stopped.")
    start = cursor()
    subprocess.Popen(cmd)
    window = wait_for(find,"I couldn't find a fresh "+app+" window.",stop,10)
    hwnd = window.NativeWindowHandle
    pid, title, _ = identity(hwnd)
    allowed = {"Paint":"mspaint.exe","Notepad":"notepad.exe","Calculator":"applicationframehost.exe"}
    if psutil.Process(pid).name().lower()!=allowed[app]:
        raise RuntimeError("Unexpected Windows app identity.")
    if stop.is_set() or (not independent and start!=cursor()):
        raise RuntimeError("Pointer moved during launch. I stopped.")
    if foreground()!=hwnd:
        window.SetFocus()
    wait_for(lambda:foreground()==hwnd,"Windows did not activate "+app+".",stop)
    time.sleep(.35)
    if (not independent and cursor()!=start) or identity(hwnd)[:2]!=(pid,title):
        raise RuntimeError("Target changed during launch.")
    return window


class App:
    def __init__(self,app,stop,deadline,vision=None,pointer=None):
        self.app = app
        self.vision = vision
        self.pointer = pointer
        self.window = open_app(app,stop,independent=bool(pointer))
        self.mouse = Mouse(self.window.NativeWindowHandle,stop,deadline)
        self.stop = stop
        self.mouse.independent = bool(pointer)

    def find(self,role,*,name=None,automation=None):
        def locate():
            self.mouse.check()
            matches = []
            for c,_ in u.WalkControl(self.window):
                if c.ControlTypeName!=role+"Control":
                    continue
                if automation is not None and c.AutomationId!=automation:
                    continue
                if name is not None and c.Name!=name:
                    continue
                if visible(c):
                    matches.append(c)
                    if len(matches)>1:
                        return None
            return matches[0] if matches else None
        found = locate()
        if found is None and not self.stop.wait(.16):
            found = locate()
        if found is None:
            raise RuntimeError("No unique "+(name or automation or role)+" after refresh. Check the layout.")
        return found

    def click(self,c):
        bounds = box(c)
        if self.vision and self.app!="Notepad":
            candidates = []
            for element,_ in u.WalkControl(self.window):
                if element.ControlTypeName!=c.ControlTypeName:
                    continue
                if self.app=="Calculator":
                    if element.AutomationId not in IDS:
                        continue
                elif element.Name not in (TOOLS if c.ControlTypeName=="ButtonControl" else COLORS):
                    continue
                if visible(element):
                    candidates.append((element.Name,box(element)))
            self.vision.verify(c.Name,candidates,self.mouse)
        x,y,r,b = bounds
        pt = ((x+r)//2,(y+b)//2)
        if self.pointer:
            self.pointer("aim",pt)
            self.stop.wait(.32)
            self.mouse.check(pt)
        else:
            self.mouse.glide(pt)
        if not visible(c) or bounds!=box(c):
            raise RuntimeError("The control moved.")
        hit = u.ControlFromPoint(*pt)
        if hit and hit.ControlTypeName in ("ImageControl","TextControl"):
            hit = hit.GetParentControl()
        if not hit or not u.ControlsAreSame(hit,c):
            raise RuntimeError("Another control is under the pointer.")
        if self.pointer:
            self.mouse.check(pt)
            if self.app=="Calculator":
                if not c.GetInvokePattern().Invoke():
                    raise RuntimeError("Calculator did not accept the action.")
            elif self.app=="Notepad":
                if not c.SetFocus():
                    raise RuntimeError("Could not focus the draft.")
            else:
                raise RuntimeError("Unsupported pointer action.")
            self.pointer("hide",None)
        else:
            self.mouse.press()

    def calculate(self,a,op,b,expected):
        output = self.find("Text",automation="CalculatorResults")
        def read():
            self.mouse.check()
            return re.sub(r"[^0-9-]","",output.Name.replace("−","-"))
        if read()!="0":
            raise RuntimeError("Calculator is not empty. Open a fresh instance.")
        for number,operation in ((a,op),(b,"equal")):
            for i,d in enumerate(number):
                self.click(self.find("Button",automation=f"num{d}Button"))
                wait_for(lambda:read()==number[:i+1],"The digits didn't match. I stopped.",self.stop)
            self.click(self.find("Button",automation=operation+"Button"))
        wait_for(lambda:read()==expected,"Calculator disagrees with the preview.",self.stop)
        return expected

    def note(self,text,chunks=()):
        editor = self.find("Document")
        def read():
            self.mouse.check()
            return editor.GetTextPattern().DocumentRange.GetText(305).rstrip("\r\n")
        if read():
            raise RuntimeError("The Notepad document is not empty.")
        self.click(editor)
        if read():
            raise RuntimeError("The Notepad document changed.")
        if chunks and " ".join(chunks)!=text:
            raise RuntimeError("Draft chunks no longer match.")
        prefix = ""
        for chunk in chunks or (text,):
            if self.stop.is_set() or read()!=prefix or not editor.HasKeyboardFocus:
                raise RuntimeError("Draft or focus changed. Stopped before the next chunk.")
            def suffix():
                current = read()
                if not current.startswith(prefix):
                    raise RuntimeError("Previous draft text changed.")
                return current[len(prefix):]
            part = (" " if prefix else "") + chunk
            self.mouse.write(part,lambda:editor.HasKeyboardFocus,suffix)
            prefix += part
            if read()!=prefix:
                raise RuntimeError("Draft chunk not confirmed.")
        wait_for(lambda:read()==text,"The Notepad text didn't match. Check the draft.",self.stop)
        return text

    def draw(self,strokes):
        self.click(self.find("Button",automation="PencilTool"))
        canvas = self.find("Group",automation="image")
        bounds = box(canvas)
        l,t,r,b = bounds
        if min(r-l,b-t)<200 or abs((r-l)/(b-t)-1.6)>.02:
            raise RuntimeError("Show the whole Paint canvas and try again.")
        def pixels():
            self.mouse.check()
            if bounds!=box(canvas) or "pencil" not in canvas.Name.lower():
                raise RuntimeError("Paint changed canvas or tool. Select Pencil and try again.")
            return ImageGrab.grab(bounds,all_screens=True)
        # Paint draws resize handles over the outside pixels of the UIA rectangle.
        if np.min(np.array(pixels())[4:-4,4:-4])<235:
            raise RuntimeError("I need an unobstructed white canvas.")
        current = None
        for name,color,points in strokes:
            if current!=color:
                self.click(self.find("ListItem",name=color))
                current = color
            before = np.asarray(pixels())
            path = [(l+round(x*(r-l)/640),t+round(y*(b-t)/400)) for x,y in points]
            self.mouse.glide(path[0])
            self.mouse.press(path[1:])
            samples = list(trace([list(p) for p in points],spacing=6))
            def check_ink():
                after = np.asarray(pixels())
                changed = np.any(before!=after,axis=2)
                hits = 0
                for x,y in samples:
                    i,j = round(y*(b-t)/400),round(x*(r-l)/640)
                    hits += int(changed[max(i-3,0):i+4,max(j-3,0):j+4].any())
                return hits>=len(samples)*.70
            wait_for(check_ink,"I couldn't verify the "+name+" stroke. Check Paint.",self.stop,.45)
        return pixels()


def execute(goals,stop,progress,prior=None,vision=False,pointer=None):
    with Verifier(stop,WORKFLOW) if vision else nullcontext() as verifier:
        return run_goals(goals,stop,progress,prior,verifier,pointer)


def run_goals(goals,stop,progress,prior,verifier,pointer=None):
    deadline = time.monotonic()+120
    result = prior
    for i,g in enumerate(goals):
        if stop.is_set() or time.monotonic()>=deadline:
            raise RuntimeError("Stopped.")
        progress(i,g.app,None)
        if pointer and g.app=="Paint":
            from app.agent_cursor import render_image
            image = render_image(g.payload,pointer,stop,deadline)
            open_app("Paint",stop,image,independent=True)
            progress(i,g.app,True)
            continue
        app = App(g.app,stop,deadline,verifier,pointer)
        if g.app=="Calculator":
            value = result = app.calculate(*g.payload)
            if value!=g.payload[-1]:
                raise RuntimeError("Unexpected result. Stopped before the next step.")
        elif g.app=="Notepad":
            text = g.payload[0].replace("{result}",result or "")
            if text!=g.title:
                raise RuntimeError("Draft differs from preview.")
            value = app.note(text, g.payload[1]) if len(g.payload)==2 else app.note(text)
            if value!=text:
                raise RuntimeError("Unexpected draft. Stopped before the next step.")
        elif g.app=="Paint":
            value = app.draw(g.payload)
        else:
            raise ValueError("Unsupported Windows app.")
        progress(i,g.app,value)
    return result
