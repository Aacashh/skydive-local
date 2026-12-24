"""Run ONE private evaluation task inside a reset Windows guest.

Default mode only prints the synthetic task. No host desktop API is imported there.
Requires a provisioned disposable guest named DiveLab-* and an explicit --execute.
The hypervisor owner is responsible for snapshot restore between trials.
"""
import argparse
import itertools
import json
import platform
import socket
from threading import Event
from time import monotonic

from training.operator_data import tasks,SIZES
from training.operator_env import PATHS,SYMBOLS
from training.paint_score import score

# Default English Windows Paint palette. Verify against a new app version before scoring.
RGB = {"Red":(237,28,36),"Black":(0,0,0),"Green":(34,177,76),"Indigo":(63,72,204),
       "Orange":(255,127,39),"Purple":(163,73,164),"Brown":(185,122,87),"Turquoise":(0,162,232)}


def fixture(split,index):
    if split not in ("dev","test") or not 0<=index<SIZES[split]:
        raise ValueError("Choose a held-out fixture ID")
    task = next(itertools.islice(tasks(split),index,index+1))
    # Only clean simulator cases have a one-to-one guest counterpart.
    if task.fault!="clean":
        raise ValueError("Use clean fixture IDs 0, 1 or 7 modulo 8")
    return task


def goals(task):
    from app.native_plan import desktop_plan,Goal
    prefix = desktop_plan(f"calculate {task.a} {SYMBOLS[task.op]} {task.b} then note {task.caption} = {{result}}")
    points = tuple((4*x,4*y) for x,y in PATHS[task.shape])
    return (*prefix,Goal("Paint",task.shape,((task.shape,task.color,points),)))


def check_canvas(canvas,task):
    from PIL import Image
    w,h = canvas.size
    # Ignore the four-pixel edge used for Paint resize handles.
    inner = canvas.crop((4,4,w-4,h-4))
    points = [(round(x*w/160)-4,round(y*h/100)-4) for x,y in PATHS[task.shape]]
    return score(Image.new("RGB",inner.size,"white"),inner,points,RGB[task.color])


def evaluate(task,adapter=None):
    if platform.system()!="Windows" or not socket.gethostname().lower().startswith("divelab-"):
        raise RuntimeError("This test is restricted to explicitly prepared DiveLab-* Windows guests.")
    from app.windows_apps import App
    from app.windows_guard import EmergencyKey
    from windows_vision import Verifier
    from contextlib import nullcontext
    from app.windows_mouse import identity
    stop = Event()
    report = dict(verified=False,adapter=adapter)
    calc,note,paint = goals(task)
    with EmergencyKey(lambda _:stop.set()), Verifier(stop,adapter) if adapter else nullcontext() as model:
        if stop.wait(2):
            raise RuntimeError("Cancelled")
        start = monotonic()
        deadline = start+120
        calculator = App(calc.app,stop,deadline,model)
        result = calculator.calculate(*calc.payload)
        output = calculator.find("Text",automation="CalculatorResults")
        report["calculator_s"] = round(monotonic()-start,3)
        editor = App(note.app,stop,deadline,model)
        editor.note(note.payload[0].replace("{result}",result))
        document = editor.find("Document")
        report["notepad_s"] = round(monotonic()-start-report["calculator_s"],3)
        painter = App(paint.app,stop,deadline,model)
        canvas = painter.draw(paint.payload)
        painter.mouse.check()
        for app in (calculator,editor):
            if identity(app.mouse.hwnd)!=app.mouse.bound:
                raise RuntimeError("An earlier window changed")
        report["canvas"] = check_canvas(canvas,task)
        report["display_ok"] = output.Name.replace("−","-").replace(",","").split()[-1]==str(task.answer)
        report["note_ok"] = document.GetTextPattern().DocumentRange.GetText(305).rstrip("\r\n")==(
            f"{task.caption} = {task.answer}")
        report["elapsed_s"] = round(monotonic()-start,3)
        report["verified"] = (not stop.is_set() and report["display_ok"] and report["note_ok"]
                              and report["canvas"]["accepted"] and not painter.mouse.down)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--adapter",help="Use a local veto with run-name/supervised or run-name/reward")
    args = p.parse_args()
    task = fixture(args.split,args.index)
    if not args.execute:
        print("Offline preview",[(g.app,g.title) for g in goals(task)])
        return
    result = evaluate(task,args.adapter)
    print(json.dumps(dict(split=args.split,index=args.index,**result)))
    if not result["verified"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
