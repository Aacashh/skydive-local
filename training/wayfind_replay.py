"""Build local-only regression data from existing logs and saved audio decodes."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from decision import Observation
from tools.navigation_eval import predict
from .wayfinding import candidate, render

OUT = Path("runs/wayfinding")
STORY = dict(controls=[("button","Your story"),("button","Rin's story"),("link","Kai's story")],
             expected="button Rin's story")
FEED = dict(controls=[("document","Feed")],expected="scroll down large Feed")
DEVICES = dict(app="Bluetooth & devices",controls=[("group","Demo JBL"),("button","Connect"),
               ("group","Headphones"),("button","Connect")],parents={"1":0,"3":2},expected="connect Demo JBL")
BLOCK = dict(expected="blocked")
LOGS = {
    "20261221-041452": {12:dict(expected="open WhatsApp"),15:BLOCK,
        22:dict(controls=[("item","Network & internet"),("item","System")],expected="item Network & internet")},
    "20261221-043921": {9:BLOCK},
    "20261221-155355": {2:dict(expected="open WhatsApp"),5:BLOCK},
    "20261221-155722": {4:BLOCK,5:dict(expected="browser_visit https://x.com")},
    "20261222-000448": {
        6:dict(expected="open Brave"),7:BLOCK,8:dict(expected="visit https://x.com"),
        9:dict(controls=[("link","Notifications"),("tab","Mentions")],expected="link Notifications"),
        11:dict(controls=[("tab","Mentions"),("link","Mentions")],expected="tab Mentions"),
        15:dict(controls=[("button","Settings")],expected="button Settings"),
        19:dict(expected="visit https://instagram.com"),22:dict(expected="open WhatsApp"),
        23:dict(app="Messages",controls=[("item","Brothers"),("item","Other")],expected="item Brothers"),
        24:dict(app="Messages",controls=[("item","Video"),("item","Brothers")],expected="item Video"),
        27:dict(controls=[("button","Profile")],expected="button Profile"),
        30:dict(controls=[("item","System"),("item","Devices")],expected="item System"),
        31:dict(controls=[("item","Bluetooth & devices")],expected="item Bluetooth & devices"),
        32:dict(DEVICES,expected="blocked"),33:DEVICES,34:BLOCK,
        37:dict(expected="visit https://instagram.com"),39:dict(FEED,expected="scroll down small Feed"),40:STORY}
}


def cases():
    for stamp, turns in LOGS.items():
        path, = Path("runs/live-logs").glob(f"live-{stamp}-*.log")
        text = path.read_text(encoding="utf-8-sig")
        commands = {int(k):v for k,v in re.findall(r"#(\d+)  Command  (.*?)  \|",text)}
        for i,case in turns.items():
            yield "logs",f"{stamp}#{i}",commands[i],case
    refs = json.loads(Path("human_references.json").read_text(encoding="utf8"))
    selected = {}
    for r in refs:
        case = r if "expected" in r else {
            "show me the first person's story":STORY, "scroll down":FEED,
            "then go to calls":dict(app="Messages",controls=[("tab","Calls"),("tab","Chats")],expected="tab Calls"),
            "scroll down in my chats on the left side":dict(app="Messages",controls=[("list","Chats"),("document","Thread")],
                                                           expected="scroll down large Chats")
        }.get(r["reference"])
        if case:
            key = r["file"],r["start"]
            selected[key] = case
            yield "reference",str(key),r["reference"],case
    with open("runs/human-eval/comparison.csv",encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            key = row["file"],float(row["start"])
            if key in selected:
                yield "asr/"+row["model"],str(key),row["text"],selected[key]


def model_case(text,case):
    """Score target ranking separately from app launch and speech routing."""
    controls = case.get("controls",[])
    if not controls:
        return
    expected = case["expected"]
    options = []
    for i,(role,name) in enumerate(controls):
        if role=="group":
            continue
        if role in ("document","list"):
            for direction in ("up","down"):
                for size in ("small","large"):
                    options.append((candidate("scroll",direction+" "+size,role,name,i),
                                    f"scroll {direction} {size} {name}"))
            continue
        parent = case.get("parents",{}).get(str(i))
        group = controls[parent][1] if parent is not None else ""
        options.append((candidate("open",name,role,group,i),"connect "+group if group else role+" "+name))
    options.extend([(candidate("clarify"),"blocked"),(candidate("finish"),"finish")])
    title = case.get("app","Browser")
    view = Observation(0,0,0,0,text,foreground=title,scope=title,candidates=tuple(c for c,k in options))
    labels = [k for c,k in options]
    if labels.count(expected)!=1:
        return
    return dict(prompt=render(view),labels=labels,expected=expected)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows = []
    for source,key,text,case in cases():
        result = predict(text,case)
        rows.append(dict(source=source,key=key,expected=case["expected"],actual=result,
                         ok=result==case["expected"],ranking=model_case(text,case)))
    totals = Counter(r["source"] for r in rows)
    correct = Counter(r["source"] for r in rows if r["ok"])
    (OUT/"replay.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    for k,n in totals.items():
        print(k,correct[k],"/",n)
    print("Local ranking examples",sum(bool(r["ranking"]) for r in rows))


if __name__=="__main__":
    main()
