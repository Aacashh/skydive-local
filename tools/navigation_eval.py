"""Read-only Live routing evaluation against a simulated foreground and accessible view."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import json
from pathlib import Path

from app.conversation import Session, Speech, Utterances
from app.interface import Control
from app import live_plan
from app import windows_direct


def predict(text, case):
    title = case.get("app","Brave")
    target = (7,(42,title))
    speech = Speech(1,None)
    onset = SimpleNamespace(focused=True,target_tag="fixture")
    nodes = {(i,):(Control((i,),role,name,(0,i*40,100,i*40+40),
                           scroll=50 if role in ("list","document") else None,
                           parent=(case["parents"][str(i)],) if str(i) in case.get("parents",{}) else ()),None)
             for i,(role,name) in enumerate(case.get("controls",[]))}
    apps = [dict(Name=name,AppID=name) for name in ("Brave","WhatsApp","Notepad","ChatGPT")]
    with patch.multiple(live_plan, foreground=lambda:7, identity=lambda h:target[1],
                        executable=lambda b:title.lower()+".exe", inspect=lambda *_,**kw:nodes), \
         patch.multiple(windows_direct, installed_apps=lambda:apps, identity=lambda h:target[1],
                        executable=lambda b:title.lower()+".exe", pinned_browser=lambda:"brave"):
        raw = Utterances().accept(text,target,speech,2)
        session = Session()
        session.window_title = title
        cmd = session.resolve(raw,speech,2).command if raw else ""
        if not cmd:
            return "blocked"
        if not cmd.lower().startswith(("open ", "click ", "visit ", "to ", "go to ", "navigate to ",
                                       "in another tab", "in a new tab", "show ", "select ", "find ",
                                       "take me to ", "start a new chat ", "switch to ", "scroll ",
                                       "try connecting ", "connect to ", "view ", "watch ",
                                       "refresh", "reload", "minimize", "minimise", "search ", "play ")):
            return "unsupported"
        try:
            goals = live_plan.route(cmd,target,speech,onset,Event(),None)
            if goals is None:
                # Limit fallback to single installed-app requests. Never query the host.
                if not cmd.lower().startswith("open ") or windows_direct.SEPARATOR.search(cmd):
                    return "unsupported"
                goals = windows_direct.direct_plan(cmd,target)
        except (ValueError,live_plan.Reply):
            return "blocked"
        if not goals or len(goals)!=1:
            return "unsupported"
        op,arg,*rest = goals[0].payload
        if op=="youtube":
            return "youtube "+("open " if arg.play else "search ")+arg.query
        if op=="refresh":
            return op
        if op=="navigate":
            if arg.direction:
                return f"scroll {arg.direction} {'small' if arg.small else 'large'} {arg.node.name}"
            if arg.request and arg.request[0]=="device":
                return "connect "+arg.evidence[-1].name
            return f"{arg.node.role} {arg.node.name}"
        return f"{op} {arg}"


def check(path=Path("navigation_cases.json")):
    cases = json.loads(path.read_text(encoding="utf8"))
    passed = 0
    for case in cases:
        actual = predict(case["text"],case)
        ok = actual==case["expected"]
        passed += ok
        print("PASS" if ok else "FAIL",case["text"],"->",actual,"expected",case["expected"])
    print(f"{passed}/{len(cases)} routing cases passed")
    return passed==len(cases)


if __name__=="__main__":
    import sys
    raise SystemExit(not check(Path(sys.argv[1]) if len(sys.argv)>1 else Path("navigation_cases.json")))
