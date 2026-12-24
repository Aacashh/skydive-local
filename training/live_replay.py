"""Replay ordered voice finals against synthetic controls only."""
from threading import Event
from unittest.mock import patch
from time import perf_counter
from app.conversation import Session, Utterances, Speech
from app.interface import Control
from app import live_plan
from tests.test_contextual import FakeObserver


def replay(model):
    session, join = Session(), Utterances()
    window=(7,(42,"Demo"))
    scenes=[
        (["Inbox","Sent","Drafts"], ["Where can I read the messages I sent?", "Show Sent", "Start typing a new message. See you at six.", "Show draft", "Never mind.", "Show draft"]),
        (["Calendar","Contacts","Meeting recordings"], ["Show", "my upcoming meetings", "Show Calendar"]),
        (["Bookmarks","History","Downloads"], ["Show my saved websites", "Show Bookmarks"]),
        (["Bookmarks","Bookmarks","History"], ["Show my saved websites", "Never mind"]),
        (["Wi-Fi usage","Network settings","Help"], ["Where can I see how much data I used on cellular?"]),
    ]
    tick=0
    with patch.object(live_plan,"foreground",return_value=7), patch.object(
            live_plan,"identity",return_value=window[1]), patch.object(live_plan,"inspect") as scan:
        for labels, sentences in scenes:
            scan.return_value={(i,):(Control((i,),"link",name,(0,i*24,150,i*24+22)),None)
                               for i,name in enumerate(labels)}
            for raw in sentences:
                tick+=2
                speech=Speech(tick,None)
                text=join.accept(raw,window,speech,tick+1)
                if not text:
                    print(raw,"waiting")
                    continue
                d=session.resolve(text,speech,tick+1)
                start=perf_counter()
                try:
                    if d.command and d.command!="never mind":
                        goals=live_plan.route(d.command,window,speech,FakeObserver().snapshot(),
                                              Event(),None,suggestions=model)
                        result=goals[0].payload[1].node.name if goals else "other"
                    else:
                        result=d.message
                except (live_plan.Reply,ValueError) as e:
                    result=str(e)
                print(raw,result,round(1000*(perf_counter()-start),2),flush=True)


if __name__=="__main__":
    from app.local_suggestions import LocalSuggestions
    model=LocalSuggestions(print)
    try:
        if not model.ready.wait(250):
            raise RuntimeError("Worker unavailable")
        replay(model)
    finally:
        model.close()
