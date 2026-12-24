"""Opt-in Live replay against the focused app. No microphone, transcript storage or cloud."""
import argparse
from collections import Counter
from threading import Event
import time

import uiautomation as u
from app.conversation import Session, Utterances
from app import interface
from app import live_plan
from app.windows_collection import capture_speech
from app.windows_direct import contextual_plan, run_routed
from app.windows_guard import EmergencyKey
from app.windows_observer import WindowObserver, executable


CASES = {
    "chat": ("whatsapp.exe", "Open a chat."),
    "rio": ("whatsapp.exe", "Go to Rio."),
    "community": ("whatsapp.exe", "Open X Community."),
    "first": ("whatsapp.exe", "Open the first chat."),
    "minimize": ("whatsapp.exe", "Minimize WhatsApp."),
    "search": ("brave.exe", "Search YouTube for Drake."),
    "video": ("brave.exe", "Go to YouTube and open a Drake's video."),
    "refresh": ("brave.exe", "Refresh."),
    "profile": ("brave.exe", "Switch to profile."),
}


def replay(case, stop, advisor, dispatch):
    expected, text = CASES[case]
    target, speech = capture_speech()
    if not target or executable(target[1])!=expected:
        raise RuntimeError("Focus "+expected+" before replay.")
    hwnd = target[0]
    onset = WindowObserver().snapshot(hwnd)
    if not onset.focused:
        raise RuntimeError("App is not focused.")
    now = time.monotonic()
    session = Session()
    session.window_title = target[1][1]
    cmd = session.resolve(Utterances().accept(text,target,speech,now),speech,now).command
    if not cmd:
        raise RuntimeError("Transcript rejected.")
    goals = live_plan.route(cmd,target,speech,onset,stop,None,suggestions=advisor)
    if goals is None:
        try:
            goals = contextual_plan(cmd,target,"",set())
        except ValueError as exc:
            if "No confident installed app match" not in str(exc):
                raise
            goals = live_plan.route(cmd,target,speech,onset,stop,None,visible_only=True,suggestions=advisor)
    if not goals or len(goals)!=1 or goals[0].payload[0] not in ("navigate","refresh","youtube","minimize"):
        raise RuntimeError("Unexpected operation.")
    print("planned",goals[0].payload[0],round(time.monotonic()-now,2),flush=True)
    if dispatch:
        _, receipts = run_routed(goals,stop,lambda *_:None,approved_targets={0:onset.target_tag})
        print("receipt",receipts[0].status,round(time.monotonic()-now,2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="+",choices=CASES)
    parser.add_argument("--execute",action="store_true",help="Dispatch real actions. Ctrl+E stops.")
    parser.add_argument("--trained",action="store_true")
    parser.add_argument("--summary",action="store_true",help="Only count the visible control roles.")
    args = parser.parse_args()
    stop = Event()
    advisor = None
    with EmergencyKey(lambda *_:stop.set()), u.UIAutomationInitializerInThread():
        try:
            if args.trained:
                from app.wayfind_advisor import Advisor
                advisor = Advisor(lambda s:print(s,flush=True))
                while not advisor.ready.wait(.2):
                    if stop.is_set() or not advisor.thread.is_alive():
                        raise RuntimeError("Trained model unavailable.")
            for case in args.cases:
                if stop.is_set():
                    break
                print("case",case,flush=True)
                if args.summary:
                    target,_ = capture_speech()
                    if not target or executable(target[1])!=CASES[case][0]:
                        raise RuntimeError("Expected app not focused.")
                    nodes = [n for n,_ in interface.inspect(target[0],stop,navigation=True).values()]
                    print(Counter(n.role for n in nodes), "ambiguous",sum(n.ambiguous for n in nodes))
                    break
                try:
                    replay(case,stop,advisor,args.execute)
                except live_plan.Reply:
                    print("clarification")
                except (ValueError,RuntimeError) as exc:
                    print(type(exc).__name__,str(exc))
                    if args.execute:
                        raise SystemExit(1)
        finally:
            if advisor:
                advisor.close()


if __name__=="__main__":
    main()
