"""Optional on-device QLoRA suggestions, isolated from the Windows controller."""
from collections import Counter
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time

from decision import Candidate, Observation
from app.interface import NAV, RISK, spoken_label
from training.wayfinding import candidate, render

ROOT = Path(__file__).resolve().parent.parent


def shortlist(text, title, nodes):
    if not text or len(text)>160 or not text.isprintable():
        return None
    names = {n.uid:n.name for n in nodes if n.role in ("item","group","list","pane") and not n.ambiguous}
    candidates = [n for n in nodes if n.role in NAV|{"button"} and n.name and not RISK.search(n.name)]
    # Count before filtering. A repeated label cannot be spoken unambiguously.
    counts = Counter((n.role,spoken_label(n.name)) for n in candidates)
    allowed = [n for n in candidates if not n.ambiguous and counts[n.role,spoken_label(n.name)]==1
               and all(len(s)<=80 and s.isprintable() for s in (n.name,names.get(n.parent,"")))]
    if len(allowed)>14:
        # Preserve every lexical match or abstain. Never truncate a tie by screen order.
        wanted = set(re.findall(r"\w+",text.casefold())) - set(
            "open show find my a an the to go me on in for where how can i do please".split())
        allowed = [n for n in allowed if wanted.intersection(
            re.findall(r"\w+",(n.name+" "+names.get(n.parent,"")).casefold()))]
    if not 1<=len(allowed)<=14:
        return None
    choices = []
    for i,n in enumerate(allowed):
        parent = names.get(n.parent,"")
        choices.append(Candidate(str(i),n.role,n.name,parent,bounds=n.box,ops=("open",)))
    choices += [candidate("clarify"),candidate("finish")]
    view = Observation(0,0,0,0,text,foreground=title[:100],scope=title[:100],candidates=tuple(choices))
    return render(view),allowed


class Advisor:
    size = "Trained"

    def __init__(self,report):
        self.report = report
        self.shutdown = threading.Event()
        self.ready = threading.Event()
        self.answers = queue.Queue()
        self.proc = None
        self.thread = threading.Thread(target=self.serve,daemon=True)
        self.thread.start()

    def serve(self):
        try:
            archives = list((ROOT/"training/output").glob("aakash-*/output.zip"))
            from zipfile import ZipFile
            paths = []
            for path in archives:
                with ZipFile(path) as z:
                    if "metrics.json" in z.namelist() and json.loads(z.read("metrics.json")).get("experiment")=="wayfinding-v1":
                        paths.append(path)
            if not paths:
                self.report("Trained adapter pending · direct commands available")
                return
            path = max(paths,key=lambda p:p.stat().st_mtime)
            started = time.monotonic()
            self.report("Loading trained navigation · "+path.parent.name+" · may take several minutes · direct commands available")
            self.proc = subprocess.Popen([str(ROOT/".venv-training/Scripts/python.exe"),"-X","utf8","-u",
                "-m","training.wayfind_local",str(path),"--serve"],cwd=ROOT,stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding="utf8",
                env=dict(os.environ,HF_HUB_OFFLINE="1"),creationflags=subprocess.CREATE_NO_WINDOW)
            if self.shutdown.is_set():
                return
            stage = json.loads(self.proc.stdout.readline())["ready"]
            self.ready.set()
            self.report(f"Trained · {stage} · suggestions ready · load {time.monotonic()-started:.1f} s")
            for line in self.proc.stdout:
                self.answers.put(json.loads(line))
        except Exception as exc:
            if not self.shutdown.is_set():
                self.report("Trained suggestions unavailable · "+type(exc).__name__)
        finally:
            self.ready.clear()
            if self.proc:
                if self.proc.poll() is None:
                    self.proc.terminate()
                self.proc.wait()

    def rank(self,text,title,nodes,stop):
        inputs = shortlist(text,title,nodes)
        if stop.is_set():
            return None
        if not inputs or not self.ready.is_set():
            self.report("Trained · skipped · "+("no bounded shortlist" if not inputs else "adapter not ready"))
            return None
        prompt,allowed = inputs
        try:
            self.proc.stdin.write(json.dumps([prompt,len(allowed)+2])+"\n")
            self.proc.stdin.flush()
            started = time.monotonic()
            deadline = started+4
            while not stop.is_set() and self.ready.is_set() and time.monotonic()<deadline:
                try:
                    i = self.answers.get(timeout=.1)
                    choice = allowed[i] if type(i)==int and 0<=i<len(allowed) else None
                    status = "suggestion" if choice else "abstained"
                    self.report(f"Trained · {len(allowed)} controls · {status} · {(time.monotonic()-started)*1000:.0f} ms")
                    return choice
                except queue.Empty:
                    pass
        except (OSError,ValueError):
            pass
        # An expired response must never answer the next request.
        if not stop.is_set():
            self.report("Trained · no response · restart listening to reload the adapter")
        self.close()
        return None

    def create(self,*args):
        raise ValueError("Choose 9B for creative work.")

    def close(self):
        self.shutdown.set()
        self.ready.clear()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.thread.join(timeout=3)
