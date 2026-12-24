"""Shared local model for navigation suggestions and bounded creative plans."""
import json
import subprocess
import threading
import time
from pathlib import Path

from decision import Candidate, Observation
from app.local_llama import worker
from training.phase3_choices import semantic_prompt, resolve, LETTERS, ABSTAIN

MODEL = Path(__file__).resolve().parent.parent / "assets/Qwen3.5-9B-UD-IQ3_XXS.gguf"


def free_memory():
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=4))


class LocalSuggestions:
    size = "9B"

    def __init__(self, report, size="9B"):
        self.size = size
        self.report = report
        self.shutdown = threading.Event()
        self.ready = threading.Event()
        self.call = None
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            start = time.monotonic()
            model = MODEL
            if self.size == "4B":
                digest = json.loads((MODEL.parents[1]/"assets.lock.json").read_text())["ollama"]["model_digest"]
                model = Path.home()/".ollama/models/blobs"/("sha256-"+digest)
            if not model.is_file():
                self.report(f"{self.size} weights unavailable")
                return
            before = free_memory()
            if before < (4600 if self.size=="9B" else 3500):
                self.report(f"{self.size} disabled · low free GPU memory")
                return
            self.report(f"{self.size} warming · direct commands available")
            with worker(model,4096,"q8_0" if self.size=="9B" else "f16",shutdown=self.shutdown) as call:
                # Exercise the same prompt length and constrained decoder as a live turn.
                warm = Observation(0,0,0,0,"review my recent orders",candidates=tuple(
                    Candidate(str(i),"link",n,ops=("open",))
                    for i,n in enumerate(("History","Order history","Cart"))))
                request, _ = semantic_prompt(warm)
                call(request,timeout=8)
                after = free_memory()
                if after < 768 or before-after < (2800 if self.size=="9B" else 2000):
                    self.report(f"{self.size} disabled · check GPU allocation")
                    return
                self.call = call
                self.ready.set()
                self.report(f"{self.size} ready · load and warmup {(time.monotonic()-start)*1000:.0f} ms")
                self.shutdown.wait()
        except Exception as exc:
            if not self.shutdown.is_set():
                self.report(f"{self.size} unavailable · "+type(exc).__name__)
        finally:
            self.call = None
            self.ready.clear()

    def close(self):
        self.shutdown.set()
        self.ready.clear()
        self.thread.join()

    def create(self, kind, text, stop):
        from app.creative import request, compile_chunks
        if self.size != "9B" or not self.ready.is_set() or self.shutdown.is_set() or stop.is_set():
            raise ValueError("Choose Local 9B and wait for it to be ready for creative work.")
        prompt = request(kind, text)
        start = time.monotonic()
        try:
            choice = self.call(prompt, timeout=12)["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Incomplete plan")
            goal = compile_chunks(kind, choice["message"]["content"])
        except (OSError, RuntimeError, KeyError, TypeError, IndexError, ValueError):
            raise ValueError("Could not validate a complete plan. Try a simpler subject.") from None
        elapsed = time.monotonic()-start
        if self.shutdown.is_set() or stop.is_set() or elapsed>12:
            raise ValueError("Creative request stopped or expired.")
        self.report(f"9B · {kind} · {elapsed*1000:.0f} ms")
        return goal

    def suggest(self, query, names, stop):
        if not self.ready.is_set() or stop.is_set() or self.shutdown.is_set():
            if not stop.is_set():
                self.report(f"{self.size} · skipped · model not ready")
            return None
        if not (1 <= len(names) <= len(LETTERS) and 0 < len(query) <= 160):
            self.report(f"{self.size} · skipped · {len(names)} controls, limit {len(LETTERS)}, query limit 160")
            return None
        if any(not n or len(n)>60 or not n.isprintable() for n in names):
            self.report(f"{self.size} · skipped · unsupported control label")
            return None
        view = Observation(0,0,0,0,query,candidates=tuple(
            Candidate(str(i),"link",name,ops=("open",)) for i,name in enumerate(names)))
        request, labels = semantic_prompt(view)
        start = time.monotonic()
        try:
            result = self.call(request,timeout=1.2)
            choice = resolve(view,labels,result["choices"][0]["message"]["content"])
        except (OSError, RuntimeError, KeyError, TypeError, IndexError, ValueError):
            return None
        elapsed = time.monotonic()-start
        if stop.is_set() or self.shutdown.is_set() or elapsed>1.2:
            return None
        self.report(f"{self.size} · {len(names)} controls · {elapsed*1000:.0f} ms")
        return None if choice == ABSTAIN else names[LETTERS.index(choice)]
