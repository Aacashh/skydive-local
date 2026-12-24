"""Optional, local-only visual veto. It cannot choose new targets or dispatch input."""
import base64
import io
import json
from pathlib import Path
from queue import Empty, Queue
import random
import re
import subprocess
from threading import Thread
import time

from PIL import Image,ImageGrab

ROOT = Path(__file__).resolve().parent
WORKFLOW = "aakash-l4-12a21918f9/reward"
PYTHON = ROOT/".venv-training"/"Scripts"/"python.exe"


def installed(adapter=None):
    if adapter is not None and not re.fullmatch(r"aakash-(?:a100|h100|l4|t4)-[0-9a-f]{10}/(?:supervised|reward)",adapter):
        return False
    folder = ROOT/"training/output"/(adapter or "aakash-owl-17a/reward")
    return all(path.is_file() for path in (
        PYTHON,ROOT/"training/output/owl-base/model.safetensors",
        folder/"adapter_model.safetensors",folder/"adapter_config.json"))


def options_for(target, choices):
    others = [(name,bounds) for name,bounds in choices if name!=target]
    match = [item for item in choices if item[0]==target]
    if len(match)!=1 or len(others)<3:
        raise RuntimeError("I can't see four distinct choices. Check the app layout.")
    options = match+others[:3]
    random.Random(target).shuffle(options)
    return options,options.index(match[0])


def button_strip(tiles):
    strip = Image.new("RGB",(512,128),"#111111")
    for j,tile in enumerate(tiles):
        scale = 108/max(tile.size)
        tile = tile.resize(tuple(round(n*scale) for n in tile.size))
        strip.paste(tile,(128*j+(128-tile.width)//2,(128-tile.height)//2))
    return strip


class Verifier:
    def __init__(self,stop,adapter=None,*,vision_fallback=False):
        self.stop = stop
        self.adapter = adapter
        # Rollback flag (docs/strategy/06-refactor.md section 6): gates the proposed
        # visual-fallback recapture in verify(). Default False preserves current behavior.
        self.vision_fallback = bool(vision_fallback)
        self.answers = Queue()
        self.cache = {}
        self.job = None
        self.listener = None

    def __enter__(self):
        if not installed(self.adapter):
            raise RuntimeError("GUI-Owl isn't installed. Disable the visual check or install the local model.")
        extra = ["--adapter",self.adapter] if self.adapter else []
        self.job = subprocess.Popen([str(PYTHON),"-B","-X","utf8",str(ROOT/"training/owl_verify.py"),*extra],
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        def listen():
            for line in self.job.stdout:
                self.answers.put(line.strip())
            self.answers.put("closed")
        self.listener = Thread(target=listen,daemon=True)
        self.listener.start()
        try:
            if self.answer(240)!="ready":
                raise RuntimeError("GUI-Owl failed to load. Check GPU memory and model installation.")
        except Exception:
            self.close()
            raise
        return self

    def answer(self,timeout):
        end = time.monotonic()+timeout
        while time.monotonic()<end and not self.stop.is_set():
            try:
                return self.answers.get(timeout=.1)
            except Empty:
                pass
        raise RuntimeError("Local vision check interrupted or timed out.")

    def verify(self,target,choices,mouse):
        # Only an explicit abstention can request another read. No input is sent here.
        answer,expected = self._observe(target,choices,mouse)
        if self.adapter and answer=="4":
            if self.stop.wait(.12):
                raise RuntimeError("Visual verification interrupted.")
            mouse.check()
            # Rotate distractors, retain the same approved target, recapture all crops.
            answer,expected = self._observe(target,list(reversed(choices)),mouse)
        if answer!=str(expected) and self.vision_fallback:
            # Proposed visual-fallback path, gated by the `vision_fallback` rollback
            # flag (default off = current behavior): one fresh, cache-bypassing
            # recapture before refusing. Read-only — it never chooses new targets
            # and never dispatches input.
            answer,expected = self._observe(target,choices,mouse,use_cache=False)
        if answer!=str(expected):
            raise RuntimeError("The visual check disagrees about "+target+". Check the app before retrying.")
        mouse.check()

    def _observe(self,target,choices,mouse,use_cache=True):
        options,expected = options_for(target, choices)
        tiles = []
        for name,bounds in options:
            l,t,r,b = bounds
            if not (6<=r-l<=500 and 6<=b-t<=300):
                raise RuntimeError("Unexpected button size.")
            for pt in ((l,t),(r-1,b-1),((l+r)//2,(t+b)//2)):
                mouse.check(pt)
            tiles.append(ImageGrab.grab(bounds,all_screens=True).convert("RGB"))
        strip = button_strip(tiles)
        data = io.BytesIO()
        strip.save(data,format="PNG")
        # Cache only exact, freshly recaptured evidence for this run.
        from hashlib import sha256
        key = target,sha256(data.getvalue()).digest()
        if use_cache and key in self.cache:
            return self.cache[key],expected
        self.job.stdin.write(json.dumps(dict(name=target,image=base64.b64encode(data.getvalue()).decode()))+"\n")
        self.job.stdin.flush()
        answer = self.answer(15)
        if answer==str(expected) and use_cache and len(self.cache)<32:
            self.cache[key] = answer
        return answer,expected

    def reset_task(self):
        self.cache.clear()
        self.job.stdin.write('{"reset":true}\n')
        self.job.stdin.flush()
        if self.answer(5)!="ready":
            raise RuntimeError("Visual worker could not reset.")

    def close(self):
        self.cache.clear()
        if self.job and self.job.poll() is None:
            self.job.terminate()
            self.job.wait(timeout=5)
        if self.job:
            self.job.stdin.close()
            if self.listener:
                self.listener.join(timeout=1)
            self.job.stdout.close()

    def __exit__(self,*_):
        self.close()
