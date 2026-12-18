"""AakashDive native Windows task panel. Preview and execution are separate transactions."""
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import uiautomation as u

from mistral_realtime import listen
from mistral_voice import SpeechError, configured_key
from native_plan import desktop_plan
from windows_apps import run_goals
from windows_guard import EmergencyKey
from windows_vision import installed, WORKFLOW, Verifier
from agent_cursor import AgentCursor

BG = "#f5f6f2"
INK = "#142f34"
ACCENT = "#006958"
SWATCH = {"Indigo":"#3d49cb","Rose":"#ed6990","Turquoise":"#00a5d4"}
EXAMPLE = "Calculate 42 * 7 then note Total = {result} then draw a house and add a tree"


class Panel:
    def __init__(self,root):
        self.root = root
        root.title("AakashDive   /   Windows")
        root.configure(bg=BG,padx=22,pady=16)
        root.geometry("660x690")
        root.minsize(520,520)
        self.cloud = tk.BooleanVar(value=bool(configured_key()))
        self.independent = tk.BooleanVar(value=True)
        self.pointer = AgentCursor(root)
        self.vision = tk.BooleanVar()
        self.verifier = None
        self.idle_until = 0
        self.busy = False
        self.preview = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.finish_voice = None
        self.label("AakashDive    /    Windows",18,True)
        self.label("Fresh drafts only. Keep focus on the active app during input.",10)
        self.request = tk.Text(root,font=("Segoe UI",12),height=3,wrap="word",padx=10,pady=8,
                               borderwidth=1,relief="solid",fg=INK,undo=True)
        self.request.pack(fill="x",pady=7)
        self.request.insert("1.0",EXAMPLE)
        self.request.edit_modified(False)
        self.request.bind("<<Modified>>",self.changed)
        self.options = []
        for var,label in [(self.independent,"Separate Dive cursor · drawings open in Paint from a new local PNG"),
                          (self.cloud,"Auto · Mistral 5 Flash may receive the full request for complex tasks"),
                          (self.vision,"GUI-Owl v3 · local visual veto for native buttons (experimental)")]:
            opt = tk.Checkbutton(root,bg=BG,fg=INK,text=label,variable=var,command=self.reset_preview)
            opt.pack(anchor="w")
            self.options.append(opt)
        self.vision_option = self.options[-1]
        self.check_model()
        row = tk.Frame(root,bg=BG)
        row.pack(fill="x",pady=9)
        self.voice = ttk.Button(row,text="Speak (Voxtral)",command=self.speak)
        self.voice.pack(side="left",padx=(0,8))
        self.review = ttk.Button(row,text="Preview",command=self.prepare)
        self.review.pack(side="left")
        self.run = tk.Button(row,text="Run on Windows",fg="white",bg=ACCENT,relief="flat",
                             padx=12,pady=5,command=self.approve,state="disabled")
        self.run.pack(side="left",padx=10)
        self.cancel = tk.Button(row,text="Stop    Ctrl + Alt + F10",command=self.abort,
                                bg="#ffe3d7",fg="#842a14",padx=12,pady=5,relief="flat")
        self.cancel.pack(side="right")
        self.status = self.label("Speak (F8) streams microphone audio to Mistral. Review before running.",10,True)
        self.sheet = tk.Text(root,height=7,font=("Segoe UI",10),wrap="word",bg=BG,fg=INK,
                             bd=0,state="disabled",cursor="arrow")
        self.sheet.pack(fill="x",pady=6)
        self.art = tk.Canvas(root,bg="white",highlightthickness=0,height=170)
        self.art.pack(fill="both",expand=True)
        self.art.bind("<Configure>",lambda _:self.render())
        self.goals = ()
        self.complete = 0
        root.bind("<Escape>",lambda _:self.abort())
        root.bind("<F8>",lambda _:self.speak())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.closing = False
        self.poll()

    def check_model(self):
        ready = installed(WORKFLOW)
        self.vision_option.config(state="normal" if ready else "disabled",
            text="GUI-Owl v3 · local visual veto for native buttons (experimental)" if ready
            else "GUI-Owl v3 unavailable · checking for local weights")
        if not ready:
            self.vision.set(False)
            self.root.after(5000,self.refresh_model)

    def refresh_model(self):
        if self.busy:
            self.root.after(5000,self.refresh_model)
        else:
            self.check_model()

    def label(self,text,size,bold=False):
        label = tk.Label(self.root,text=text,font=("Segoe UI",size,"bold" if bold else "normal"),
                         bg=BG,fg=INK,anchor="w",wraplength=550,justify="left")
        label.pack(fill="x")
        return label

    def changed(self,_):
        if self.request.edit_modified():
            self.request.edit_modified(False)
            self.clear()
            self.status.config(text="Preview to review the new task.")

    def release_model(self):
        if self.verifier:
            verifier,self.verifier = self.verifier,None
            verifier.close()

    def reset_preview(self):
        if not self.vision.get():
            self.release_model()
        self.clear()
        self.status.config(text="Options changed. Preview again to continue.")

    def clear(self):
        self.preview = None
        self.run.config(state="disabled")
        self.goals = ()
        self.complete = 0
        self.render()

    def render(self):
        self.sheet.config(state="normal")
        self.sheet.delete("1.0","end")
        for i,g in enumerate(self.goals):
            self.sheet.insert("end",f"{'✓' if i<self.complete else i+1}   {g.app}    {g.title}\n")
        if self.complete:
            self.sheet.see(f"{min(self.complete+1,len(self.goals))}.0")
        self.sheet.config(state="disabled")
        self.art.delete("all")
        paintings = [g for g in self.goals if g.app=="Paint"]
        width = self.art.winfo_width()/max(len(paintings),1)
        height = self.art.winfo_height()
        scale = min(width/640,height/400)
        for i,g in enumerate(paintings):
            for _,color,points in g.payload:
                coords = [(width*(i+.5)+(x-320)*scale,height/2+(y-200)*scale) for x,y in points]
                self.art.create_line(*coords,fill=SWATCH.get(color,color),width=2)
        if not paintings:
            self.art.create_text(width/2,height/2,text="Try “note Buy milk” or “draw a sun in Paint”",
                                 font=("Segoe UI",10),fill=ACCENT)

    def controls(self,busy):
        self.busy = busy
        for control in [self.voice,self.review,self.request,*self.options]:
            control.config(state="disabled" if busy else "normal")
        if not busy and not installed(WORKFLOW):
            self.vision_option.config(state="disabled")
        self.run.config(state="normal" if self.preview and not busy else "disabled")

    def speak(self):
        if self.busy:
            if self.finish_voice and str(self.voice.cget("state")) == "normal":
                self.finish_voice.set()
                self.voice.config(state="disabled")
            return
        key = configured_key()
        if not key:
            self.status.config(text="Configure your Mistral API key to use Speak.")
            return
        self.clear()
        self.controls(True)
        self.stop = stop = threading.Event()
        self.finish_voice = finish = threading.Event()
        self.status.config(text="Connecting to Mistral Voxtral…")

        def worker():
            try:
                transcript = listen(key,stop,finish,lambda message:self.events.put(("voice_status",message)))
                self.events.put(("transcript",transcript))
            except SpeechError as exc:
                self.events.put(("error",str(exc)))
            except Exception:
                self.events.put(("error","Voice unavailable. Check Windows microphone access and the selected input device."))

        threading.Thread(target=worker,daemon=True).start()

    def prepare(self):
        text = self.request.get("1.0","end-1c")
        cloud = self.cloud.get()
        self.clear()
        self.controls(True)
        self.stop = threading.Event()
        self.status.config(text="Preparing your preview…")
        def worker():
            try:
                key = configured_key() if cloud else ""
                routes = set()
                goals = desktop_plan(text,key,routes=routes,cancelled=self.stop.is_set)
                self.events.put(("plan",(goals,"Mistral 5 Flash" if routes else "Local")))
            except Exception as exc:
                self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def approve(self):
        if not self.preview or self.busy or time.monotonic()>self.preview:
            self.clear()
            self.status.config(text="Please preview the task again.")
            return
        self.preview = None
        self.controls(True)
        self.status.config(text="Keep the app focused. Ctrl + Alt + F10 stops me." if self.independent.get()
                           else "Keep the pointer still. Ctrl + Alt + F10 stops me.")
        goals,vision = self.goals,self.vision.get()
        pointer = (lambda kind,data:self.events.put(("cursor",(kind,data)))) if self.independent.get() else None
        def progress(index,app,value):
            self.events.put(("step",(index,app,value is not None)))
        def worker():
            try:
                with EmergencyKey(lambda _:self.stop.set()), u.UIAutomationInitializerInThread():
                    if self.stop.wait(.6):
                        raise RuntimeError("Stopped.")
                    verifier = None
                    if vision and any(g.app=="Calculator" or (g.app=="Paint" and not pointer) for g in goals):
                        if self.verifier is None:
                            self.events.put(("loading",None))
                            self.verifier = Verifier(self.stop,WORKFLOW).__enter__()
                        verifier = self.verifier
                        verifier.stop = self.stop
                    run_goals(goals,self.stop,progress,None,verifier,pointer)
                    if verifier:
                        verifier.reset_task()
                        self.idle_until = time.monotonic()+180
                self.events.put(("done",None))
            except Exception as exc:
                self.release_model()
                self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def abort(self):
        self.stop.set()
        self.voice.config(text="Speak (Voxtral)",state="disabled" if self.busy else "normal")
        self.clear()
        self.pointer.hide()
        self.run.config(state="disabled")
        self.status.config(text="Stopped. Check any open drafts before trying again.")

    def close(self):
        self.abort()
        self.closing = True

    def poll(self):
        if self.preview and time.monotonic()>=self.preview:
            self.clear()
            self.status.config(text="Preview expired. Preview again to continue.")
        while not self.events.empty():
            kind,data = self.events.get_nowait()
            if kind=="voice_status":
                if not self.stop.is_set():
                    self.status.config(text=data)
                    if not self.finish_voice.is_set() and not data.startswith("Finishing"):
                        self.voice.config(text="Done",state="normal")
                    else:
                        self.voice.config(state="disabled")
                continue
            if kind=="loading":
                if not self.stop.is_set():
                    self.status.config(text="Loading GUI-Owl on the GPU… Ctrl + Alt + F10 stops me.")
                continue
            if kind=="cursor":
                if not self.stop.is_set():
                    self.pointer.update(*data)
                continue
            if kind=="step":
                if self.stop.is_set():
                    continue
                i,app,done = data
                self.complete = i+int(done)
                self.render()
                self.status.config(text=f"{i+1} / {len(self.goals)}    {app}    "+("Verified" if done else "Working…"))
                continue
            if self.stop.is_set():
                self.abort()
            elif kind=="transcript":
                if data:
                    self.request.config(state="normal")
                    self.request.delete("1.0","end")
                    self.request.insert("1.0",data)
                    self.request.edit_modified(False)
                    self.status.config(text="Review the Voxtral transcript, then click Preview.")
                else:
                    self.status.config(text="Voxtral did not detect a spoken command. Try Speak again.")
            elif kind=="plan":
                self.goals,route = data
                self.preview = time.monotonic()+90
                self.status.config(text=route+" · Review all steps. "+("Drawings create PNGs in runs/windows." if self.independent.get()
                                        else "Physical mouse will move."))
                self.render()
            elif kind=="done":
                self.clear()
                self.pointer.hide()
                self.request.config(state="normal")
                self.request.delete("1.0","end")
                self.request.edit_reset()
                self.request.edit_modified(False)
                self.status.config(text="Verified. Your work is open in the apps. Save what you want to keep.")
            else:
                self.clear()
                self.pointer.hide()
                self.status.config(text=data[:200] or "I stopped. Please check the active window.")
            self.finish_voice = None
            self.voice.config(text="Speak (Voxtral)")
            self.controls(False)
        if not self.busy and (self.closing or time.monotonic()>=self.idle_until):
            self.release_model()
        if self.closing and not self.busy:
            self.root.destroy()
        else:
            self.root.after(20,self.poll)


if __name__=="__main__":
    root = tk.Tk()
    Panel(root)
    root.mainloop()
