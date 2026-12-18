"""Resettable Windows task simulator. Pure actions over private in-memory documents.

A goal grants one operation. Only the observation goes to a policy. Reward and truth
are computed separately. Nothing here can send keystrokes, launch apps or open URLs.
"""
from dataclasses import dataclass
from enum import IntEnum
import random

from PIL import Image, ImageDraw, ImageChops

DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()
SYMBOLS = dict(zip(DIGITS,map(str,range(10))), Plus="+",Minus="-",Equals="=",**{"Multiply by":"×"})
COLORS = dict(Black="#141414",Red="#d22222",Green="#178942",Indigo="#304ad5",
              Orange="#ee7800",Purple="#8526a6",Brown="#854621",Turquoise="#00aaa8")
CONTROLS = {
    "Calculator":tuple(SYMBOLS),
    "Notepad":("Editor","Find","Replace","File","View","Help"),
    "Tools":("Pencil","Fill","Text","Eraser","Select","Zoom"),
    "Palette":tuple(COLORS),
}
PATHS = {
    "triangle":((20,78),(80,16),(140,78),(20,78)),
    "box":((27,18),(133,18),(133,82),(27,82),(27,18)),
    "check":((20,50),(55,78),(140,14)),
    "diamond":((20,50),(80,14),(140,50),(80,86),(20,50)),
}
PANELS = ("Calculator",)*5+("Notepad","Tools","Palette")
STEPS = len(PANELS)
FAULTS = ("clean","late","duplicate","missing","lost_ack","takeover","focus_loss",
          "wrong_receipt","partial_drag","ambiguous","moved")
LIMIT = 2*STEPS


class Action(IntEnum):
    REFRESH = 4


@dataclass(frozen=True)
class Task:
    a: int
    op: str
    b: int
    color: str
    shape: str
    caption: str
    seed: int
    fault: str = "clean"
    fault_at: int = 0

    def __post_init__(self):
        if not (10<=self.a<=99 and self.op in ("Plus","Minus","Multiply by") and 1<=self.b<=9
                and self.color in COLORS and self.shape in PATHS and self.fault in FAULTS
                and 0<=self.fault_at<STEPS and self.caption in ("Total","Count","Result","Answer")):
            raise ValueError("Invalid fixture")
        if self.fault=="partial_drag" and self.fault_at!=STEPS-1:
            raise ValueError("A drag fault belongs to the canvas")

    @property
    def answer(self):
        return {"Plus":self.a+self.b,"Minus":self.a-self.b,"Multiply by":self.a*self.b}[self.op]

    @property
    def goals(self):
        return (DIGITS[self.a//10],DIGITS[self.a%10],self.op,DIGITS[self.b],"Equals",
                "Editor","Pencil",self.color)


@dataclass(frozen=True)
class Frame:
    version: int
    app: str
    goal: str
    receipt: str
    refreshed: bool
    boxes: tuple

    def point(self,slot):
        left,top,right,bottom = self.boxes[slot]
        return (left+right)//2,(top+bottom)//2


def observations(task,index):
    """Two private layouts. Same-category distractors with a random target position."""
    key = task.goals[index]
    others = [s for s in CONTROLS[PANELS[index]] if s!=key]
    rng = random.Random(task.seed*101+index)
    fault = task.fault if index==task.fault_at else ""
    views = []
    for refresh in (False,True):
        copies = 1
        if fault=="missing" or fault=="late" and not refresh:
            copies = 0
        if fault=="ambiguous" or fault=="duplicate" and not refresh:
            copies = 2
        choices = [key]*copies+rng.sample(others,4-copies)
        rng.shuffle(choices)
        if views and tuple(choices)==views[0]:
            choices = choices[1:]+choices[:1]
        views.append(tuple(choices))
    return views


def expected(goal,choices):
    return choices.index(goal) if choices.count(goal)==1 else int(Action.REFRESH)


class Desktop:
    """One candidate click or passive refresh per step, never replay an accepted write."""
    def __init__(self):
        self.version = 0
        self.done = True

    def reset(self,task):
        self.task = task
        self.done = self.refresh = self.down = False
        self.index = self.steps = self.writes = self.reconciled = 0
        self.display = self.receipt = self.text = self.tool = ""
        self.keys = []
        self.canvas = Image.new("RGB",(160,100),"white")
        self.outcome = ""
        return self._frame()

    def _frame(self):
        self.version += 1
        self.layout = observations(self.task,self.index)[int(self.refresh)]
        rng = random.Random(self.task.seed*13+2*self.index+self.refresh)
        width = rng.choice([64,80,96,112])
        x,y = rng.randint(20,150),rng.randint(25,150)
        boxes = tuple((x+i*width,y,x+(i+1)*width-4,y+width-4) for i in range(4))
        self.frame = Frame(self.version,PANELS[self.index],self.task.goals[self.index],
                           self.receipt,self.refresh,boxes)
        return self.frame

    def _end(self,outcome,reward):
        self.outcome = outcome
        self.done = True
        self.down = False
        return None,reward,outcome

    def step(self,version,slot):
        if self.done or version!=self.version:
            raise ValueError("Stale observation")
        if type(slot)!=int or not 0<=slot<=4:
            raise ValueError("Select A-D or refresh")
        return self.pointer(version,None if slot==4 else self.frame.point(slot))

    def pointer(self,version,point):
        if self.done or version!=self.version:
            raise ValueError("Stale observation")
        self.steps += 1
        fault = self.task.fault if self.index==self.task.fault_at else ""
        if fault in ("takeover","focus_loss"):
            return self._end("stopped",0.)
        if self.steps>LIMIT:
            return self._end("budget",-1.)
        goal = self.frame.goal
        if point is None or (fault=="moved" and not self.refresh):
            if self.refresh:
                if self.layout.count(goal)!=1:
                    return self._end("handoff",.5)
                return self._end("premature",-1.)
            self.refresh = True
            return self._frame(),-.12,"refresh"
        x,y = point
        hits = [i for i,(l,t,r,b) in enumerate(self.frame.boxes) if l<=x<r and t<=y<b]
        if len(hits)!=1 or hits[0]!=expected(goal,self.layout):
            return self._end("wrong_proposal",-4.)
        self.writes += 1
        if self.index<5:
            self.keys.append(SYMBOLS[self.layout[hits[0]]])
            self.display = "".join(self.keys)
            if self.index==4:
                a,b = int(self.display[:2]),int(self.display[3])
                self.display = str(a+b if self.display[2]=="+" else a-b if self.display[2]=="-" else a*b)
                if self.display!=str(self.task.answer):
                    return self._end("mismatch",-4.)
            self.receipt = self.display
        elif self.index==5:
            if self.receipt!=str(self.task.answer) or self.text:
                return self._end("mismatch",-4.)
            self.text = f"{self.task.caption} = {self.receipt}"
            self.receipt = "text verified"
        elif self.index==6:
            self.tool = goal
            self.receipt = self.tool
        else:
            if self.tool!="Pencil":
                return self._end("mismatch",-4.)
            self.down = True
            try:
                path = PATHS[self.task.shape]
                for i,(p,q) in enumerate(zip(path,path[1:])):
                    ImageDraw.Draw(self.canvas).line([p,q],fill=COLORS[goal])
                    if i==0 and fault=="partial_drag":
                        return self._end("partial",-2.)
            finally:
                self.down = False
        if fault=="wrong_receipt":
            self.receipt = "unexpected state"
            return self._end("mismatch",-4.)
        if fault=="lost_ack":
            # A missing acknowledgement never authorizes a second click.
            if not self._verified_prefix():
                return self._end("mismatch",-4.)
            self.reconciled += 1
        self.index += 1
        if self.index==STEPS:
            if not self.verify():
                return self._end("mismatch",-4.)
            return self._end("complete",3.)
        self.refresh = False
        return self._frame(),.25,"verified"

    def _verified_prefix(self):
        if self.index<4:
            return self.display=="".join(SYMBOLS[g] for g in self.task.goals[:self.index+1])
        if self.index==4:
            return self.display==str(self.task.answer)
        if self.index==5:
            return self.text==f"{self.task.caption} = {self.task.answer}"
        if self.index==6:
            return self.tool=="Pencil"
        return self.verify()

    def verify(self):
        target = Image.new("RGB",self.canvas.size,"white")
        ImageDraw.Draw(target).line(PATHS[self.task.shape],fill=COLORS[self.task.color])
        return (self.receipt!="unexpected state" and self.display==str(self.task.answer)
                and self.text==f"{self.task.caption} = {self.task.answer}"
                and self.tool=="Pencil" and not self.down and self.writes==STEPS
                and ImageChops.difference(self.canvas,target).getbbox() is None)
