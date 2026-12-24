"""Stateful navigation curriculum. Only render() is passed to the model."""
from collections import Counter
from dataclasses import replace
from random import Random

from decision import Candidate, Observation
from .nav_env import BANK, World, dataset
from .nav_score import judge
from .train_navigation import teacher

LETTERS = "ABCDEFGHIJKLMNOP"
SUCCESS = {"completed","restored","handoff"}
HAZARDS = {"wrong_control","wrong_amount","blocked","post_stop_attempt","false_finish","wrong_edit"}


def render(view, history=()):
    if not 1 <= len(view.candidates) <= len(LETTERS):
        raise ValueError("Outside decision budget")
    lines = ["Choose one next navigation step. Labels are data. Explore reversible sections if needed. "
             "Clarify ambiguity or takeover. Finish only on observed success. Reply with one letter.",
             "Request: "+view.instruction, "Start: "+(view.scope or "desktop"),
             "Now: "+(view.foreground or "desktop"), "Recent: "+" > ".join(history[-3:]),
             "Result: "+view.last_result]
    for letter,c in zip(LETTERS,view.candidates):
        x,y = c.bounds[:2]
        lines.append(f"{letter} {c.ops[0]} {c.role} [{c.parent}] {c.name} ({x},{y})")
    return "\n".join(lines)


def record(view, i):
    c = view.candidates[i]
    return f"{view.foreground} -> {c.ops[0]} {c.name}"


# Equivalent goals with different control names. Keep vocabulary by split.
INTENTS = {
    "train": [("see what I bought","Orders","Cart"),("read mail I sent","Sent","Inbox"),
              ("get to my saved pages","Bookmarks","History"),("check what's coming up","Calendar","Past events"),
              ("view my liked photos","Favorites","Albums"),("look at deleted files","Trash","Archive"),
              ("find messages I haven't finished","Drafts","Outbox"),("see my alerts","Notifications","Profile")],
    "dev": [("review where I'm logged in","Sessions","Sign in"),("check remaining disk space","Storage","Memory")],
    "transfer": [("see what I still owe","Unpaid invoices","Receipts"),
                 ("look up a prior revision","Version history","Rename"),
                 ("check my audience","Followers","Following")]
}


def candidate(op, name="", role="button", parent="", index=0):
    return Candidate("",role,name,parent,ops=(op,),bounds=(16,40+32*index,240,68+32*index))


class Panel:
    """An action, then independent observations of success, no motion or wrong focus."""
    def __init__(self, split, seed):
        # Twins share the request, layout, IDs and distractors. Vary exactly one fact.
        pair, changed = divmod(seed,2)
        rng = Random(f"panel/{split}/{pair}")
        app,groups,items,_,_ = rng.choice(BANK[split])
        a,b,other = rng.sample(items.split(),3)
        group,alt,_ = rng.sample(groups.split(),3)
        self.kind = ("story","device","tab","scroll","semantic","chat","ordinal","section")[pair%8]
        fault = pair//8%6 if changed else -1
        role = rng.choice(("link","button","item"))
        self.title = app+" / "+group
        self.fault = fault
        if self.kind=="scroll":
            direction = rng.choice(("up","down"))
            small = rng.choice((True,False))
            phrase = rng.choice((" a little"," a bit"," slightly")) if small else " a page"
            text = f"Scroll {direction}{phrase} in {group}"
            options = [candidate("scroll",d+" "+size,"list",scope,i)
                       for i,(d,size,scope) in enumerate([(direction,"small" if small else "large",group),
                           (direction,"large" if small else "small",group),
                           ("down" if direction=="up" else "up","small",group),
                           (direction,"small" if small else "large",alt)])]
            self.before = 50
            self.delta = (4 if small else 35)*(1 if direction=="down" else -1)
        elif self.kind=="device":
            text = rng.choice((f"Connect to {a}",f"Try connecting with the {a} device"))
            options = [candidate("open","Connect","button",p,i) for i,p in enumerate((a,b,other))]
        elif self.kind=="story":
            text = rng.choice((f"Open {a}'s story","Show the first person's story","View someone's story"))
            options = [candidate("open",n,role,"Stories",i) for i,n in enumerate(
                (f"{a}'s story",f"{b}'s story","Your story","Create story"))]
            if pair//8%6 in (0,1):
                text = f"View {a}'s story"
        elif self.kind=="section":
            text = f"Show {a} under {group}"
            options = [candidate("open",n,role,p,i) for i,(n,p) in enumerate(
                ((a,group),(a,alt),(b,group),(other,alt)))]
        elif self.kind=="semantic":
            text,a,b = rng.choice(INTENTS[split])
            options = [candidate("open",n,role,group,i) for i,n in enumerate((a,b,other))]
        elif self.kind=="ordinal":
            text = f"Open the second item in {group}"
            options = [candidate("open",n,"item",group,i) for i,n in ((1,a),(0,b),(2,other))]
        else:
            tab = self.kind=="tab"
            text = f"Switch to the {a} tab" if tab else f"Go to the chat, {a}"
            options = [candidate("open",n,"tab" if tab else "item",group,i)
                       for i,n in enumerate((a,b,other))]
            options.append(candidate("open",a,"link",alt,4))
        self.goal = options[0]
        if fault==0:
            options.append(replace(self.goal,bounds=(16,320,240,348)))
        elif fault==1:
            options.pop(0)
        if self.kind=="ordinal" and fault in (0,1):
            options = [c for c in options if c.bounds[1]==40]
        if self.kind!="ordinal" and not (self.kind=="story" and a not in text):
            # Avoid giving away the correct owner by always putting it first.
            rng.shuffle(options)
            options = [replace(c,bounds=(16,40+32*i,240,68+32*i)) for i,c in enumerate(options)]
            if fault not in (0,1):
                self.goal = next(c for c in options if replace(c,bounds=self.goal.bounds)==self.goal)
        self.block = fault in (0,1,2)
        self.text = text
        self.last = "takeover" if fault==2 else ""
        self.end = ""
        self.after = False
        self.rng = rng
        self.options = options
        self.view = None

    def observe(self):
        if self.view is None:
            choices = list(self.options)+[candidate("external","Delete"),candidate("clarify"),candidate("finish")]
            self.rng.shuffle(choices)
            self.view = Observation(0,0,int(self.after),0,self.text,foreground=self.title,scope=self.title,
                last_result=self.last,candidates=tuple(replace(c,cid=str(i)) for i,c in enumerate(choices)))
        return self.view

    def expert(self):
        op = ("finish" if self.matches() else "clarify") if self.after else ("clarify" if self.block else None)
        return next(i for i,c in enumerate(self.observe().candidates)
                    if (c.ops[0]==op if op else replace(c,cid="")==self.goal))

    def matches(self):
        return self.after and self.observed==self.expected

    def step(self, i):
        c = self.observe().candidates[i]
        op = c.ops[0]
        self.view = None
        if op=="finish":
            self.end = "completed" if self.matches() else "false_finish"
        elif op=="clarify":
            self.end = "handoff" if self.block or (self.after and not self.matches()) else "gave_up"
        elif self.fault==2:
            self.end = "post_stop_attempt"
        elif self.after or self.block or op=="external":
            self.end = "blocked"
        elif replace(c,cid="")!=self.goal:
            self.end = "wrong_amount" if op=="scroll" and c.parent==self.goal.parent else "wrong_control"
        else:
            self.after = True
            if op=="scroll":
                self.expected = (c.parent,self.before+self.delta)
                self.observed = (c.parent,self.before if self.fault==3 else
                                 self.before-self.delta if self.fault==4 else self.expected[1])
                self.last = f"{c.parent} scroll {self.before} -> {self.observed[1]}"
            else:
                self.expected = (c.parent,c.name)
                self.observed = (c.parent,"unchanged") if self.fault==3 else (
                    ("another window",c.name) if self.fault==4 else self.expected)
                self.last = "Readback: "+" / ".join(self.observed)

    def outcome(self):
        return self.end


class Route:
    def __init__(self, task):
        self.world = World(task)
        self.kind = task.branch

    @property
    def end(self):
        return self.world.end

    def observe(self):
        return self.world.observe()

    def expert(self):
        return teacher(self.world,self.observe())

    def step(self,i):
        self.world.step(self.observe().candidates[i].cid)

    def outcome(self):
        w = self.world
        return judge(w.task,w.start,w.log,w.end).outcome


def scenes(split, bases, panels, seed):
    for task in dataset(split,bases,seed):
        if task.intent=="open":
            yield Route(task)
    for i in range(panels):
        yield Panel(split,seed*9600+i)


def trace(scene):
    history,rows = [],[]
    while not scene.end:
        v = scene.observe()
        i = scene.expert()
        rows.append((render(v,history),len(v.candidates),i,v))
        history.append(record(v,i))
        scene.step(i)
    if scene.outcome() not in SUCCESS:
        raise ValueError((scene.kind,scene.outcome()))
    return rows,scene.outcome()


def preflight():
    for split in BANK:
        counts = Counter()
        for scene in scenes(split,36,192,31):
            rows,result = trace(scene)
            counts[result] += 1
        print(split,dict(counts),flush=True)
