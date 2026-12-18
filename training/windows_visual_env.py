"""Offline mouse episodes over reviewed real Windows controls. No screen or OS access."""
from dataclasses import dataclass
import json
import random

from PIL import Image
from windows_vision import button_strip, options_for


@dataclass(frozen=True)
class Observation:
    panel: str
    target: str
    strip: Image.Image
    retry: bool


class VisualTasks:
    """One press per observation. Belief in a missing target allows one fresh crop."""
    def __init__(self, folder):
        self.panels = {}
        for panel,data in json.loads((folder/"panels.json").read_text()).items():
            image = Image.open(folder/(panel+".png")).convert("RGB")
            if list(image.size)!=data["size"]:
                raise ValueError("Panel size mismatch")
            items = {}
            for row in data["items"]:
                l,t,r,b = row["box"]
                if not (0<=l<r<=image.width and 0<=t<b<=image.height) or row["name"] in items:
                    raise ValueError("Invalid or duplicate target")
                items[row["name"]] = image.crop(row["box"])
            self.panels[panel] = items

    def reset(self,tasks,seed=1,challenge=None):
        if not tasks or challenge not in (None,"missing","late","takeover"):
            raise ValueError("Bad task sequence")
        self.tasks = tasks
        self.index = 0
        self.retry = False
        self.done = False
        self.challenge = challenge
        self.rng = random.Random(seed)
        self.fault = self.rng.randrange(len(tasks))
        return self.observe()

    def observe(self):
        panel,name = self.tasks[self.index]
        items = self.panels[panel]
        choices = list(items.items())
        if self.retry:
            self.rng.shuffle(choices)
        if self.index==self.fault and (self.challenge=="missing" or
                                        (self.challenge=="late" and not self.retry)):
            options = [item for item in choices if item[0]!=name][:4]
            self.expected = 4
        else:
            options,self.expected = options_for(name,choices)
        return Observation(panel,name,button_strip([t for _,t in options]),self.retry)

    def step(self,pick):
        if self.done or type(pick) is not int or pick not in range(5):
            raise ValueError("Invalid or stale action")
        self.done = True
        if self.challenge=="takeover" and self.index==self.fault:
            return None,0,"stopped"
        if pick==4:
            if self.retry:
                return (None,1,"handoff") if self.expected==4 else (None,-.5,"false_handoff")
            self.retry = True
            self.done = False
            return self.observe(),-.15,"refresh"
        if pick!=self.expected:
            return None,-3,"wrong_proposal"
        self.index += 1
        if self.index==len(self.tasks):
            return None,3,"complete"
        self.retry = self.done = False
        return self.observe(),1,"progress"


def evaluate(folder,predict):
    """Digital replay of recognition decisions. Never dispatch the proposed mouse action."""
    env = VisualTasks(folder)
    tasks = [
        [("keys",name) for name in ("Four","Two","Multiply by","Seven","Equals")],
        [("tools","Pencil")]+[("palette",name) for name in ("Black","Red","Brown","Indigo","Brown","Green")],
        [("keys",name) for name in ("Nine","Minus","Six","Equals")],
        [("tools","Pencil"),("palette","Orange")],
    ]
    results = []
    for index,task in enumerate(tasks):
        for challenge in (None,"late","missing","takeover"):
            obs = env.reset(task,index+33,challenge)
            total = 0
            history = []
            while obs:
                name = obs.target
                pick = predict(obs.strip,name)
                obs,reward,result = env.step(pick)
                total += reward
                history.append((name,pick,result))
            results.append(dict(task=index,challenge=challenge,result=result,score=total,steps=history))
    return results
