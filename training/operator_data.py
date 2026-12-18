"""Deterministic simulator tasks, split by arithmetic problem, rendering style and shape."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random

from PIL import Image,ImageDraw,ImageFont

if __package__:
    from .operator_env import COLORS,CONTROLS,Desktop,Task,STEPS,SYMBOLS,expected,observations,PANELS
else:
    from operator_env import COLORS,CONTROLS,Desktop,Task,STEPS,SYMBOLS,expected,observations,PANELS

SIZES = {"train":8192,"dev":512,"test":1024}
BANDS = {"train":range(10,75),"dev":range(75,85),"test":range(85,100)}
SHAPES = {"train":["triangle","box"],"dev":["check"],"test":["diamond"]}
STYLES = {"train":range(12),"dev":range(12,15),"test":range(15,18)}
CASES = ("clean","clean","late","duplicate","missing","ambiguous","late","clean")
SEED = 407
KEYS = [(app,name) for app,names in CONTROLS.items() for name in names]


def tasks(split,count=None):
    rng = random.Random(SEED+list(SIZES).index(split))
    for j in range(count or SIZES[split]):
        yield Task(rng.choice(BANDS[split]),rng.choice(["Plus","Minus","Multiply by"]),rng.randint(1,9),
                   rng.choice(list(COLORS)),rng.choice(SHAPES[split]),
                   rng.choice(["Count","Total","Result","Answer"]),rng.getrandbits(32),
                   CASES[j%len(CASES)],rng.randrange(STEPS))


def style_id(task,split):
    values = STYLES[split]
    return values[task.seed%len(values)]


def tile(app,name,style):
    """Render a synthetic button. No system fonts, captured windows or screenshots."""
    bg,fg = [
        ("#202533","#f7f7f9"),("#edeef1","#252536"),("#344a4f","#edefed"),
        ("#f0e5d8","#2d2321"),("#222129","#f6ecf7"),("#f5f6fa","#131922")
    ][style%6]
    im = Image.new("RGB",(64,64),"#111111")
    draw = ImageDraw.Draw(im)
    h = [38,48,58][style//6]
    draw.rounded_rectangle((2,32-h//2,61,31+h//2),radius=style%7,fill=bg)
    if app=="Palette":
        radius = 12+style%6
        draw.ellipse((32-radius,32-radius,32+radius,32+radius),fill=COLORS[name],outline="#ababab")
    elif name=="Multiply by":
        radius = 6+style%4
        for d in (-radius,radius):
            draw.line((32-radius,32-d,32+radius,32+d),fill=fg,width=2)
    else:
        txt = SYMBOLS.get(name,name)
        font = ImageFont.load_default(size=(22+style%7 if len(txt)==1 else min(16,90//len(txt))))
        draw.text((32,32),txt,font=font,anchor="mm",fill=fg)
    return im


def make_atlas():
    atlas = Image.new("RGB",(64*64,64*((len(KEYS)*18+63)//64)))
    for style in range(18):
        for k,(app,name) in enumerate(KEYS):
            idx = style*len(KEYS)+k
            atlas.paste(tile(app,name,style),(64*(idx%64),64*(idx//64)))
    return atlas


def rowset(task,split):
    offset = style_id(task,split)*len(KEYS)
    for i,(app,goal) in enumerate(zip(PANELS,task.goals)):
        views = observations(task,i)
        def code(name):
            return offset+KEYS.index((app,name))
        yield [code(goal),*[code(c) for v in views for c in v],*[expected(goal,v) for v in views]]


def audit():
    summary = {}
    roll = Desktop()
    for split,n in SIZES.items():
        digest = sha256()
        counts = Counter()
        for task in tasks(split):
            rows = list(rowset(task,split))
            digest.update(json.dumps([asdict(task),rows],sort_keys=True).encode())
            observation = roll.reset(task)
            while observation:
                slot = rows[roll.index][-2+int(observation.refreshed)]
                observation,_,result = roll.step(observation.version,slot)
            if result!=("handoff" if task.fault in ("missing","ambiguous") else "complete"):
                raise ValueError("Invalid simulator trace")
            counts[task.fault]+=1
        summary[split] = dict(tasks=n,views=2*n*STEPS,scenarios=dict(counts),sha256=digest.hexdigest())
    return summary


if __name__=="__main__":
    folder = Path(__file__).resolve().parents[1]/"docs/results/windows"
    atlas = make_atlas()
    atlas.save(folder/"operator-v3.png")
    summary = audit()
    summary["atlas_sha256"] = sha256((folder/"operator-v3.png").read_bytes()).hexdigest()
    (folder/"operator-v3.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    print(summary)
