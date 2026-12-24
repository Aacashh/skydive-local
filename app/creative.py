"""Local creative planner. Generated data never goes back through a command parser."""
import json
import math
import re

from app.drawing import COLORS, SHAPES, ring, validate
from app.native_plan import Goal, PALETTE

# Layout constraints for subjects from Live replays. The model chooses a palette
# per part. The renderer, not the model, supplies consistent shared endpoints.
LAYOUTS = {
    "sunflower": (
        ("stem", "line 320 215 320 360"),
        ("leaf", "line 320 310 268 298 235 258 284 267 320 310"),
        ("petals", "petals 320 135 45"),
        ("center", "circle 320 135 45")),
    "boat": (
        ("hull", "line 130 255 510 255 452 318 196 318 130 255"),
        ("mast", "line 315 55 315 255"),
        ("main sail", "line 327 73 475 233 327 233 327 73"),
        ("jib", "line 300 108 300 233 174 233 300 108"),
        ("sea", "line 85 335 175 330 240 341 325 330 410 341 480 330 550 335")),
}


def drawing_grammar(layout):
    colors = " | ".join(json.dumps(c) for c in COLORS)
    if layout:
        palette = {"stem":'("green" | "teal" | "brown")',
                   "leaf":'("green" | "teal")',
                   "center":'("brown" | "black" | "ink")'}
        chunks = ' "," '.join('quote '+palette.get(name,"color")+' " '+shape+'" quote'
                              for name,shape in layout)
    else:
        chunks = 'stroke ("," stroke){2,6}'
    return (r'root ::= "{\"chunks\":[" ' + chunks + r' "]}"' + "\n" +
            'color ::= ' + colors + "\n" +
            r'quote ::= "\""' + "\n" +
            'stroke ::= quote color (" line" pair pair pair{0,4} | " circle" pair num) quote\n'
            'pair ::= num num\n'
            'num ::= " " [1-9] [0-9] [0-9]?\n')


def intent(text):
    if re.match(r"(?:compose|draft|write|create|make) (?:me )?(?:(?:a|an|the) )?"
                r"(?:(?:short|brief|funny|little|new) )*(?:story|poem|haiku|essay|"
                r"paragraph|letter|speech|song|limerick|caption|joke|email|article)\b", text, re.I):
        return "writing"
    match = re.fullmatch(r"(?:draw|paint|sketch|illustrate) (?:me )?(.+)", text, re.I)
    if match:
        plain = re.sub(r" (?:for me|please|in paint)$", "", match[1].lower())
        if plain in ("something", "anything") or re.fullmatch(
                r"(?:(?:a|an|the) )?(?:(?:"+"|".join(COLORS)+") )?(?:"+"|".join(SHAPES)+")", plain):
            return ""
        return "drawing"
    return ""


def request(kind, text):
    if len(text)>250 or not text.isprintable() or re.search(
            r"\b(?:never|not|don['’]?t|cancel|stop|send|post|publish|submit|"
            r"open|save|upload|delete|share|run|click|download|shell|then)\b", text, re.I):
        raise ValueError("Describe just the new draft or drawing.")
    layout = None
    if kind=="drawing":
        subject = re.fullmatch(r"(?:draw|paint|sketch|illustrate) (?:me )?(?:a |the )?"
                               r"(?:\w+ )?(sunflower|(?:sail)?boat)[.?!]?",text,re.I)
        if subject:
            layout = LAYOUTS[subject[1].lower().removeprefix("sail")]
    instruction = (
        "Write the requested original text in 2 to 4 short chunks. Each chunk is a string "
        "of up to 70 characters. The chunks will be joined by spaces. No commentary."
        if kind == "writing" else
        "Design a recognizable line drawing on a white 640 by 400 canvas. "
        "Give 3 to 7 chunks as strings. Each starts with a color from "+", ".join(COLORS)+
        " then a space and either 'circle x y radius' or 'line x y x y ...' for a polyline. "
        "Use only integers separated by spaces. x from 10 to 630, y from 10 to 390. "
        "Keep circles inside. Choose a distinct path for each important part.")
    if layout:
        instruction = ("Choose appropriate colors for the requested illustration. "
                       "Use this stroke order: "+", ".join(name for name,_ in layout)+".")
    constraint = (dict(grammar=drawing_grammar(layout)) if kind=="drawing"
                  else dict(response_format={"type":"json_object"}))
    return dict(messages=[dict(role="system", content=instruction+
                ' Return only a JSON object {"chunks":["...", "..."]}.'),
                dict(role="user", content=text)], temperature=0, max_tokens=300,
                **constraint)


def compile_chunks(kind, content):
    data = json.loads(content)
    if (type(data) is not dict or set(data) != {"chunks"} or type(data["chunks"]) is not list
            or not 2 <= len(data["chunks"]) <= 8 or any(
                type(c) is not str or not c.strip() or not c.isprintable() or len(c)>120
                for c in data["chunks"])):
        raise ValueError("Invalid chunk plan")
    chunks = tuple(c.strip() for c in data["chunks"])
    if kind == "writing":
        draft = " ".join(chunks)
        if len(chunks)>4 or len(draft)>300 or "{result}" in draft:
            raise ValueError("Invalid draft")
        return Goal("Notepad", draft, (draft, chunks))
    if kind != "drawing":
        raise ValueError("Unknown creative task")
    strokes = []
    for i, chunk in enumerate(chunks):
        color, shape, *args = chunk.lower().split()
        if color not in PALETTE or not all(re.fullmatch(r"[0-9]{1,3}", n) for n in args):
            raise ValueError("Unknown stroke")
        nums = list(map(int, args))
        if shape == "petals" and len(nums)==3 and 10<=nums[2]<=70:
            x,y,r = nums
            for j in range(10):
                angle = math.tau*j/10
                points = ring(x+round(1.44*r*math.cos(angle)),
                              y+round(1.44*r*math.sin(angle)),round(.45*r))
                validate(points)
                strokes.append((f"petal {i+1}-{j+1}", PALETTE[color], tuple(map(tuple,points))))
            continue
        if shape == "circle" and len(nums)==3 and nums[2]>=5:
            points = ring(*nums)
        elif shape == "line" and 4<=len(nums)<=24 and len(nums)%2==0:
            points = [nums[j:j+2] for j in range(0,len(nums),2)]
        else:
            raise ValueError("Invalid geometry")
        validate(points)
        strokes.append((f"stroke {i+1}", PALETTE[color], tuple(map(tuple,points))))
    if len(strokes)>18:
        raise ValueError("Too many strokes")
    return Goal("Paint", f"New drawing · {len(strokes)} strokes", tuple(strokes))
