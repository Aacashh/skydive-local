"""Small, auditable capability boundary between language planning and the Windows mouse."""
from dataclasses import dataclass
import json
from http.client import HTTPSConnection
import operator

FLASH = "mistral-5-flash"
import re
from app.api_cost import estimate_chat_tokens, record_chat_usage
from app.planner import plan, initial
from app.drawing import SHAPES, COLORS

OPS = {"+": ("plus",operator.add), "-": ("minus",operator.sub), "*": ("multiply",operator.mul)}
ARITHMETIC = {**OPS, "x": OPS["*"], "×": OPS["*"], "times": OPS["*"],
              "multiplied by": OPS["*"], "plus": OPS["+"], "minus": OPS["-"]}
PALETTE = dict(ink="Black", black="Black", gray="Grey", red="Red", blue="Indigo", green="Green",
               teal="Turquoise", orange="Orange", yellow="Yellow", brown="Brown", pink="Rose", purple="Purple")


@dataclass(frozen=True)
class Goal:
    app: str
    title: str
    payload: tuple


def arithmetic_parts(expr):
    return re.fullmatch(
        r"([0-9]{1,6})\s*([+*x×-]|times|multiplied by|plus|minus)\s*([0-9]{1,6})[.!?]?",
        expr,re.I)


def calculate(expr):
    match = arithmetic_parts(expr)
    if not match:
        raise ValueError("Use two whole numbers up to six digits, with +, − (hyphen) or *.")
    a,op,b = match.groups()
    button, fn = ARITHMETIC[op.lower()]
    result = fn(int(a),int(b))
    if abs(result)>999999999:
        raise ValueError("Keep the result within nine digits.")
    return str(int(a)), button, str(int(b)), str(result)


def decompose(request,key,*,turn=None):
    system = """Translate a single request into a JSON object {"steps":["calculate 42 * 7","note Total {result}","draw a tree"]}.
A local controller supports Calculator, unsaved Notepad drafts via note, and Paint drawings via draw. Putting the answer in Notepad is supported. Use only requested steps, in order. Up to six. Calculate uses two unsigned integers and + - *.
Use literal {result} for the last calculation. Notes are one line, drawings one description.
Do not add examples or actions. For ambiguity, unsupported work, saving, sending, or actions outside those three apps return {"steps":[]}."""
    return " then ".join(language_steps(request,key,system,turn=turn))


def language_steps(request,key,system,*,trace=None,turn=None):
    """One provider request.  When `turn` (or `trace` to begin one) is given, the
    request is wrapped in a "provider" span carrying the turn ID; default None is
    a no-op and leaves existing call sites and tests unchanged."""
    if turn is None and trace is not None:
        turn = trace.begin_turn()
    body = dict(model=FLASH,reasoning_effort="low",max_tokens=1100,
                response_format={"type":"json_object"},
                messages=[dict(role="system",content=system),dict(role="user",content=request)])
    conn = HTTPSConnection("api.mistral.ai",timeout=25)
    ok = False
    try:
        if turn is not None:
            turn.begin("provider")
        conn.request("POST","/v1/chat/completions",json.dumps(body).encode(),
                     {"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status!=200:
            raise RuntimeError(f"Mistral returned HTTP {response.status}. Try a local command.")
        payload = json.loads(response.read(64000))
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        if isinstance(content,list):
            content = "".join(c["text"] for c in content if c["type"]=="text")
        fb_in, fb_out = estimate_chat_tokens(body["messages"], output_chars=len(content or ""))
        record_chat_usage(
            FLASH,
            usage=payload.get("usage") if isinstance(payload, dict) else None,
            fallback_prompt_tokens=fb_in,
            fallback_completion_tokens=fb_out,
            source="native_plan",
        )
        obj = json.loads(content)
        steps = obj["steps"]
        if (choice["finish_reason"]!="stop" or set(obj)!={"steps"} or type(steps)!=list
                or not 1<=len(steps)<=6 or any(type(s)!=str or not s.isprintable()
                or re.search(r";|\bthen\b",s,re.I) for s in steps)):
            raise ValueError
        ok = True
        return steps
    except (ValueError,KeyError,IndexError,TypeError,OSError):
        raise ValueError("No supported plan. Try a shorter, explicit instruction.") from None
    finally:
        if turn is not None:
            turn.end("provider",outcome="ok" if ok else "error")
        conn.close()


def desktop_plan(request, key="", prior=None, *, routes=None, cancelled=lambda:False, translated=False, turn=None):
    if not request.strip() or len(request)>1400:
        raise ValueError("Give me a short Windows task.")
    goals = []
    result = prior
    art_cache = {}
    parts = re.split(r"\s*(?:;|\n|,?\s+(?:and\s+)?then\s+)\s*", request.strip(),flags=re.I)
    if len(parts)>6:
        raise ValueError("Split this into six or fewer Windows tasks.")
    if cancelled():
        raise ValueError("Stopped.")
    # Known commands stay local. Only the drawing fragment needs remote geometry.
    prefix = r"^(?:please\s+)?(?:in (?:paint|calculator|notepad),?\s+)?"
    parts = [re.sub(prefix,"",part,flags=re.I) for part in parts]
    def needs_language(part):
        if re.match(r"^(?:note|write|type|draw|paint|sketch|illustrate) ",part,re.I):
            return False
        if re.match(r"^(?:calculate|compute|work out) ",part,re.I):
            expr = re.sub(r"^(?:calculate|compute|work out) | in calculator[.!?]?$","",part,flags=re.I)
            return not arithmetic_parts(expr) and bool(re.search(r"[a-wyz]",expr,re.I))
        return True

    if key and not translated and any(needs_language(part) for part in parts):
        if any(not part.strip() for part in parts) or re.search(
                r"\b(?:not|don'?t|never|cancel|stop|abort|send|post|publish|submit|save|upload|delete|share|run|launch|click|download|shell|powershell|either|or)\b",
                request.replace("’","'"),re.I):
            raise ValueError("Specify only a calculation, draft or drawing.")
        if routes is not None:
            routes.add(FLASH)
        return desktop_plan(decompose(request,key,turn=turn),key,routes=routes,cancelled=cancelled,translated=True,turn=turn)
    for part in parts:
        if cancelled():
            raise ValueError("Stopped.")
        if re.fullmatch(r"write (?:down )?the (?:result|answer|total) in notepad[.!?]?",part,re.I):
            part = "note Total = {result}"
        if re.match(r"^(?:note|write|type) ",part,re.I):
            text = re.sub(r" in notepad$","",part.split(" ",1)[1],flags=re.I).strip()
            if "{result}" in text and result is None:
                raise ValueError("What should I calculate first?")
            preview = text.replace("{result}",result or "")
            if not preview or len(preview)>300 or not preview.isprintable():
                raise ValueError("Use one printable line of up to 300 characters.")
            goals.append(Goal("Notepad",preview,(text,)))
        elif re.match(r"^(?:calculate|compute|work out) ",part,re.I):
            expr = re.sub(r"^(?:calculate|compute|work out) | in calculator$","",part.rstrip(".!?"),flags=re.I)
            a,op,b,result = calculate(expr)
            goals.append(Goal("Calculator",f"{expr} = {result}",(a,op,b,result)))
        elif re.match(r"^(?:draw|paint|sketch|illustrate) ",part,re.I):
            art = re.sub(r" in (?:ms )?paint$","",part.rstrip(".!?"),flags=re.I)
            art = re.sub(r"^(?:draw|sketch|illustrate|paint) (?:me )?(?:(?:a )?(?:picture|drawing|sketch) of )?",
                         "draw ", art, flags=re.I)
            if art.casefold()=="draw something":
                art = "draw a flower"
            # "draw a house and a tree" is a single Paint document.
            art = re.sub(r"\band (?=(?:a |an |the )?(?:(?:"+"|".join(COLORS)+r") )?(?:"
                         +"|".join(SHAPES)+r")\b)","and add ",art,flags=re.I)
            if re.search(r"\b(?:open|click|post|save|launch|write|type|upload|share|run)\b",art,re.I):
                raise ValueError("Describe just the drawing for Paint.")
            if art not in art_cache:
                try:
                    art_cache[art] = plan(art,initial(),route="auto" if key else "local",key=key,
                                          model=FLASH,cancelled=cancelled)
                except ValueError as exc:
                    if not key:
                        raise ValueError("Unsupported local drawing. Try a flower, house or tree, or enable Auto for custom art.") from exc
                    raise
            route, steps = art_cache[art]
            if routes is not None and route==FLASH:
                routes.add(FLASH)
            strokes = []
            for s in steps:
                if s["app"]!="Canvas":
                    raise ValueError("I can only draw inside Paint.")
            for name,stroke in steps[-1]["after"]["canvas"].items():
                strokes.append((name,PALETTE[stroke["color"]],tuple(map(tuple,stroke["points"]))))
            goals.append(Goal("Paint",", ".join(n+" · "+c for n,c,_ in strokes),tuple(strokes)))
        else:
            raise ValueError("Which app? Start with calculate, note or draw. Separate tasks with ‘then’.")
    return tuple(goals)
