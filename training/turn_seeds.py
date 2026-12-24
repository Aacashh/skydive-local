"""Generate synthetic spoken variations only. No desktop, transcripts or training secrets leave here."""
from http.client import HTTPSConnection
import json
from pathlib import Path
import time
from app.mistral_voice import configured_key

OUT = Path(__file__).with_name("turns.json")
INTENTS = {
    "editor": "open Notepad",
    "browser": "open my browser (generic, do not name a brand)",
    "tab": "open a fresh tab in this window",
    "close": "close this foreground window, not a tab",
    "list": "make a bulleted list of {items} here",
    "add": "append {items} to that list",
    "switch": "switch to the existing {app} window",
    "cancel": "stop the current operation immediately",
    "correct": "actually, open {app} instead, replacing the pending request",
    "click": "click the visible {control} button",
}

def batch(key, theme):
    prompt = f"""Create English speech training examples for a Windows assistant.
Style: {theme}. Return a JSON object with these keys, each an array of 8 short,
different natural paraphrases preserving exactly the intent and every literal
placeholder including braces. No extra actions or numbering.
{json.dumps(INTENTS)}
Include an additional key 'items' with 12 distinct short fictional lists as arrays of
3 to 5 related everyday items. No commands, names or sensitive information."""
    conn = HTTPSConnection("api.mistral.ai", timeout=100)
    try:
        data = dict(model="mistral-5-flash", messages=[dict(role="user", content=prompt)],
                    response_format=dict(type="json_object"), max_tokens=4096, reasoning_effort="low")
        conn.request("POST", "/v1/chat/completions", json.dumps(data),
                     {"Authorization":"Bearer "+key, "Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Flash HTTP {response.status}")
        message = json.loads(response.read(200000))["choices"][0]["message"]["content"]
        if isinstance(message, list):
            message = "".join(x["text"] for x in message if x["type"]=="text")
        return json.loads(message)
    finally:
        conn.close()

def generate():
    key = configured_key()
    if not key:
        raise RuntimeError("Configure MISTRAL_API_KEY.")
    seeds = {k: [] for k in [*INTENTS, "items"]}
    for style in ["conversational, brief", "thinking aloud with um or uh and false starts",
                  "polite casual Indian English", "terse follow-ups, then and also",
                  "varied everyday workplace vocabulary", "hesitant with pauses and self corrections"]:
        result = batch(key, style)
        for name, rows in seeds.items():
            for value in result[name]:
                if name=="items":
                    if not (isinstance(value,list) and 3<=len(value)<=5 and
                            all(isinstance(x,str) and x.isprintable() and 0<len(x)<=40 for x in value)):
                        continue
                elif not (isinstance(value,str) and value.isprintable() and 3<len(value)<140
                          and all(value.count(p)==INTENTS[name].count(p)
                                  for p in ("{items}","{app}","{control}"))):
                    continue
                if value not in rows:
                    rows.append(value)
        OUT.write_text(json.dumps(seeds, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        print(style, {k:len(v) for k,v in seeds.items()}, flush=True)
        time.sleep(1)

if __name__ == "__main__":
    generate()
