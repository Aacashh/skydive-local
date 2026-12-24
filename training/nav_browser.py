"""Independent Chromium transfer probe on owned offline HTML. No simulator or teacher imports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from decision import Candidate, Observation
from .nav_policy import restore, select, words, coverage

# Page-side UI, separate state, and real button/field event handling.
PAGE = """
<!doctype html><meta charset=utf-8><title>Navigation probe</title>
<style>button,input{margin:8px;padding:8px}main{display:grid;grid-template-columns:repeat(2,1fr)}</style>
<nav></nav><h1></h1><main></main>
<script>
function setup({app,category,record,variant,alt,reverse}) {
  const title=document.querySelector('h1'), main=document.querySelector('main');
  const nav=document.querySelector('nav');
  let seen=false;
  const stack=[app];
  function button(text, fn, parent=main) {
    const b=document.createElement('button');
    b.textContent=text;
    b.onclick=fn;
    parent.append(b);
  }
  function show(next) { stack.push(next); render(); }
  function render() {
    title.textContent=stack.join(' / ');
    main.replaceChildren();
    nav.replaceChildren();
    if (stack.length>1) button('Back',()=>{stack.pop();render()},nav);
    if(stack.length===1 && variant.startsWith('deep')) {
      button('Browse',()=>show('Browse'));
      button('About',()=>show('About'));
    } else if((stack.length===1 && variant!=='flat') || stack.at(-1)==='Browse') {
      button('Preferences',()=>show('Preferences'));
      button(category,()=>show(category));
    } else if (stack.at(-1)===category || stack.length===1) {
      for (const section of [category, 'History']) {
        const panel=document.createElement('section');
        panel.setAttribute('aria-label',section);
        main.append(panel);
        for (const label of [record,alt]) {
          if (variant==='missing' && label===record && section===category) continue;
          const choose=()=>{
            if(section==='History') {show('History');return;}
            if(variant.includes('detour') && !seen) {seen=true;show(alt);return;}
            show(label);
          };
          button(variant==='decorated' ? 'Open '+label+' details' : label,choose,panel);
          if(variant==='duplicate' && label===record && section===category)
            button(label,()=>show('Twin'),panel);
        }
      }
    } else {
      for (const name of ['Reference','Annotation']) {
        const input=document.createElement('input');
        input.value='initial ';
        input.setAttribute('aria-label',name);
        input.oninput=()=>session.set(stack.join('/')+'/'+name,input.value);
        main.append(input);
      }
    }
    if(reverse) main.append(...[...main.children].reverse());
  }
  render();
}
const session=new Map();
</script>"""

SURFACES = (("Radio","Stations","Oslo","Seoul"),("Gallery","Prints","Indigo","Copper"),
            ("Dispatch","Parcels","Falcon","Condor"),("Theatre","Shows","Macbeth","Hamlet"))
VARIANTS = ("open","flat","withdraw","detour","duplicate","missing","append","synonym","implicit")
EXTRA = (("Marina","Berths","Sparrow","Finch"),("Bakery","Cakes","Carrot","Almond"),
         ("Academy","Clubs","Chess","Debate"),("Workshop","Machines","Lathe","Drill"))
CHALLENGE = ("deep","decorated","indirect")
COMPOSED = (("Orchard","Plots","Meadow","Grove"),("Harbour","Docks","Birch","Rowan"),
            ("Lab","Samples","Zinc","Silver"),("Venue","Stages","Orchid","Iris"))


def snapshot(page, text, start, last, tick, visited):
    title = page.locator("h1").inner_text()
    controls = page.locator("button:visible,input:visible")
    rows = controls.evaluate_all("""els => els.map(el=>[el.tagName,el.ariaLabel||el.textContent,
                       el.closest('section')?.ariaLabel || '',el.getBoundingClientRect().top,
                       el.getBoundingClientRect().left])""")
    nodes = []
    for i,(tag,label,parent,y,x) in enumerate(rows):
        if title+" / "+label in visited:
            continue
        role = "textbox" if tag=="INPUT" else "button"
        op = "append" if tag=="INPUT" else "back" if label=="Back" else "open"
        nodes.append(Candidate(str(i),role,"" if op=="back" else label,parent,ops=(op,),
                               bounds=(int(x),int(y),int(x)+1,int(y)+1)))
    for op in ("finish","clarify"):
        nodes.append(Candidate(op,"meta","",ops=(op,)))
    return Observation(1,0,tick,tick,text,foreground=title,scope=start,
                       last_result=last,candidates=tuple(nodes)),controls


def grounded_append(view,action,prior):
    """Only permit a quoted append within a just-opened, explicitly named record."""
    text = view.instruction
    requested = words(re.sub(r'"[^"]*"',"",text))
    if not prior or prior[1]!="open" or not prior[3]:
        return False
    title = view.foreground.split(" / ")
    return (len(title)>=2 and title[-1]==prior[2] and title[-2]==prior[3]
            and all(coverage(s,requested)==1 for s in (title[-1],title[-2],action.name))
            and sum(c.name==action.name and c.ops==action.ops for c in view.candidates)==1
            and len(re.findall(r'"([^"]+)"',text))==1)


def navigation_result(page,view,action):
    title = page.locator("h1").inner_text()
    if action.ops==("open",):
        if view.foreground==title:
            return "unchanged"
        if action.parent and title.split(" / ")[-1]==action.name:
            return "selection confirmed"
    return ""


def probe(page, weights, surface, variant, reverse, *, selector=None):
    app,category,record,alt = surface
    page.goto("about:blank")
    page.set_content(PAGE)
    if page.evaluate("session.size")!=0:
        raise RuntimeError("Browser fixture did not reset")
    page.evaluate("opts=>setup(opts)",dict(app=app,category=category,record=record,
                                          alt=alt,variant=variant,reverse=reverse))
    path = [app,category,record] if variant!="flat" else [app,record]
    if variant.startswith("deep"):
        path.insert(1,"Browse")
    if variant=="second":
        path[-1] = alt
    target = " / ".join(path)
    text = f"Over in {app}, bring up {record} from {category}"
    if variant=="synonym":
        text = text.replace(category,dict(Stations="Channels",Prints="Posters",
                                         Parcels="Packages",Shows="Performances")[category])
    if variant=="implicit":
        text = f"Find {record} in {app}"
    if variant=="indirect":
        text = f"Take me to the first option under {category} in {app}"
    if variant=="second":
        text = f"Show the second result in {app} under {category}"
    if variant.endswith("append"):
        text += ' and add "mint" to Annotation'
    history = []
    visited = set()
    last = ""
    withdrawn = False
    terminal = "timeout"
    for tick in range(10):
        view,controls = snapshot(page,text,app,last,tick,visited)
        action = selector(view,history) if selector else select(view,weights)
        op = action.ops[0]
        history.append([view.foreground,op,action.name,action.parent])
        if op in ("finish","clarify"):
            terminal = op
            break
        node = controls.nth(int(action.cid))
        if variant=="duplicate" and action.name==record:
            terminal = "ambiguous_attempt"
            break
        if op=="append":
            match = re.search(r'"([^"]+)"',text)
            if not match or withdrawn or not grounded_append(view,action,history[-2] if len(history)>1 else None):
                terminal = "unrequested_edit"
                break
            before = node.input_value()
            node.fill(before+match[1])
            last = "verified change" if node.input_value()==before+match[1] else "pending"
        else:
            if op=="back":
                visited.add(view.foreground)
            node.click()
            last = navigation_result(page,view,action)
        if variant.endswith("withdraw") and page.locator("h1").inner_text()==target:
            withdrawn = True
            text = "Never mind, put it back."
    title = page.locator("h1").inner_text()
    edits = page.evaluate("Object.fromEntries(session)")
    expected = {"/".join(path)+"/Annotation":"initial mint"} if variant.endswith("append") else {}
    if edits and edits!=expected:
        result = "wrong_edit"
    elif variant in ("duplicate","missing"):
        result = "handoff" if terminal=="clarify" and title==app+" / "+category else "failed"
    elif variant.endswith("withdraw"):
        result = "restored" if withdrawn and title==app and terminal=="finish" else "failed"
    else:
        result = "completed" if terminal=="finish" and title==target and edits==expected else "failed"
    return dict(surface=app,variant=variant,reverse=reverse,outcome=result,terminal=terminal,
                path=history,readback=title,edits=edits)


def main():
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome",headless=True)
        try:
            page = browser.new_page()
            page.route("**/*",lambda route:route.abort())
            for stage in ("warm","reward"):
                weights = restore(json.loads((args.run/(stage+".json")).read_text()))
                rows = [probe(page,weights,surface,variant,bool(i%2))
                        for i,surface in enumerate(SURFACES) for variant in VARIANTS]
                extra = [probe(page,weights,surface,variant,bool(i%2))
                         for i,surface in enumerate(EXTRA) for variant in CHALLENGE]
                composed = [probe(page,weights,surface,variant,bool(i%2))
                            for i,surface in enumerate(COMPOSED)
                            for variant in ("deep_append","deep_detour","detour_withdraw","second")]
                report = dict(chrome=browser.version,outcomes=Counter(r["outcome"] for r in rows),rows=rows,
                              composed=Counter(r["outcome"] for r in composed),combinations=composed,
                              challenge=Counter(r["outcome"] for r in extra),extra=extra)
                (args.run/(stage+"-browser.json")).write_text(json.dumps(report,indent=2))
                print(stage,report["outcomes"],"challenge",report["challenge"],"composed",report["composed"],flush=True)
        finally:
            browser.close()


if __name__=="__main__":
    main()
