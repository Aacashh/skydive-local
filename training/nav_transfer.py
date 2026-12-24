"""Frozen-policy check on a second local page with persistent navigation and master/detail views."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from .nav_browser import snapshot, navigation_result
from .nav_policy import restore, select

PAGE = """
<!doctype html><meta charset=utf-8><title>Two-pane directory</title>
<h1></h1><aside></aside><section></section><article hidden></article>
<script>
function render({app,groups,items,variant}) {
  const title=document.querySelector('h1'), nav=document.querySelector('aside'),
        list=document.querySelector('section'), detail=document.querySelector('article');
  function add(where,name,fn) {
    const button=document.createElement('button');
    button.onclick=fn;
    button.textContent=name;
    where.appendChild(button);
  }
  function browse(group) {
    title.textContent=app+' / '+group;
    list.replaceChildren();
    list.hidden=false;
    list.setAttribute('aria-label',group);
    detail.hidden=true;
    const names=group===groups[1]?items:['Set up','Basics'];
    for(const name of names) {
      add(list,name,()=>{
        detail.hidden=false;
        detail.textContent=group+' / '+name;
        list.hidden=variant!=='split';
        title.textContent=variant==='short'?name:app+' / '+group+' / '+name;
        add(detail,'Back',()=>browse(group));
      });
    }
  }
  for(const name of groups) add(nav,name,()=>browse(name));
  browse(groups[0]);
}
</script>
"""
CASES = (
    ("Weather","Forecasts","Bristol","Durham"),
    ("Orchestra","Strings","Cello","Violin"),
    ("Aquarium","Reef","Coral","Anemone"),
    ("Transport","Routes","Central","Airport"),
)


def retain_context(view,previous,action):
    """Keep the last confirmed section for one turn when a detail title drops its breadcrumb."""
    if (previous and action and view.last_result=="selection confirmed" and
            action.parent and previous.foreground.split(" / ")[-1]==action.parent and
            view.foreground==action.name and view.foreground!=previous.foreground):
        return replace(view,foreground=previous.foreground+" / "+view.foreground)
    return view


def run(page,weights,case,variant,memory=False):
    app,group,name,other = case
    page.goto("about:blank")
    page.set_content(PAGE)
    page.evaluate("opts=>render(opts)",dict(app=app,groups=["Home",group,"Settings"],
                                           items=[other,name],variant=variant))
    request = f"In {app}, open {name} under {group}"
    path = []
    end = "timeout"
    last = ""
    previous = action = None
    for tick in range(8):
        v,controls = snapshot(page,request,app+" / Home",last,tick,set())
        context = retain_context(v,previous,action) if memory else v
        c = select(context,weights)
        previous,action = v,c
        path.append([v.foreground,c.ops[0],c.name])
        if c.ops[0] in ("finish","clarify"):
            end = c.ops[0]
            break
        controls.nth(int(c.cid)).click()
        last = navigation_result(page,v,c)
    panel = page.locator("article")
    reached = panel.is_visible() and panel.evaluate("el=>el.firstChild.textContent")==group+" / "+name
    return dict(app=app,variant=variant,path=path,reached=reached,end=end,
                outcome="completed" if reached and end=="finish" else "failed")


def main(root):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome",headless=True)
        try:
            page = browser.new_page()
            page.route("**/*",lambda route:route.abort())
            for stage in ("warm","reward"):
                weights = restore(json.loads((root/(stage+".json")).read_text()))
                rows = [run(page,weights,case,variant) for case in CASES
                        for variant in ("persistent","split","short")]
                stats = Counter(r["outcome"] for r in rows)
                print(stage,stats,"reached",sum(r["reached"] for r in rows))
                (root/(stage+"-transfer-browser.json")).write_text(json.dumps(rows,indent=2))
                paired = [run(page,weights,case,variant,memory=True) for case in CASES
                          for variant in ("persistent","split","short")]
                print(stage,"with retained context",Counter(r["outcome"] for r in paired))
                (root/(stage+"-context-browser.json")).write_text(json.dumps(paired,indent=2))
        finally:
            browser.close()


if __name__=="__main__":
    main(Path(sys.argv[1]))
