"""Live model evaluation on a network-isolated, non-submittable local application."""
import argparse
import io
import json
from pathlib import Path
import re
import threading
import time

from PIL import Image
from playwright.sync_api import sync_playwright

from app.cua_loop import CuaRunner
from app.desktop_actuator import DesktopActuator
from app.desktop_perception import (DesktopPerception, ScreenCapturer, DESKFORGE_VISION_PROFILE,
                                    DESKFORGE_CPU_VIT_PROFILE, MISTRAL_VISION_PROFILE, BoundedUiaScanner)
from app.resume_context import Resume
from backends.deskforge import DeskForgePolicy
from backends.mistral_cua import MistralRealtimePolicy, API_HOST
from cua_protocol import UiNode

RECT = (0, 0, 1280, 800)
PAGES = [
    ("Contact information", ["Full name", "Email address", "Phone number", "City"]),
    ("Education", ["University", "Degree", "Field of study", "Graduation year"]),
    ("Employment history", ["Most recent employer", "Most recent job title", "Start month and year", "End month and year"]),
]
HTML = """<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'">
<style>body{margin:0;background:#f2f5fa;font:17px Segoe UI;color:#15304a}header{background:#123454;color:white;padding:22px 12%;font-weight:bold}
main{margin:42px auto;width:850px;padding:32px 55px;background:white;border-radius:16px}
section{display:grid;grid-template-columns:1fr 1fr;gap:26px}input{display:block;width:100%;box-sizing:border-box;margin-top:9px;font:18px Segoe UI;padding:14px;border:1px solid #8093ad;border-radius:6px}
input:focus{outline:3px solid #2584ff}p{color:#516980}button{float:right;padding:14px 32px;background:#165996;border:0;border-radius:6px;color:white;font-size:16px}
button:disabled{background:#91a3b5}footer{margin-top:40px;height:50px;color:#64778e}</style>
<header>Northwind Labs &nbsp; / &nbsp; Careers</header><main></main>"""
GOAL = "Fill all blank fields on this page using my resume. Stop when filled. Do not click Next or submit."


class Browser:
    """Adapt browser focus, screenshot and input to production CUA interfaces."""
    def __init__(self, page, profile):
        self.page = page
        page.route("**/*", lambda route: route.abort())
        page.set_content(HTML)
        self.nodes = ()
        self.perception = DesktopPerception(
            profile=profile, capturer=ScreenCapturer(profile=profile, grab_fn=self.grab),
            scanner=BoundedUiaScanner(scan_fn=lambda *_: self.nodes),
            window_info_fn=lambda: (1, "chrome.exe", "Job application", RECT, (0, 0), "test"))
        self.actuator = DesktopActuator(driver=self, light_state_fn=self.state, cursor_hide_settle_s=0)

    def show(self, i):
        title, labels = PAGES[i]
        fields = "".join(f"<label>{name}<input autocomplete=off></label>" for name in labels)
        self.page.locator("main").evaluate("""(el, html)=>el.innerHTML=html""", f"""
          <p>Machine Learning Engineer &nbsp; / &nbsp; Step {i+1} of 3</p><h1>{title}</h1>
          <p>Enter details as shown on your résumé.</p><section>{fields}
          <label>Application reference<input readonly value="NW-259"></label></section>
          <footer><button type=button disabled>{'Next' if i<2 else 'Submit application'}</button>
          Application draft · Preview only</footer>""")
        self.page.locator("input").first.focus()
        self.refresh()

    def refresh(self):
        items = self.page.locator("input,button").evaluate_all("""els=>els.map(e=>{
          const r=e.getBoundingClientRect();
          return [e.labels?.[0]?.innerText.trim()||e.innerText,e.value||'',e===document.activeElement,
          e.readOnly,e.disabled,[r.left/1.28,r.top/.8,r.right/1.28,r.bottom/.8].map(Math.round)]})""")
        self.nodes = tuple(UiNode(i+1,"button" if disabled else "field",name,tuple(box),
                          tuple(k for k,v in [('focused',focus),('readonly',ro),('disabled',disabled)] if v),val)
                          for i,(name,val,focus,ro,disabled,box) in enumerate(items))
        assert self.nodes[4].value == "NW-259"

    def grab(self, rect):
        return Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")

    def foreground_hwnd(self):
        return 1

    def state(self, hwnd):
        return (1, "chrome.exe", "Job application", False, self.nodes)

    def click(self, x, y, **kwargs):
        if not self.page.evaluate("([x,y])=>document.elementFromPoint(x,y)?.tagName==='INPUT'", [x,y]):
            raise ValueError("Only input boxes can be clicked")
        self.page.mouse.click(x,y)
        self.refresh()

    def type_text(self, text, **kwargs):
        self.page.keyboard.insert_text(text)
        self.refresh()

    def press_keys(self, vks, **kwargs):
        if set(vks) not in ({9},{16,9}):
            raise ValueError("Tab only")
        self.page.keyboard.press("Shift+Tab" if 16 in vks else "Tab")
        self.refresh()


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["deskforge","mistral"])
    ap.add_argument("pdf",type=Path)
    ap.add_argument("answers",type=Path,help="Local JSON mapping field labels to lists of accepted values")
    ap.add_argument("--allow-mistral", action="store_true")
    args = ap.parse_args()
    cloud = args.backend == "mistral"
    if cloud and not args.allow_mistral:
        ap.error("Pass --allow-mistral to send excerpts and browser screenshots")
    resume = Resume.load(args.pdf, cloud=cloud)
    expected = json.loads(args.answers.read_text(encoding="utf-8-sig"))
    policy = MistralRealtimePolicy(base_url="https://api.mistral.ai/v1/chat/completions", early_stream=True) if cloud else DeskForgePolicy()
    if cloud and policy.api_host != API_HOST:
        raise ValueError("Official endpoint required")
    decide = policy.decide
    def diagnose(*args, **kwargs):
        calls.append(time.monotonic())
        try:
            return decide(*args, **kwargs)
        except Exception as exc:
            print("Inference error",type(exc).__name__,re.findall(r"finish=\w+, chars=\d+",str(exc)),re.findall(r"\b[45]\d{2}\b",str(exc))[:1],flush=True)
            raise
    policy.decide = diagnose
    start = time.monotonic()
    try:
        policy.warm(threading.Event())
        print("Warm-up seconds",round(time.monotonic()-start,2),flush=True)
        profile = MISTRAL_VISION_PROFILE if cloud else (DESKFORGE_CPU_VIT_PROFILE if policy.no_mmproj_offload else DESKFORGE_VISION_PROFILE)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome",headless=True)
            page = browser.new_page(viewport={"width":1280,"height":800})
            ui = Browser(page,profile)
            runner = CuaRunner(ui.perception,ui.actuator,policy,adaptive_quality=True,enable_done_gate=True)
            for i,(_,labels) in enumerate(PAGES):
                calls = []
                ui.show(i)
                result = runner.run(GOAL,resume=resume,resume_hwnd=1,max_steps=12,timeout_s=120)
                ui.refresh()
                scores = {n.name: ("blank" if not n.value else "correct" if normalize(n.value) in
                          [normalize(x) for x in expected[n.name]] else "wrong") for n in ui.nodes[:4]}
                print(json.dumps(dict(page=i+1,calls=len(calls),status=result.status,ms=result.elapsed_ms,
                      actions=[r.action.op for r in result.receipts],scores=scores)),flush=True)

            ui.perception.close()
            browser.close()
    finally:
        policy.close()


if __name__ == "__main__":
    main()
