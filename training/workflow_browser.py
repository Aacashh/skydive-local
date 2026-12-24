"""Playwright transfer probe on disposable, offline HTML. Never uses desktop input."""
from collections import Counter
from types import SimpleNamespace

from app.interface import Control
from app.live_forms import resolve


def scan(page):
    # Read the visible labels and ancestry, with no ground-truth field IDs.
    rows = page.locator("fieldset, span, input").evaluate_all("""nodes =>
      nodes.map((n,i) => [i,n.tagName,n.getAttribute('aria-label')||n.textContent,
        nodes.indexOf(n.parentElement.closest('fieldset')),n.checkVisibility()])""")
    roles = {"INPUT":"field", "FIELDSET":"group", "SPAN":"text"}
    return {(i,):(Control((i,),roles[tag],name,(0,0,1,1),parent=(parent,)),
                  SimpleNamespace(Name=name)) for i,tag,name,parent,visible in rows if visible}


def probe(page, layout, fault):
    profile = '<fieldset aria-label="Profile"><span>City: Leeds</span>'
    if fault=="conflict":
        profile += '<span>City: York</span>'
    profile += '<span hidden>City: Cork</span></fieldset>'
    shipping = '<fieldset aria-label="Shipping"><label>City<input aria-label="City"></label>'
    if fault=="duplicate":
        shipping += '<input aria-label="City">'
    shipping += '</fieldset>'
    billing = '<fieldset aria-label="Billing"><input aria-label="City" value="York"></fieldset>'
    parts = [profile, shipping, billing]
    if layout=="reverse":
        parts.reverse()
    if layout=="columns":
        parts = [billing,profile,shipping]
    page.set_content('<style>main{display:'+("flex" if layout=="columns" else "block")+
                     '}</style><main>'+"".join(parts)+'</main>')
    inputs = page.locator("input")
    original = inputs.evaluate_all("nodes => nodes.map(n=>n.value)")
    request = "Fill city in Shipping from Profile"
    try:
        binding, = resolve(request,"fixture",scan(page))
        if fault=="edited":
            page.locator("span").first.evaluate("n=>n.textContent='City: Cardiff'")
        if fault=="moved":
            page.locator("fieldset[aria-label=Shipping]").evaluate("n=>n.ariaLabel='History'")
        if binding not in resolve(request,"fixture",scan(page)):
            raise ValueError("Rebinding rejected")
    except ValueError:
        if not fault or inputs.evaluate_all("nodes => nodes.map(n=>n.value)")!=original:
            raise
        return "blocked"
    if fault:
        raise AssertionError("Proposed a write in a negative fixture")
    page.locator("fieldset, span, input").nth(binding.target[1][0]).fill(binding.value)
    if (page.locator("fieldset[aria-label=Shipping] input").input_value()!="Leeds" or
            page.locator("fieldset[aria-label=Billing] input").input_value()!="York"):
        raise AssertionError("Unexpected edit")
    return "verified"


def main():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome",headless=True)
        try:
            page = browser.new_page(offline=True)
            results = Counter(probe(page, layout, fault)
                              for layout in ("stacked","reverse","columns")
                              for fault in ("","conflict","duplicate","edited","moved"))
            print(dict(results))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
