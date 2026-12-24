from pathlib import Path
from playwright.sync_api import sync_playwright
from tools.navigation_eval import predict


def practice():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome",headless=True)
        page = browser.new_page()
        page.goto(Path("voice_practice.html").resolve().as_uri())
        controls = [(role,n.inner_text()) for role in ("link","button")
                    for n in page.get_by_role(role).all()]
        for i in range(6):
            text = page.get_by_role("heading").inner_text()[1:-1]
            route = predict(text,{"controls":controls})
            role,name = route.split(" ",1)
            page.get_by_role(role,name=name,exact=True).click()
            if role=="link":
                assert page.url.endswith("#"+name)
            assert page.locator("#score").inner_text()==f"{i+1} / 6 correct",route
        page.get_by_text("Start over").click()
        page.get_by_text("Coral",exact=True).click()
        page.get_by_role("button",name="Mark a miss").click()
        assert page.locator("#score").inner_text()=="0 / 6 correct"
        assert page.get_by_role("listitem").count()==2
        browser.close()
        print("Six targets, two misses and reset passed")


if __name__=="__main__":
    practice()
