"""UI checks and screenshot artifacts for GitHub Actions."""
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
(root/"previews").mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width":1400,"height":930})
    page.set_default_timeout(10000)
    errors = []
    page.on("pageerror",lambda error:errors.append(str(error)))
    page.goto((root/"sample-report"/"index.html").as_uri())
    page.wait_for_selector("#matrix strong")
    page.screenshot(path="previews/overview.png",full_page=True)
    page.locator("#threshold").press("ArrowRight")
    assert "Exploration" in page.locator("#policy").inner_text()
    page.locator("#reset").click()
    page.locator("#inspect").click()
    page.locator("#filter").select_option("explain")
    page.get_by_role("button",name="SHAP").first.click()
    assert page.locator(".effect").count()==6
    page.screenshot(path="previews/explanation.png",full_page=True)
    page.locator("[data-tab=compare]").click()
    assert page.locator("#models tr").count()>=4
    page.click("#stressTab")
    assert page.locator("#batches tr").count()==4
    assert page.locator("#batches td").count()==24
    assert "1,800" in page.inner_text("#capacity")
    page.select_option("#budget",label="1%")
    assert "360" in page.inner_text("#capacity")
    shifted = page.inner_text("#ranked")
    page.select_option("#scenario",label="Stable")
    assert shifted != page.inner_text("#ranked")
    page.screenshot(path="previews/drift.png",full_page=True)
    page.set_viewport_size({"width":390,"height":844})
    assert page.evaluate("document.documentElement.scrollWidth")<=390
    page.screenshot(path="previews/drift-mobile.png",full_page=True)
    page.locator("[data-tab=live]").click()
    page.locator("#play").click()
    page.wait_for_selector("#feed tr")
    page.locator("[data-tab=overview]").click()
    page.set_viewport_size({"width":390,"height":844})
    page.screenshot(path="previews/mobile.png",full_page=True)
    assert not errors, errors
    browser.close()
