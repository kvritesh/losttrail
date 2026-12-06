"""Capture screenshots of the running app with Playwright (uses the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/capture_screenshots.py [--width 1600 --height 1000 --out screenshots]
"""
import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8517"
ROOT = Path(__file__).resolve().parent.parent


def settle(page, ms=1500):
    page.wait_for_timeout(ms)
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=90_000)
    page.wait_for_timeout(500)


def shot(page, path, width, base_height):
    """Full-height screenshot: Streamlit scrolls an inner container, so grow the viewport to fit it."""
    page.set_viewport_size({"width": width, "height": base_height})
    page.wait_for_timeout(600)
    h = page.evaluate("Math.max(document.querySelector('[data-testid=stMain]').scrollHeight, 700)")
    page.set_viewport_size({"width": width, "height": int(h) + 30})
    page.wait_for_timeout(1100)
    page.screenshot(path=path)
    page.set_viewport_size({"width": width, "height": base_height})
    page.wait_for_timeout(400)


def click(page, pattern, times=1):
    for _ in range(times):
        btn = page.get_by_role("button", name=re.compile(pattern)).first
        if not btn.is_enabled():
            return
        btn.click()
        page.mouse.move(4, 4)   # move away so no tooltip appears in the screenshot
        settle(page, 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--out", default="screenshots")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": a.width, "height": a.height})
        page.goto(URL)
        settle(page, 14000)   # allow the 3D library to load and the terrain to build
        shot(page, out / "01_search_start.png", a.width, a.height)

        click(page, r"\+30 min", times=2)
        page.wait_for_timeout(3000)
        shot(page, out / "02_search_1h.png", a.width, a.height)

        box = page.locator("iframe").first.bounding_box()      # the 3D terrain component
        page.mouse.move(box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.47)
        page.wait_for_timeout(800)
        page.mouse.click(box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.47)
        settle(page, 4000)
        shot(page, out / "03_square_selected.png", a.width, a.height)

        for _ in range(16):
            if page.get_by_text("Person found").count() or not page.get_by_role(
                    "button", name=re.compile(r"\+30 min")).first.is_enabled():
                break
            click(page, r"\+30 min")
        shot(page, out / "04_search_result.png", a.width, a.height)

        page.get_by_role("tab", name=re.compile("^Evidence$")).click()
        settle(page)
        shot(page, out / "06_evidence.png", a.width, a.height)
        page.get_by_role("tab", name=re.compile("^Past incidents$")).click()
        settle(page)
        shot(page, out / "09_past_incidents.png", a.width, a.height)
        page.get_by_role("tab", name=re.compile("^Method$")).click()
        settle(page)
        shot(page, out / "07_method.png", a.width, a.height)
        page.locator("summary:visible", has_text="Technical reference").first.click()
        settle(page, 1500)
        shot(page, out / "10_technical_reference.png", a.width, a.height)

        # The 2D map (Settings -> Map view), in a fresh session.
        page = browser.new_page(viewport={"width": a.width, "height": a.height})
        page.goto(URL)
        settle(page, 8000)
        page.evaluate("document.querySelector('[data-testid=stPopoverButton]').click()")
        page.wait_for_timeout(1500)
        page.evaluate("""() => { const l = [...document.querySelectorAll('label')]
            .find(e => e.innerText.includes('2D map — priority squares')); if (l) l.click(); }""")
        settle(page, 2500)
        page.keyboard.press("Escape")
        page.mouse.click(5, 5)
        settle(page, 1500)
        shot(page, out / "08_map_2d.png", a.width, a.height)

        # Settings with the historical-records layer on, in a fresh session.
        page = browser.new_page(viewport={"width": a.width, "height": a.height})
        page.goto(URL)
        settle(page, 12000)
        page.evaluate("document.querySelector('[data-testid=stPopoverButton]').click()")
        page.wait_for_timeout(1500)
        page.evaluate("""() => { const l = [...document.querySelectorAll('label')]
            .find(e => e.innerText.includes('Synthetic demo records')); if (l) l.click(); }""")
        settle(page, 2500)
        page.screenshot(path=out / "05_settings_history.png")
        browser.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
