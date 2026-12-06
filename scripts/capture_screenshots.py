"""Capture screenshots of the running app with Playwright (uses the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/capture_screenshots.py [--width 1600 --height 1000 --out screenshots]

The Search screen is a single custom component (an iframe): its buttons are clicked inside that frame.
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8517"
ROOT = Path(__file__).resolve().parent.parent


def settle(page, ms=1500):
    page.wait_for_timeout(ms)
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=90_000)
    page.wait_for_timeout(500)


def shot(page, path, width, base_height):
    """Full-height screenshot for scrolling pages: grow the viewport to fit Streamlit's inner scroll area."""
    page.set_viewport_size({"width": width, "height": base_height})
    page.wait_for_timeout(600)
    h = page.evaluate("Math.max(document.querySelector('[data-testid=stMain]').scrollHeight, 700)")
    page.set_viewport_size({"width": width, "height": int(h) + 30})
    page.wait_for_timeout(1100)
    page.screenshot(path=path)
    page.set_viewport_size({"width": width, "height": base_height})
    page.wait_for_timeout(400)


def press(page, frame, element_id, wait=3500):
    """Click a control inside the Search component, then let Python rerun and the panel refresh."""
    frame.locator(f"#{element_id}").click()
    page.mouse.move(4, 4)   # move away so no tooltip appears in the screenshot
    settle(page, wait)


def nav(page, label):
    page.locator(".st-key-topbar").get_by_text(label, exact=True).click()
    settle(page)


def open_settings_and_pick(page, option_text):
    page.locator(".st-key-topbar").get_by_role("button", name="Settings").click()
    page.wait_for_timeout(1500)
    page.get_by_text(option_text, exact=True).click()
    settle(page, 2500)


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
        frame = page.frame_locator("iframe").first
        # The Search screen fills the window, so it is captured at the viewport size.
        page.screenshot(path=out / "01_search_start.png")

        press(page, frame, "adv")
        press(page, frame, "adv")
        page.wait_for_timeout(2000)
        page.screenshot(path=out / "02_search_1h.png")

        box = frame.locator("#wrap").bounding_box()      # the 3D map inside the component
        x, y = box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.47
        page.mouse.move(x, y)
        page.wait_for_timeout(800)
        page.mouse.click(x, y)
        settle(page, 4000)
        page.screenshot(path=out / "03_square_selected.png")

        for _ in range(16):
            if frame.locator(".found").count() or not frame.locator("#adv").is_visible():
                break
            press(page, frame, "adv")
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "04_search_result.png")

        nav(page, "Evidence")
        shot(page, out / "06_evidence.png", a.width, a.height)
        nav(page, "Past incidents")
        shot(page, out / "09_past_incidents.png", a.width, a.height)
        nav(page, "Method")
        shot(page, out / "07_method.png", a.width, a.height)
        page.locator("summary:visible", has_text="Technical reference").first.click()
        settle(page, 1500)
        shot(page, out / "10_technical_reference.png", a.width, a.height)

        # The 2D map (Settings -> Map view), in a fresh session.
        page = browser.new_page(viewport={"width": a.width, "height": a.height})
        page.goto(URL)
        settle(page, 10000)
        open_settings_and_pick(page, "2D map — priority squares")
        page.keyboard.press("Escape")
        page.mouse.click(5, 300)
        settle(page, 1500)
        shot(page, out / "08_map_2d.png", a.width, a.height)

        # Settings with the historical-records layer on, in a fresh session.
        page = browser.new_page(viewport={"width": a.width, "height": a.height})
        page.goto(URL)
        settle(page, 14000)
        open_settings_and_pick(page, "Synthetic demo records — invented, not real incidents")
        page.wait_for_timeout(3000)
        page.screenshot(path=out / "05_settings_history.png")
        browser.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
