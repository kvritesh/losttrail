"""Capture dashboard screenshots with Playwright (uses the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/capture_screenshots.py [--width 1600 --height 1000 --out screenshots]
"""
import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8517"
ROOT = Path(__file__).resolve().parent.parent


def settle(page, ms=1800):
    page.wait_for_timeout(ms)
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=90_000)
    page.wait_for_timeout(600)


def click(page, pattern, times=1):
    for _ in range(times):
        btn = page.get_by_role("button", name=re.compile(pattern)).first
        if not btn.is_enabled():
            return
        btn.click()
        settle(page, 1200)


def shot(page, path, width, base_height=1000):
    """Full-height screenshot: Streamlit scrolls an inner container, so grow the viewport to fit it."""
    page.set_viewport_size({"width": width, "height": base_height})
    page.wait_for_timeout(700)
    h = page.evaluate("Math.max(document.querySelector('[data-testid=stMain]').scrollHeight, 900)")
    page.set_viewport_size({"width": width, "height": int(h) + 30})
    page.wait_for_timeout(1200)
    page.screenshot(path=path)
    page.set_viewport_size({"width": width, "height": base_height})


def tab(page, pattern):
    page.get_by_role("tab", name=re.compile(pattern)).click()
    settle(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--out", default="screenshots")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": args.width, "height": args.height})
        page.goto(URL)
        settle(page, 6000)
        shot(page, out / "01_mission_start.png", args.width, args.height)
        click(page, r"\+30 min", times=2)
        shot(page, out / "02_mission_1h.png", args.width, args.height)
        page.get_by_text("Reveal true location").click()
        settle(page)
        click(page, "Run to end")
        shot(page, out / "03_mission_end_truth.png", args.width, args.height)
        page.get_by_text("Terrain", exact=True).click()
        settle(page)
        shot(page, out / "04_terrain_layer.png", args.width, args.height)
        tab(page, "Head-to-head")
        click(page, "Run both to end")
        shot(page, out / "05_head_to_head.png", args.width, args.height)
        tab(page, "Experiments")
        shot(page, out / "06_experiments.png", args.width, args.height)
        tab(page, "How it works")
        shot(page, out / "07_how_it_works.png", args.width, args.height)
        browser.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
