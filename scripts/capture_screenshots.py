"""Capture dashboard screenshots with Playwright (uses the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/capture_screenshots.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8517"
OUT = Path(__file__).resolve().parent.parent / "screenshots"


def settle(page, ms=2500):
    page.wait_for_timeout(ms)
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=60_000)


def click(page, text, times=1):
    for _ in range(times):
        page.get_by_role("button", name=text).first.click()
        settle(page, 1500)


def main():
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.goto(URL)
        settle(page, 5000)
        page.screenshot(path=OUT / "01_mission_start.png", full_page=True)
        click(page, "⏩ +30 min", times=4)
        page.screenshot(path=OUT / "02_mission_2h.png", full_page=True)
        page.get_by_text("Reveal true location").click()
        settle(page)
        click(page, "⏭ Run to end")
        page.screenshot(path=OUT / "03_mission_end_truth.png", full_page=True)

        page.get_by_role("tab", name="⚔️ Head-to-head").click()
        settle(page)
        click(page, "⏭ Run both to end")
        page.screenshot(path=OUT / "04_head_to_head.png", full_page=True)

        page.get_by_role("tab", name="📊 Experiments").click()
        settle(page)
        page.screenshot(path=OUT / "05_experiments.png", full_page=True)

        page.get_by_role("tab", name="🧠 How it works").click()
        settle(page)
        page.screenshot(path=OUT / "06_how_it_works.png", full_page=True)
        browser.close()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
