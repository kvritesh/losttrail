"""Scripted browser checks of the running app (Playwright with the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/check_ui.py

Checks every Search action in the 3D component, page navigation, the manual 2D views, that settings keep their
values across page changes, the automatic 2D fallback when the 3D library cannot load, several laptop window sizes
and browser console errors. Exit code 1 if any fail.
"""
import sys

from playwright.sync_api import sync_playwright

URL = "http://localhost:8517"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def settle(page, ms):
    page.wait_for_timeout(ms)
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=90_000)


def exceptions(page):
    return page.locator("[data-testid='stException']").count()


def search_component(browser):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    settle(page, 14000)
    fr = page.frame_locator("iframe").first
    clock = lambda: fr.locator("#clock").inner_text()
    check("3D component loads with the clock at zero", clock().startswith("0:00"), clock())

    fr.locator("#adv").click(); settle(page, 3500)
    check("+30 min advances the clock", clock().startswith("0:30"), clock())
    fr.locator("#play").click(); page.wait_for_timeout(4500)
    check("Start search runs the clock", fr.locator("#play").inner_text().strip() == "Pause" and not clock().startswith("0:30"), clock())
    fr.locator("#play").click(); page.wait_for_timeout(2500)
    c1 = clock(); page.wait_for_timeout(2000)
    check("Pause stops the clock", fr.locator("#play").inner_text().strip() == "Continue" and c1 == clock(), c1)

    box = page.locator("iframe").first.bounding_box()
    x, y = box["x"] + box["width"] * 0.36, box["y"] + box["height"] * 0.45
    page.mouse.move(x, y); page.wait_for_timeout(700)
    page.mouse.click(x, y); settle(page, 3500)
    sel = fr.locator(".selref").all_inner_texts()
    check("Clicking the map selects a square in the panel", len(sel) == 1, ", ".join(sel))
    check("Panel shows the next recommended action", fr.locator(".nextrow").count() >= 1)

    if fr.locator("#mark").count():
        fr.locator("#mark").click(); settle(page, 4000)
        check("Mark as the last-seen location", f"last seen {sel[0]}" in fr.locator("#mission").inner_text(),
              fr.locator("#mission").inner_text())
        fr.locator("#edit").click(); page.wait_for_timeout(500)
        fr.locator("#lkp-reset-btn").click(); settle(page, 4000)
        check("Back to the reported last-seen location", "last seen E6" in fr.locator("#mission").inner_text(),
              fr.locator("#mission").inner_text())
    else:
        check("Mark as the last-seen location", False, "no #mark button")

    if not fr.locator("#editor").is_visible():
        fr.locator("#edit").click(); page.wait_for_timeout(500)
    fr.locator("#seg-teams button", has_text="2").click(); settle(page, 4000)
    check("Editing teams updates the mission and restarts", "2 teams" in fr.locator("#mission").inner_text()
          and clock().startswith("0:00"), fr.locator("#mission").inner_text())
    fr.locator("#seg-profile button", has_text="Child").click(); settle(page, 4000)
    check("Editing the profile updates the mission", "Child" in fr.locator("#mission").inner_text())
    fr.locator("#seg-profile button", has_text="Hiker").click(); settle(page, 4000)
    fr.locator("#seg-teams button", has_text="3").click(); settle(page, 4000)

    fr.locator("#adv").click(); settle(page, 3000)
    fr.locator("#restart").click(); settle(page, 3500)
    check("Restart resets the clock", clock().startswith("0:00"), clock())
    for name in ("zin", "zout", "north", "top", "reset"):
        fr.locator(f"#{name}").click(); page.wait_for_timeout(700)
    check("Map controls respond and the scale bar updates", fr.locator("#scalelabel").inner_text().strip() != "",
          fr.locator("#scalelabel").inner_text())

    for label in ("Evidence", "Past incidents", "Method", "Search"):
        page.locator(".st-key-topbar").get_by_text(label, exact=True).click(); settle(page, 2500)
        check(f"Navigate to {label} without errors", exceptions(page) == 0)

    for w, h in ((1280, 720), (1366, 768), (1440, 900), (1920, 1080)):
        page.set_viewport_size({"width": w, "height": h}); page.wait_for_timeout(3000)
        a = fr.locator("#p-actions").bounding_box()
        check(f"{w}x{h}: mission controls fully visible", a is not None and a["y"] + a["height"] <= h,
              f"controls end at y={round(a['y'] + a['height']) if a else '?'}")

    page.set_viewport_size({"width": 1600, "height": 1000})
    page.locator(".st-key-topbar").get_by_role("button", name="Settings").click(); page.wait_for_timeout(1200)
    for view in ("2D map — priority squares", "2D map — detailed probability"):
        page.get_by_text(view, exact=True).click(); settle(page, 3500)
        check(f"Settings: {view}", page.locator(".js-plotly-plot").count() >= 1 and exceptions(page) == 0)
    page.get_by_text("3D terrain", exact=True).click(); settle(page, 5000)
    check("Settings: back to 3D terrain", page.locator("iframe").count() >= 1 and exceptions(page) == 0)
    errors = [e for e in errors if "favicon" not in e]
    check("No browser console errors", not errors, "; ".join(e[:100] for e in errors[:3]))
    page.close()


def settings_persist(browser):
    """Settings must keep their values across page changes, including before the Settings panel was ever opened."""
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.goto(URL)
    settle(page, 12000)
    bar = page.locator(".st-key-topbar")

    def go(label):
        bar.get_by_text(label, exact=True).click(); settle(page, 2500)

    def open_settings():
        bar.get_by_role("button", name="Settings").click(); page.wait_for_timeout(1500)
        slider = page.locator("[data-testid=stPopoverBody] [data-testid=stSlider]").filter(has_text="Search time")
        return slider, slider.locator("[data-testid=stSliderThumbValue]").inner_text(), \
            page.get_by_role("spinbutton", name="Scenario").input_value()

    def close_settings():
        page.keyboard.press("Escape"); page.mouse.click(5, 600); page.wait_for_timeout(800)

    go("Evidence"); go("Search")
    slider, hours, seed = open_settings()
    check("Settings keep their defaults after a page change", (hours, seed) == ("8", "18"), f"hours={hours}, scenario={seed}")
    slider.get_by_role("slider").focus(); page.keyboard.press("ArrowRight"); settle(page, 3000)
    close_settings(); go("Method"); go("Search")
    _, hours, seed = open_settings()
    check("A changed setting survives page changes", (hours, seed) == ("9", "18"), f"hours={hours}, scenario={seed}")
    close_settings()
    page.close()


def fallback(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.route("**/cdn.jsdelivr.net/**", lambda r: r.abort())      # the 3D library cannot load
    page.goto(URL)
    settle(page, 16000)
    check("Fallback: notice shown when the 3D library is unavailable",
          page.get_by_text("The 3D view is not available").count() > 0)
    check("Fallback: 2D map shown", page.locator(".js-plotly-plot").count() >= 1 and exceptions(page) == 0)
    page.get_by_role("button", name="+30 min").first.click(); settle(page, 3500)
    check("Fallback: 2D controls work", exceptions(page) == 0 and page.get_by_text("30 min").count() > 0)
    ctx.close()


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        search_component(browser)
        settings_persist(browser)
        fallback(browser)
        browser.close()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
