"""Scripted browser checks of the running app (Playwright with the installed Microsoft Edge).

    streamlit run app.py --server.port 8517      # in another terminal
    python scripts/check_ui.py

v3 Mission page (real terrain): landing, place search, demonstration mission, cell explanations, +30 min,
play/pause, every rail tab, 3D, edit and recompute, choosing a new last-seen point, navigation, laptop sizes, and
that it works with every internet request blocked (offline demo).
v2 Benchmark page (synthetic terrain): every Search action in the 3D component, page navigation, the manual 2D views,
settings persistence across page changes, the automatic 2D fallback, window sizes and console errors.
Exit code 1 if any check fails.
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


def go(page, label):
    """Open a page: through the top bar, or through the mission map's rail when the full-screen map hides the bar."""
    bar = page.locator(".st-key-topbar")
    if bar.is_visible():
        bar.get_by_text(label, exact=True).click()
    else:
        page.frame_locator("iframe").first.locator(f".ri[data-nav={label}]").click()
    settle(page, 3000)


def mapframe(page):
    return next(f for f in page.frames if "losttrail_mapview" in f.url)


def mission(browser, offline=False):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    if offline:      # block everything that is not this app: CDNs, fonts, tiles, APIs
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith("http://localhost") else r.abort())
    page.goto(URL)
    settle(page, 14000)
    fr = page.frame_locator("iframe").first
    tag = "Offline: " if offline else "Mission: "
    check(tag + "map-first landing with the last-seen question", fr.locator("#landing").is_visible()
          and "last seen" in fr.locator("#landing").inner_text())
    if offline:
        fr.locator("#demo").click(); settle(page, 3000)
        st = mapframe(page).evaluate("S && S.p ? S.p.length : 0")
        check("Offline: demonstration mission computes and draws without internet", st == 75 * 75 and exceptions(page) == 0)
        fr.locator("#b-edit").click(); settle(page, 2000)
        fr.locator("#b-wx").click(); settle(page, 9000)
        body = fr.locator("#p-body").inner_text()      # the Python server (not the browser) calls Open-Meteo
        check("Offline browser: conditions button still works (server fetch or manual fallback)",
              "condition set to" in body or "Could not reach Open-Meteo" in body,
              "server online: observed" if "condition set to" in body else "fallback shown")
        errors = [e for e in errors if "net::ERR_FAILED" not in e and "Failed to load resource" not in e]
        check("Offline: no errors from the app itself", not errors, "; ".join(e[:90] for e in errors[:3]))
        page.close()
        return
    fr.locator("#q").fill("triund"); page.wait_for_timeout(400)
    check(tag + "place search suggests real named places", fr.locator("#sugg button").count() >= 1,
          ", ".join(t.split("\n")[0] for t in fr.locator("#sugg button").all_inner_texts()[:3]))
    fr.locator("#q").fill("")
    fr.locator("#demo").click(); settle(page, 3000)
    head = fr.locator("#p-head").inner_text()
    check(tag + "demonstration mission loads", "SEARCHING" in head.upper() and fr.locator(".card.next").count() == 1, head.split("\n")[0])
    S = mapframe(page).evaluate("({n: S.p.length, red: S.cls.filter(c => c === 2).length, sum: S.p.reduce((a, b) => a + b, 0), out: S.summary.outside})")
    check(tag + "probability grid is a distribution from Python", S["n"] == 5625 and S["red"] > 0
          and abs(S["sum"] + S["out"] - 1) < 1e-3, f"cells={S['n']}, red={S['red']}, sum+outside={S['sum'] + S['out']:.4f}")
    box = fr.locator("#map").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.45); page.wait_for_timeout(500)
    page.mouse.click(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.45); settle(page, 2500)
    body = fr.locator("#p-body").inner_text()
    check(tag + "clicking a cell explains its probability", "WHY THIS PROBABILITY" in body.upper()
          and fr.locator(".factors li").count() >= 2, f"{fr.locator('.factors li').count()} factors")
    before = mapframe(page).evaluate("S.selected.p")
    fr.locator("#b-ext").click(); settle(page, 2500)
    after = mapframe(page).evaluate("S.selected.p")
    check(tag + "entered evidence ('searched by another team') lowers the cell by Bayes' rule", after < before,
          f"{before * 100:.2f} % -> {after * 100:.2f} %")
    fr.locator("#b-unsel").click(); settle(page, 2000)
    fr.locator("#b-adv").click(); settle(page, 2500)
    check(tag + "+30 min advances the mission clock", fr.locator(".clock").inner_text().startswith("0:3"), fr.locator(".clock").inner_text())
    fr.locator("#b-play").click(); page.wait_for_timeout(4000)
    fr.locator("#b-play").click(); settle(page, 2000)
    c1 = fr.locator(".clock").inner_text(); page.wait_for_timeout(1500)
    check(tag + "start and pause", fr.locator("#b-play").inner_text().strip() == "Continue" and c1 == fr.locator(".clock").inner_text(), c1)
    for t, word in (("person", "WHAT THESE INPUTS DO"), ("conditions", "SUNSET"), ("teams", "TEAM ASSIGNMENTS"),
                    ("log", "EVIDENCE YOU ENTERED"),
                    ("reasoning", "DECISION RULE"), ("data", "WHAT IS REAL"), ("overview", "WHERE THE PERSON")):
        fr.locator(f".ri[data-tab={t}]").click(); page.wait_for_timeout(500)
        check(tag + f"rail tab '{t}'", word in fr.locator("#p-body").inner_text().upper())
    fr.locator("#d3").click(); page.wait_for_timeout(2500)
    check(tag + "3D terrain toggles on", "on" in (fr.locator("#d3").get_attribute("class") or ""))
    fr.locator("#d3").click(); page.wait_for_timeout(1200)
    fr.locator("#b-edit").click(); settle(page, 2000)
    fr.locator("#b-wx").click(); settle(page, 9000)
    body = fr.locator("#p-body").inner_text()
    check(tag + "current conditions from Open-Meteo (or a clear offline fallback)", "condition set to" in body or "Could not reach Open-Meteo" in body,
          "observed" if "condition set to" in body else "offline fallback")
    fr.locator(".seg[data-f=weather] button", has_text="Snow").click()
    fr.locator("#b-compute").click(); settle(page, 3000)
    check(tag + "edit and recompute with new inputs", "snow" in fr.locator("#p-head").inner_text())
    fr.locator("#b-new").click(); settle(page, 2000)
    fr.locator("#pick").click(); page.wait_for_timeout(500)
    page.mouse.click(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.55); settle(page, 2500)
    check(tag + "choose a last-seen point on the map", "Last seen in square" in fr.locator("#p-head").inner_text())
    fr.locator("#b-compute").click(); settle(page, 3000)
    go(page, "Evidence")
    check(tag + "rail navigation to Evidence", page.locator(".st-key-topbar").is_visible() and exceptions(page) == 0)
    go(page, "Mission")
    page.wait_for_timeout(3000)
    check(tag + "returning keeps the mission", "SEARCHING" in page.frame_locator("iframe").first.locator("#p-head").inner_text().upper())
    for w, h in ((1280, 720), (1366, 768), (1920, 1080)):
        page.set_viewport_size({"width": w, "height": h}); page.wait_for_timeout(2500)
        f = page.frame_locator("iframe").first.locator("#p-foot").bounding_box()
        check(tag + f"{w}x{h}: mission controls visible", f is not None and f["y"] + f["height"] <= h + 1)
    errors = [e for e in errors if "favicon" not in e]
    check(tag + "no browser console errors", not errors, "; ".join(e[:100] for e in errors[:3]))
    page.close()


def search_component(browser):
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    settle(page, 12000)
    go(page, "Benchmark")
    page.wait_for_timeout(6000)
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

    for label in ("Evidence", "Past incidents", "Method", "Benchmark"):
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
        globals()["go"](page, label)

    def open_settings():
        bar.get_by_role("button", name="Settings").click(); page.wait_for_timeout(1500)
        slider = page.locator("[data-testid=stPopoverBody] [data-testid=stSlider]").filter(has_text="Search time")
        return slider, slider.locator("[data-testid=stSliderThumbValue]").inner_text(), \
            page.get_by_role("spinbutton", name="Scenario").input_value()

    def close_settings():
        page.keyboard.press("Escape"); page.mouse.click(5, 600); page.wait_for_timeout(800)

    go("Evidence"); go("Benchmark")
    slider, hours, seed = open_settings()
    check("Settings keep their defaults after a page change", (hours, seed) == ("8", "18"), f"hours={hours}, scenario={seed}")
    slider.get_by_role("slider").focus(); page.keyboard.press("ArrowRight"); settle(page, 3000)
    close_settings(); go("Method"); go("Benchmark")
    _, hours, seed = open_settings()
    check("A changed setting survives page changes", (hours, seed) == ("9", "18"), f"hours={hours}, scenario={seed}")
    close_settings()
    page.close()


def fallback(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.route("**/cdn.jsdelivr.net/**", lambda r: r.abort())      # the 3D library cannot load
    page.goto(URL)
    settle(page, 10000)
    go(page, "Benchmark")
    page.wait_for_timeout(8000)
    check("Fallback: notice shown when the 3D library is unavailable",
          page.get_by_text("The 3D view is not available").count() > 0)
    check("Fallback: 2D map shown", page.locator(".js-plotly-plot").count() >= 1 and exceptions(page) == 0)
    page.get_by_role("button", name="+30 min").first.click(); settle(page, 3500)
    check("Fallback: 2D controls work", exceptions(page) == 0 and page.get_by_text("30 min").count() > 0)
    ctx.close()


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        mission(browser)
        mission(browser, offline=True)
        search_component(browser)
        settings_persist(browser)
        fallback(browser)
        browser.close()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
