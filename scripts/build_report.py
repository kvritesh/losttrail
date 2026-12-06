"""Convert report/LostTrail_Report.md to a page-numbered A4 PDF (Playwright + installed Microsoft Edge).

    python scripts/build_report.py
"""
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "LostTrail_Report.md"
HTML = ROOT / "report" / "LostTrail_Report.html"
PDF = ROOT / "report" / "LostTrail_Report.pdf"

CSS = """
body { font-family: 'Cambria', 'Georgia', serif; font-size: 11pt; line-height: 1.5; color: #111; text-align: justify; }
h1, h2, h3 { font-family: 'Segoe UI', Arial, sans-serif; text-align: left; }
h1 { font-size: 20pt; color: #0b3d5c; }
h2 { font-size: 14pt; margin-top: 24px; border-bottom: 1.5px solid #0b3d5c; padding-bottom: 3px; color: #0b3d5c;
     page-break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 14px; page-break-after: avoid; }
table { border-collapse: collapse; margin: 8px auto; font-size: 9.5pt; page-break-inside: avoid; text-align: left; }
th, td { border: 1px solid #bbb; padding: 4px 7px; }
th { background: #eef3f7; }
code, pre { font-family: Consolas, monospace; font-size: 9pt; }
pre { background: #f5f7f9; padding: 8px 10px; border-left: 3px solid #0b3d5c; text-align: left;
      white-space: pre-wrap; page-break-inside: avoid; }
img { display: block; max-width: 100%; margin: 8px auto 2px; page-break-inside: avoid; }
p.caption { text-align: center; font-size: 9.5pt; color: #444; font-style: italic; margin-top: 0; }
hr { border: 0; border-top: 1px solid #ccc; }
.title-page { text-align: center; padding-top: 28mm; page-break-after: always; }
.title-page h1 { font-size: 30pt; margin-bottom: 6px; border: none; text-align: center; }
.title-page .subtitle { font-size: 14pt; color: #333; margin-bottom: 36px; }
.title-page table { margin: 26px auto; font-size: 11.5pt; }
.title-page td { border: none; padding: 5px 12px; text-align: left; }
.title-page td:first-child { font-weight: bold; color: #0b3d5c; text-align: right; }
.page-break { page-break-after: always; }
.toc ol { line-height: 1.9; }
"""


def main():
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "md_in_html"])
    HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>LostTrail — Project Report</title><style>{CSS}</style></head>"
                    f"<body>{body}</body></html>", encoding="utf-8")
    from playwright.sync_api import sync_playwright
    footer = ("<div style='font-size:8px;width:100%;text-align:center;color:#666;font-family:Segoe UI'>"
              "LostTrail &middot; BTAM531 CIA-3 &middot; Page <span class='pageNumber'></span> of "
              "<span class='totalPages'></span></div>")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page()
        page.goto(HTML.as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(PDF), format="A4", print_background=True, display_header_footer=True,
                 header_template="<div></div>", footer_template=footer,
                 margin={"top": "18mm", "bottom": "18mm", "left": "18mm", "right": "18mm"})
        browser.close()
    print("wrote", PDF)


if __name__ == "__main__":
    main()
