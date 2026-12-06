"""Convert report/LostTrail_Report.md to PDF using Microsoft Edge's headless printer.

    python scripts/build_report.py
"""
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "LostTrail_Report.md"
HTML = ROOT / "report" / "LostTrail_Report.html"
PDF = ROOT / "report" / "LostTrail_Report.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 21pt; margin-bottom: 4px; color: #0b3d5c; }
h2 { font-size: 14pt; margin-top: 22px; border-bottom: 1.5px solid #0b3d5c; padding-bottom: 3px; color: #0b3d5c; }
h3 { font-size: 11.5pt; margin-top: 14px; }
table { border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; }
th, td { border: 1px solid #bbb; padding: 4px 7px; text-align: left; }
th { background: #eef3f7; }
code, pre { font-family: Consolas, monospace; font-size: 9pt; }
pre { background: #f5f5f5; padding: 8px; border-radius: 4px; }
img { max-width: 100%; margin: 6px 0; page-break-inside: avoid; }
hr { border: 0; border-top: 1px solid #ccc; }
"""


def main():
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                    f"<body>{body}</body></html>", encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={ROOT / '.edge-tmp'}", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120)
    print("wrote", PDF)


if __name__ == "__main__":
    main()
