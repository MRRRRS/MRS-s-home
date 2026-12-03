"""把 docs/结论.md 渲染成一页 PDF，并给问答页面截图.

用法:
    python scripts/05_report.py            # 生成 docs/结论.pdf
    python scripts/05_report.py --shot     # 再给页面截一张图（需先启动 app/server.py）

依赖本机 Chrome / Edge 的 headless 模式，不额外装浏览器。
"""

from __future__ import annotations

import argparse
import html
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

BROWSERS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 12mm 14mm; }
body { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 9.4pt; line-height: 1.52; color: #1d1d1f; }
h1 { font-size: 15pt; margin: 0 0 3pt; letter-spacing: .5px; }
h2 { font-size: 11pt; margin: 9pt 0 3pt; padding-bottom: 2pt; border-bottom: 1px solid #e4e4e0; }
h3 { font-size: 10.5pt; margin: 8pt 0 2pt; }
p, li { margin: 2.5pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; margin: 4pt 0; }
th, td { border: 1px solid #ddd; padding: 2pt 4pt; text-align: left; }
th { background: #f4f3ef; font-weight: 600; }
code { background: #f4f3ef; padding: 0 3px; border-radius: 3px; font-size: 9pt; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #8a1c1c; background: #faf7f5; color: #444; }
.sub { color: #6b6b70; font-size: 9pt; margin-bottom: 10pt; }
"""


def render_pdf() -> None:
    import markdown

    md_path = DOCS / "结论.md"
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    # 第一行当标题，第二行当副标题
    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>结论</title><style>{CSS}</style></head><body>{body}</body></html>"""
    tmp = Path(tempfile.gettempdir()) / "baijiu_conclusion.html"
    tmp.write_text(html_doc, encoding="utf-8")

    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser is None:
        raise SystemExit("找不到 Chrome/Edge")
    out = DOCS / "结论.pdf"
    subprocess.run(
        [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out}",
            tmp.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print(f"[pdf] {out} {out.stat().st_size/1024:.0f}KB")


def screenshot(question: str) -> None:
    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser is None:
        raise SystemExit("找不到 Chrome/Edge")
    shot_dir = ROOT / "eval" / "screenshots"
    shot_dir.mkdir(parents=True, exist_ok=True)
    out = shot_dir / f"qa_{int(time.time())}.png"
    url = "http://127.0.0.1:8000/?q=" + urllib.parse.quote(question)
    subprocess.run(
        [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--virtual-time-budget=45000",
            "--window-size=1360,1900",
            f"--screenshot={out}",
            url,
        ],
        check=True,
        capture_output=True,
    )
    print(f"[png] {out} {out.stat().st_size/1024:.0f}KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", action="store_true")
    ap.add_argument("--question", default="贵州茅台2025年直销渠道收入是多少、占营业收入多少？")
    args = ap.parse_args()
    render_pdf()
    if args.shot:
        screenshot(args.question)
