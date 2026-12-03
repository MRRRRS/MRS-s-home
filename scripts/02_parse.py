"""用本地 MinerU 把年报 PDF 解析成 Markdown（保留 <!-- page N of M --> 页码锚点）.

用法:
    python scripts/02_parse.py            # 解析全部未解析的 PDF
    python scripts/02_parse.py 600519     # 只解析指定公司代码

产物: data/md/<pdf 同名>.md
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdf"
MD_DIR = ROOT / "data" / "md"
MINERU = os.environ.get("MINERU_BIN") or str(Path.home() / ".local" / "bin" / "mineru.exe")


def parse_one(pdf: Path) -> None:
    out = MD_DIR / (pdf.stem + ".md")
    if out.exists() and out.stat().st_size > 1000:
        print(f"[skip] {pdf.name}")
        return
    cmd = [MINERU, "parse", str(pdf), "-p", "all", "--wait", "3600", "-o", str(out)]
    print(f"[parse] {pdf.name} -> {out.name}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out.exists():
        print(f"[fail] {pdf.name}: {(proc.stdout + proc.stderr)[-500:]}", flush=True)
    else:
        print(f"[done] {pdf.name} {out.stat().st_size/1024:.0f}KB", flush=True)


def main() -> None:
    MD_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    for item in manifest:
        if wanted and item["code"] not in wanted:
            continue
        parse_one(PDF_DIR / item["file"])


if __name__ == "__main__":
    main()
