"""从巨潮资讯 (cninfo) 下载白酒行业 10 家公司的最近一期年度报告全文.

用法: python scripts/01_download.py
产物: data/pdf/<公司代码>_<公司简称>_<年份>年报.pdf
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

COMPANIES = [
    ("600519", "贵州茅台"),
    ("000858", "五粮液"),
    ("000568", "泸州老窖"),
    ("600809", "山西汾酒"),
    ("002304", "洋河股份"),
    ("000596", "古井贡酒"),
    ("603369", "今世缘"),
    ("603589", "口子窖"),
    ("603198", "迎驾贡酒"),
    ("600702", "舍得酒业"),
]

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pdf"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Content-Type": "application/x-www-form-urlencoded",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
}
QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
SEARCH_URL = "http://www.cninfo.com.cn/new/information/topSearch/query"


def _post(url: str, data: dict) -> dict:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers=HEADERS)
    return json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace"))


def org_id(code: str) -> str:
    hits = _post(SEARCH_URL, {"keyWord": code, "maxNum": "5"})
    for hit in hits:
        if hit.get("code") == code:
            return hit["orgId"]
    raise RuntimeError(f"未找到 {code} 的 orgId")


def latest_annual_report(code: str, oid: str) -> dict:
    """返回最近一期「年度报告」正本（排除英文版、摘要、已取消）。"""
    data = _post(
        QUERY_URL,
        {
            "pageNum": "1",
            "pageSize": "30",
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": f"{code},{oid}",
            "searchkey": "",
            "secid": "",
            "category": "category_ndbg_szsh",
            "trade": "",
            "seDate": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        },
    )
    for ann in data.get("announcements") or []:
        title = ann["announcementTitle"]
        if "英文" in title or "摘要" in title or "已取消" in title:
            continue
        if "年度报告" in title:
            return ann
    raise RuntimeError(f"{code} 未找到年度报告")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for code, name in COMPANIES:
        oid = org_id(code)
        ann = latest_annual_report(code, oid)
        url = "http://static.cninfo.com.cn/" + ann["adjunctUrl"]
        import re

        mt = re.search(r"(20\d{2})\s*年年度报告", ann["announcementTitle"])
        year = mt.group(1) if mt else "unknown"
        dest = OUT / f"{code}_{name}_{year}年报.pdf"
        if not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
            blob = urllib.request.urlopen(req, timeout=180).read()
            dest.write_bytes(blob)
            time.sleep(1.2)
        manifest.append(
            {
                "code": code,
                "name": name,
                "year": year,
                "title": ann["announcementTitle"],
                "file": dest.name,
                "bytes": dest.stat().st_size,
                "source": url,
            }
        )
        print(f"[ok] {code} {name} {year} {dest.stat().st_size/1e6:.1f}MB")

    (ROOT / "data" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n共 {len(manifest)} 份，清单写入 data/manifest.json")


if __name__ == "__main__":
    main()
