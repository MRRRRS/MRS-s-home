"""跑 10 道题，逐题记录召回了哪些块、模型怎么答.

用法: python scripts/04_eval.py
产物: eval/run.json（完整记录）、eval/run.md（人读版）
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import server  # noqa: E402  (app/server.py)

EVAL = ROOT / "eval"


def main() -> None:
    server.load()
    questions = json.loads((EVAL / "questions.json").read_text(encoding="utf-8"))
    records = []
    for q in questions:
        t0 = time.time()
        company_filter = server.detect_company(q["question"])
        chunks = server.hybrid(q["question"])
        ans = server.answer(q["question"], chunks)
        records.append(
            {
                **q,
                "company_filter": company_filter,
                "elapsed_s": round(time.time() - t0, 1),
                "answer": ans,
                "retrieved": [
                    {
                        "id": c["id"],
                        "company": c["company"],
                        "section": c["section"],
                        "page": c["page"],
                        "score": c["score"],
                        "vec": c["vec"],
                        "bm25": c["bm25"],
                        "preview": c["text"][:160].replace("\n", " "),
                    }
                    for c in chunks
                ],
            }
        )
        heads = ", ".join(f"[{c['id']}]{c['company']}p{c['page']}" for c in chunks)
        print(f"[{q['id']}] {q['elapsed_s'] if 'elapsed_s' in q else ''} {heads}", flush=True)

    (EVAL / "run.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 逐题实验记录", "", "| 题号 | 类型 | 召回出处（前 6） | 耗时 |", "| --- | --- | --- | --- |"]
    for r in records:
        heads = "<br>".join(
            f"[{c['id']}] {c['company']} · {c['section']} · p{c['page']}（融合 {c['score']}）" for c in r["retrieved"]
        )
        lines.append(f"| {r['id']} | {r['type']} | {heads} | {r['elapsed_s']}s |")
    body = ["", "## 逐题回答", ""]
    for r in records:
        body += [f"### {r['id']} · {r['type']}", "", f"**问：** {r['question']}", "", f"**答：** {r['answer']}", ""]
    (EVAL / "run.md").write_text("\n".join(lines + body), encoding="utf-8")
    print("写入 eval/run.json / eval/run.md")


if __name__ == "__main__":
    main()
