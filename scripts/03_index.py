"""切块 + 建索引：向量（Qwen3-Embedding-0.6B）与 BM25（jieba）.

切法沿用第三课：约 800 字一块、重合 120 字、尽量在句末收尾；
每块带四个标签（公司、章节、页码、块序号），向量化时把「公司名 + 章节名」写进文本。

用法:
    python scripts/03_index.py            # 切块 + 建两种索引
    python scripts/03_index.py --chunks   # 只重新切块

产物: data/index/chunks.jsonl, data/index/emb.npy, data/index/bm25.json, data/index/meta.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import jieba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MD_DIR = ROOT / "data" / "md"
IDX_DIR = ROOT / "data" / "index"
CHUNK_CHARS = 800
OVERLAP_CHARS = 120
def _local_model_path() -> str | None:
    """在 ~/models（ModelScope 下载缓存）里找已落地的 embedding 模型。"""
    base = Path.home() / "models"
    if base.exists():
        for p in base.rglob("config_sentence_transformers.json"):
            if "Qwen3-Embedding" in str(p):
                return str(p.parent)
    return None


EMBED_MODEL = os.environ.get("EMBED_MODEL") or _local_model_path() or "Qwen/Qwen3-Embedding-0.6B"


def _query_prefix(model: str) -> str:
    """检索型 embedding 的查询侧指令；文档侧不加。"""
    low = model.lower()
    if "bge" in low:
        return "为这个句子生成表示以用于检索相关文章："
    if "qwen3-embedding" in low:
        return "Instruct: 给定一个关于白酒上市公司年报的问题，检索能回答它的年报原文片段\nQuery: "
    return ""


PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s+of\s+(\d+)\s*-->")
IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
FOOTNOTE_RE = re.compile(r"<small>.*?</small>", re.S)
DETAILS_RE = re.compile(r"<details>.*?</details>", re.S)
SENT_END = "。！？；!?;\n"
TABLE_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
PAGE_NO_RE = re.compile(r"^\d{1,4}\s*/\s*\d{1,4}$")


class _RowParser(HTMLParser):
    """把 HTML 表格摊成「| 单元格 | 单元格 |」的行文本，尽量保住行列关系。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append(text)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(c for c in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_pipe(html_text: str) -> list[str]:
    p = _RowParser()
    try:
        p.feed(html_text)
    except Exception:
        return []
    rows = [r for r in p.rows if any(c.strip() for c in r)]
    if not rows:
        return []
    p.rows = rows
    width = max(len(r) for r in rows)
    out = []
    for i, row in enumerate(p.rows):
        cells = row + [""] * (width - len(row))
        out.append("| " + " | ".join(cells) + " |")
        if i == 0:
            out.append("|" + "---|" * width)
    return out


def clean_line(line: str) -> str:
    line = IMG_RE.sub("", line)
    line = line.replace("<br>", " ").strip()
    return line


def iter_pages(md_text: str):
    """把整份 markdown 拆成 (页码, 行列表)，并去掉图片/脚注等非正文块。

    HTML 表格（MinerU 对复杂表的输出形式）在这里被摊成 | 单元格 | 这样的行文本，
    后面统一按表格处理，行列关系不丢。
    """
    md_text = FOOTNOTE_RE.sub("", md_text)
    md_text = DETAILS_RE.sub("", md_text)
    raw_pages: list[tuple[int, list[str]]] = []
    page, buf = None, []
    for line in md_text.splitlines():
        m = PAGE_RE.search(line)
        if m:
            if page is not None:
                raw_pages.append((page, buf))
            page, buf = int(m.group(1)), []
            continue
        if page is None:
            continue
        buf.append(line)
    if page is not None:
        raw_pages.append((page, buf))

    pages: list[tuple[int, list[str]]] = []
    for pno, lines in raw_pages:
        text = "\n".join(lines)
        if "<table" in text.lower():
            text = TABLE_RE.sub(lambda m: "\n" + "\n".join(html_table_to_pipe(m.group(0))) + "\n", text)
        pages.append((pno, [clean_line(x) for x in text.splitlines()]))

    # 去掉每页重复的页眉页脚（公司名 + 年度报告、页码），否则会挤占每个块
    freq: dict[str, int] = {}
    for _, lines in pages:
        for seen in {x.strip() for x in lines if x.strip()}:
            freq[seen] = freq.get(seen, 0) + 1
    threshold = max(3, int(len(pages) * 0.3))
    boiler = {k for k, v in freq.items() if v >= threshold and len(k) <= 40}

    for pno, lines in pages:
        kept = [x for x in lines if not PAGE_NO_RE.match(x.strip()) and x.strip() not in boiler]
        yield pno, kept


def page_segments(lines: list[str]):
    """页内切成 (章节路径, 类型, 文本) 的段落序列；表格整块保留。"""
    section: list[str] = []
    out = []
    para: list[str] = []
    table: list[str] = []

    def flush_para():
        if para:
            text = "\n".join(x for x in para if x).strip()
            if text:
                out.append((tuple(section), "text", text))
            para.clear()

    def flush_table():
        if table:
            out.append((tuple(section), "table", "\n".join(table)))
            table.clear()

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("|"):
            flush_para()
            table.append(line)
            continue
        flush_table()
        if not line:
            flush_para()
            continue
        if line.startswith("#"):
            flush_para()
            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("#").strip()
            section = section[: level - 1] + [title]
            continue
        para.append(line)
    flush_table()
    flush_para()
    return out


def split_long(text: str, limit: int):
    """把超长段落按句末切开，避免把一句话拦腰截断。"""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(ch) for ch in SENT_END)
            if cut > limit * 0.5:
                end = start + cut + 1
        pieces.append(text[start:end])
        start = end
    return pieces


def chunk_document(path: Path, meta: dict) -> list[dict]:
    md_text = path.read_text(encoding="utf-8", errors="replace")
    units = []  # (page, section, kind, text)
    for page, lines in iter_pages(md_text):
        for section, kind, text in page_segments(lines):
            if kind == "table" and len(text) > CHUNK_CHARS:
                rows = text.splitlines()
                head, body = rows[:2], rows[2:]
                block, size = list(head), sum(len(r) for r in head)
                for row in body:
                    if size + len(row) > CHUNK_CHARS and len(block) > len(head):
                        units.append((page, section, "table", "\n".join(block)))
                        block, size = list(head), sum(len(r) for r in head)
                    block.append(row)
                    size += len(row)
                if len(block) > len(head):
                    units.append((page, section, "table", "\n".join(block)))
                continue
            for piece in split_long(text, CHUNK_CHARS):
                units.append((page, section, kind, piece))

    chunks: list[dict] = []
    buf: list[str] = []
    state = {"size": 0, "page": None, "section": None}

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            chunks.append(
                {
                    "company": meta["name"],
                    "code": meta["code"],
                    "report": meta["file"],
                    "section": " / ".join(state["section"]) if state["section"] else "（无章节）",
                    "page": state["page"],
                    "text": text,
                }
            )
        # 带重合：把上一块的尾部当作下一块的开头，页码归到下一块的新内容
        tail = text[-OVERLAP_CHARS:] if len(text) > OVERLAP_CHARS else text
        buf.clear()
        if tail.strip():
            buf.append(tail)
        state["size"] = len(tail)
        state["page"] = None
        state["section"] = None

    for page, section, kind, text in units:
        if state["size"] + len(text) > CHUNK_CHARS and state["size"] > OVERLAP_CHARS:
            flush()
        if state["page"] is None:
            state["page"] = page
        if state["section"] is None:
            state["section"] = section
        buf.append(text)
        state["size"] += len(text)
    flush()

    for i, ch in enumerate(chunks, 1):
        ch["chunk_id"] = f"{meta['code']}-{i:05d}"
    return chunks


def build_bm25(token_lists: list[list[str]]):
    """极简 BM25（k1=1.5, b=0.75），倒排存 JSON。"""
    df: dict[str, int] = {}
    for toks in token_lists:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    lens = [len(t) for t in token_lists]
    return {"df": df, "lens": lens, "avgdl": (sum(lens) / len(lens)) if lens else 0.0, "N": len(token_lists)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", action="store_true", help="只重新切块，跳过向量化")
    args = ap.parse_args()

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    IDX_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []
    for meta in manifest:
        md_path = MD_DIR / (Path(meta["file"]).stem + ".md")
        if not md_path.exists():
            print(f"[miss] {md_path.name}")
            continue
        chunks = chunk_document(md_path, meta)
        all_chunks.extend(chunks)
        print(f"[chunk] {meta['name']}: {len(chunks)} 块")

    with (IDX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print(f"共 {len(all_chunks)} 块")

    # BM25
    t0 = time.time()
    token_lists = [list(jieba.cut(ch["text"])) for ch in all_chunks]
    bm25 = build_bm25(token_lists)
    bm25["tokens"] = token_lists
    (IDX_DIR / "bm25.json").write_text(json.dumps(bm25, ensure_ascii=False), encoding="utf-8")
    print(f"[bm25] 词表 {len(bm25['df'])}，耗时 {time.time()-t0:.0f}s")

    if args.chunks:
        return

    # 向量
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    import torch

    model = SentenceTransformer(EMBED_MODEL, device="cpu", model_kwargs={"dtype": torch.float32})
    texts = [f"{c['company']} {c['section']}\n{c['text']}" for c in all_chunks]
    emb = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.save(IDX_DIR / "emb.npy", emb)
    meta_out = {
        "model": EMBED_MODEL,
        "dim": int(emb.shape[1]),
        "count": int(emb.shape[0]),
        "chunk_chars": CHUNK_CHARS,
        "overlap_chars": OVERLAP_CHARS,
        "query_prefix": _query_prefix(EMBED_MODEL),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embed_seconds": round(time.time() - t0, 1),
    }
    (IDX_DIR / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[emb] {emb.shape} 耗时 {meta_out['embed_seconds']}s model={EMBED_MODEL}")


if __name__ == "__main__":
    main()
