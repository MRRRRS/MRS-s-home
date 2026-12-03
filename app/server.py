"""白酒行业年报问答知识库 —— 向量 + BM25 混合检索，答案带出处.

启动: python app/server.py    然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import jieba
import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
IDX = ROOT / "data" / "index"
load_dotenv(ROOT / ".env")

TOP_K = 6
CANDIDATES = 30
RRF_K = 60
QUERY_INSTRUCTION = "给定一个关于白酒上市公司年报的问题，检索能回答它的年报原文片段"

app = FastAPI(title="白酒年报问答库")

_chunks: list[dict] = []
_emb: np.ndarray | None = None
_bm25: dict | None = None
_model = None
_token_cache: dict[str, int] | None = None
_QUERY_PREFIX = ""


def load() -> None:
    global _chunks, _emb, _bm25, _model, _token_cache, _QUERY_PREFIX
    if _chunks:
        return
    _chunks = [json.loads(line) for line in (IDX / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    COMPANIES[:] = sorted({c["company"] for c in _chunks}, key=len, reverse=True)
    _emb = np.load(IDX / "emb.npy")
    _bm25 = json.loads((IDX / "bm25.json").read_text(encoding="utf-8"))
    _token_cache = {}
    from sentence_transformers import SentenceTransformer

    meta = json.loads((IDX / "meta.json").read_text(encoding="utf-8"))
    _QUERY_PREFIX = meta.get("query_prefix", "")
    model_path = meta["model"]
    if not Path(model_path).exists():
        # 换机器复现时退回 Hub 名称（设 HF_ENDPOINT=https://hf-mirror.com 下载）
        model_path = "Qwen/Qwen3-Embedding-0.6B"
    import torch

    _model = SentenceTransformer(model_path, device="cpu", model_kwargs={"dtype": torch.float32})


def _encode_query(q: str) -> np.ndarray:
    text = _QUERY_PREFIX + q
    v = _model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return v.astype(np.float32)


def vector_search(q: str, k: int = CANDIDATES, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
    v = _encode_query(q)
    scores = _emb @ v
    if mask is not None:
        scores = np.where(mask, scores, -1.0)
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]


def tokenize(text: str) -> list[str]:
    assert _token_cache is not None
    hit = _token_cache.get(text)
    if hit is None:
        toks = [t for t in jieba.cut(text) if t.strip()]
        if len(_token_cache) > 200_000:
            _token_cache.clear()
        _token_cache[text] = toks  # type: ignore[assignment]
        return toks
    return hit  # type: ignore[return-value]


def bm25_search(q: str, k: int = CANDIDATES, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
    assert _bm25 is not None
    df, lens, avgdl, N = _bm25["df"], _bm25["lens"], _bm25["avgdl"], _bm25["N"]
    toks = [t for t in jieba.cut(q) if t.strip()]
    if not toks:
        return []
    k1, b = 1.5, 0.75
    scores = np.zeros(N, dtype=np.float32)
    tokens = _bm25["tokens"]
    for t in toks:
        dfi = df.get(t)
        if not dfi:
            continue
        idf = math.log(1 + (N - dfi + 0.5) / (dfi + 0.5))
        for i, toks_i in enumerate(tokens):
            if mask is not None and not mask[i]:
                continue
            tf = toks_i.count(t)
            if not tf:
                continue
            dl = lens[i] or 1
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


CROSS_HINTS = ("十家", "各家", "哪家", "哪一", "最高", "最低", "比较", "谁")
COMPANIES: list[str] = []


def detect_company(q: str) -> str | None:
    """问题里只点名了一家、且不是跨公司比较题时，用它做元数据过滤。"""
    if any(h in q for h in CROSS_HINTS):
        return None
    hits = [c for c in COMPANIES if c in q]
    return hits[0] if len(hits) == 1 else None


def hybrid(q: str, k: int = TOP_K) -> list[dict]:
    company = detect_company(q)
    mask = None
    if company:
        mask = np.array([c["company"] == company for c in _chunks])
    vec = vector_search(q, mask=mask)
    lex = bm25_search(q, mask=mask)
    fused: dict[int, float] = {}
    for rank, (i, _) in enumerate(vec):
        fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
    for rank, (i, _) in enumerate(lex):
        fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
    vscore = dict(vec)
    bscore = dict(lex)
    order = sorted(fused, key=lambda i: -fused[i])[:k]
    out = []
    for i in order:
        ch = dict(_chunks[i])
        ch["id"] = len(out) + 1
        ch["score"] = round(fused[i], 4)
        ch["vec"] = round(vscore.get(i, 0.0), 4)
        ch["bm25"] = round(bscore.get(i, 0.0), 2)
        out.append(ch)
    return out


def answer(question: str, chunks: list[dict]) -> str:
    base = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY") or ""
    model = os.environ.get("ANTHROPIC_MODEL", "deepseek-v4-flash")
    if not base or not token:
        return "（未配置 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN，以下是检索结果，请自行阅读。）"

    context = "\n\n".join(
        f"[{c['id']}] {c['company']}《{c['report']}》{c['section']}（第 {c['page']} 页）\n{c['text']}"
        for c in chunks
    )
    system = (
        "你是白酒行业财报分析助手。只依据给定的年报片段回答问题。"
        "每个事实句后面必须标注来源编号，如 [2]；数字要带单位；"
        "如果片段里没有答案，直接说“材料里没有”，不要推测。"
    )
    resp = requests.post(
        f"{base}/v1/messages",
        headers={"x-api-key": token, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={
            "model": model,
            "max_tokens": 1600,
            "system": system,
            "messages": [{"role": "user", "content": f"材料：\n{context}\n\n问题：{question}"}],
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(b.get("text", "") for b in data.get("content", []))


class AskRequest(BaseModel):
    question: str


@app.on_event("startup")
def _startup() -> None:
    load()


@app.get("/api/stats")
def stats() -> dict:
    load()
    meta = json.loads((IDX / "meta.json").read_text(encoding="utf-8"))
    companies = sorted({c["company"] for c in _chunks})
    model_name = Path(meta["model"]).name
    if model_name in ("master", "snapshots"):
        model_name = "bge-small-zh-v1.5"
    return {"chunks": len(_chunks), "companies": companies, "model_name": model_name, **meta}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    load()
    chunks = hybrid(req.question)
    return {
        "question": req.question,
        "answer": answer(req.question, chunks),
        "sources": chunks,
        "company_filter": detect_company(req.question),
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "app" / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
