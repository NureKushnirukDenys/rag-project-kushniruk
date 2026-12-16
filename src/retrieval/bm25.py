"""ЛБ-4, завдання 2: розріджений пошук BM25 над тим самим корпусом chunks.jsonl.

Використано пакет rank_bm25 (BM25Okapi). Корпус малий (6 686 чанків), тому індекс
будується в пам'яті за кілька секунд під час першого виклику і кешується.

Запуск:  python -m src.retrieval.bm25 "Who was Alan Turing?" [--k 5] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import load_settings, resolve
from src.embeddings.build_index import load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Короткий список англійських стоп-слів: службові слова не несуть змісту,
# але отримують ненульову вагу IDF і "засмічують" ранжування.
STOPWORDS = frozenset("""
a an the and or but if then else of to in on at by for with from as into onto about over under
is are was were be been being am do does did done have has had having can could may might must
shall should will would this that these those it its it's they them their there here what which
who whom whose when where why how i you he she we me my your his her our us not no so than too
very also just only some any all each other such more most much many s t
""".split())


def tokenize(text: str) -> list[str]:
    "Нижній регістр, слова з латинських літер/цифр, без стоп-слів."
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    "BM25-індекс над чанками корпусу з метаданими для видачі."

    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75,
                 include_title: bool = True):
        self.chunks = chunks
        docs = []
        for c in chunks:
            title = (c.get("metadata") or {}).get("title", "")
            text = f"{title}. {c['text']}" if include_title and title else c["text"]
            docs.append(tokenize(text))
        self.bm25 = BM25Okapi(docs, k1=k1, b=b)

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        hits = []
        for rank, idx in enumerate(top, start=1):
            if scores[idx] <= 0:   # жодного спільного терма із запитом
                break
            c = self.chunks[idx]
            meta = c.get("metadata") or {}
            hits.append({"rank": rank, "chunk_id": c["chunk_id"], "score": round(float(scores[idx]), 4),
                         "doc_id": str(c["doc_id"]), "chunk_index": int(c["chunk_index"]),
                         "title": meta.get("title", ""), "url": meta.get("url", ""), "text": c["text"]})
        return hits


@lru_cache(maxsize=1)
def _cached_index(chunks_path: str, k1: float, b: float, include_title: bool) -> BM25Index:
    return BM25Index(load_chunks(resolve(chunks_path)), k1=k1, b=b, include_title=include_title)


def get_bm25_index(cfg: dict[str, Any]) -> BM25Index:
    p = cfg.get("retrieval", {}).get("bm25", {})
    return _cached_index(cfg["data"]["chunks_path"], float(p.get("k1", 1.5)), float(p.get("b", 0.75)),
                         bool(p.get("include_title", True)))


def bm25_search(query: str, k: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    "Повертає top-k чанків за BM25."
    return get_bm25_index(cfg).search(query, k)


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25-пошук top-k чанків (ЛБ-4)")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    k = args.k or int(cfg.get("retrieval", {}).get("top_k", 5))
    hits = bm25_search(args.query, k, cfg)
    if args.json:
        print(json.dumps({"query": args.query, "results": hits}, ensure_ascii=False, indent=2))
        return
    print(f"Запит: {args.query}   (токени: {tokenize(args.query)})\n")
    print(f"{'#':<3}{'score':<9}{'chunk_id':<20}title")
    print("-" * 70)
    for h in hits:
        print(f"{h['rank']:<3}{h['score']:<9.3f}{h['chunk_id']:<20}{h['title']}")
        print(f"   {h['text'][:160]}...")


if __name__ == "__main__":
    main()
