"""ЛБ-4, завдання 1 і 3: щільний, розріджений та гібридний (RRF) пошук з єдиним інтерфейсом.

RRF (Cormack et al., 2009):  RRF(d) = sum_i 1 / (k + rank_i(d)),  k = 60.

Запуск:
  python -m src.retrieval.hybrid "Who was Alan Turing?"              # dense | bm25 | hybrid поруч
  python -m src.retrieval.hybrid "Who was Alan Turing?" --mode hybrid --k 5 --json
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from src.config import load_settings
from src.retrieval.bm25 import bm25_search
from src.retrieval.search import dense_search, get_collection

MODES = ("dense", "bm25", "hybrid")


def rrf_fuse(rankings: dict[str, list[dict[str, Any]]], k: int = 60) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion: об'єднує кілька ранжованих списків чанків.

    rankings: {"dense": [...], "bm25": [...]}, кожен список упорядкований за спаданням релевантності.
    Повертає список, упорядкований за сумою 1/(k + rank); зберігає ранги з кожного джерела.
    """
    fused: dict[str, dict[str, Any]] = {}
    for source, hits in rankings.items():
        for rank, hit in enumerate(hits, start=1):
            entry = fused.get(hit["chunk_id"])
            if entry is None:
                entry = {key: hit[key] for key in ("chunk_id", "doc_id", "title", "url", "text") if key in hit}
                entry.update(rrf_score=0.0, ranks={})
                fused[hit["chunk_id"]] = entry
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["ranks"][source] = rank
    ordered = sorted(fused.values(), key=lambda e: (-e["rrf_score"], min(e["ranks"].values())))
    for rank, entry in enumerate(ordered, start=1):
        entry["rank"] = rank
        entry["score"] = round(entry.pop("rrf_score"), 6)
    return ordered


class Retriever:
    "Тримає відкриту колекцію Chroma та BM25-індекс, щоб не завантажувати їх на кожен запит."

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        r = cfg.get("retrieval", {})
        self.candidate_k = int(r.get("candidate_k", 20))
        self.rrf_k = int(r.get("rrf_k", 60))
        self.collection = get_collection(cfg)

    def dense(self, query: str, k: int) -> list[dict[str, Any]]:
        return dense_search(query, k, self.cfg, self.collection)

    def bm25(self, query: str, k: int) -> list[dict[str, Any]]:
        return bm25_search(query, k, self.cfg)

    def hybrid(self, query: str, k: int) -> list[dict[str, Any]]:
        "Гібридний пошук: top-candidate_k з кожного ретривера -> RRF -> top-k."
        n = max(k, self.candidate_k)
        return rrf_fuse({"dense": self.dense(query, n), "bm25": self.bm25(query, n)}, k=self.rrf_k)[:k]

    def search(self, query: str, k: int, mode: str = "hybrid") -> list[dict[str, Any]]:
        if mode not in MODES:
            raise ValueError(f"Невідомий режим пошуку: {mode}; доступні {MODES}")
        return getattr(self, mode)(query, k)


def hybrid_search(query: str, k: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    "Функція з методички: приймає запит, повертає top-k чанків з об'єднаним рангом RRF."
    return Retriever(cfg).hybrid(query, k)


def _short(h: dict[str, Any]) -> str:
    return f"{h['chunk_id']:<18}{h['title'][:28]:<29}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Порівняння dense / BM25 / hybrid (ЛБ-4)")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--mode", choices=MODES, default=None, help="Показати лише один режим")
    parser.add_argument("--config", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    k = args.k or int(cfg.get("retrieval", {}).get("top_k", 5))
    retriever = Retriever(cfg)
    modes = [args.mode] if args.mode else list(MODES)
    results = {m: retriever.search(args.query, k, m) for m in modes}
    if args.json:
        slim = {m: [{x: h[x] for x in ("rank", "chunk_id", "score", "title", "ranks") if x in h} for h in hs]
                for m, hs in results.items()}
        print(json.dumps({"query": args.query, "results": slim}, ensure_ascii=False, indent=2))
        return
    print(f"Запит: {args.query}\n")
    print("#  " + "".join(f"{m.upper():<47}" for m in modes))
    print("-" * (3 + 47 * len(modes)))
    for i in range(k):
        row = f"{i + 1:<3}"
        for m in modes:
            hs = results[m]
            row += (_short(hs[i]) if i < len(hs) else "").ljust(47)
        print(row)


if __name__ == "__main__":
    main()
