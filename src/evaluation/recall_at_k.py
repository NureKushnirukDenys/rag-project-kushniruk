"""ЛБ-3, завдання 5: Recall@5 / Recall@10 на tests/eval-set.jsonl та підбір параметрів HNSW.

Запуск:
  python -m src.evaluation.recall_at_k                 # метрики для поточного індексу
  python -m src.evaluation.recall_at_k --experiments   # + сітка параметрів HNSW і точний пошук
"""
from __future__ import annotations

import argparse
import itertools
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from src.config import load_settings, resolve
from src.embeddings.build_index import build_collection, load_chunks
from src.embeddings.encoder import encode_texts
from src.retrieval.search import get_collection

KS = (1, 5, 10)


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def recall_at_k(ranked: list[list[str]], relevant: list[set[str]], k: int) -> float:
    "Частка запитів, для яких хоча б один релевантний чанк є серед перших k."
    hits = sum(1 for r, rel in zip(ranked, relevant) if rel & set(r[:k]))
    return hits / len(ranked)


def mrr(ranked: list[list[str]], relevant: list[set[str]], k: int = 10) -> float:
    total = 0.0
    for r, rel in zip(ranked, relevant):
        for i, cid in enumerate(r[:k], start=1):
            if cid in rel:
                total += 1 / i
                break
    return total / len(ranked)


def metrics(ranked, relevant) -> dict[str, float]:
    out = {f"recall@{k}": round(recall_at_k(ranked, relevant, k), 4) for k in KS}
    out["mrr@10"] = round(mrr(ranked, relevant), 4)
    return out


def query_collection(collection, qvecs: np.ndarray, k: int) -> list[list[str]]:
    return collection.query(query_embeddings=qvecs, n_results=k, include=[])["ids"]


def exact_search(vectors: np.ndarray, ids: list[str], qvecs: np.ndarray, k: int) -> list[list[str]]:
    "Точний (brute-force) пошук за косинусною подібністю — верхня межа для ANN."
    sims = qvecs @ vectors.T
    top = np.argsort(-sims, axis=1)[:, :k]
    return [[ids[j] for j in row] for row in top]


def ann_overlap(ranked: list[list[str]], exact: list[list[str]], k: int = 10) -> float:
    "Середня частка точних top-k сусідів, знайдених HNSW (recall самого ANN-індексу)."
    return sum(len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ranked, exact)) / len(ranked)


def run_experiments(cfg, eval_set, qvecs, relevant) -> list[dict[str, Any]]:
    """Сітка параметрів HNSW. Кожна конфігурація будується у новому тимчасовому каталозі,
    а ef_search задається під час створення колекції (так результати не змішуються)."""
    chunks = load_chunks(resolve(cfg["data"]["chunks_path"]))
    ids = [c["chunk_id"] for c in chunks]
    vectors = np.load(resolve(cfg["index"]["persist_dir"]).parent / "embeddings.npy")
    exact = exact_search(vectors, ids, qvecs, 10)
    rows = [{"config": "exact (brute-force)", **metrics(exact, relevant), "ann_overlap@10": 1.0}]
    print(rows[-1])

    grid = list(itertools.product((4, 16, 32), (16, 100), (5, 10, 50, 100)))
    grid.append((16, 200, 100))
    for m, efc, efs in grid:
        params = {"space": "cosine", "max_neighbors": m, "ef_construction": efc, "ef_search": efs}
        with tempfile.TemporaryDirectory() as tmp:
            client = chromadb.PersistentClient(path=tmp)
            col = build_collection(client, "exp-collection", params, chunks, vectors)
            t0 = time.perf_counter()
            ranked = query_collection(col, qvecs, 10)
            ms = (time.perf_counter() - t0) * 1000 / len(eval_set)
        rows.append({"config": f"HNSW M={m}, ef_c={efc}, ef_s={efs}", **metrics(ranked, relevant),
                     "ann_overlap@10": round(ann_overlap(ranked, exact), 4),
                     "ms_per_query": round(ms, 2)})
        print(rows[-1])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Recall@k на оцінювальному наборі (ЛБ-3)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--experiments", action="store_true", help="Сітка параметрів HNSW")
    parser.add_argument("--out", default="reports/lab-3/results.json")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    eval_set = load_eval_set(resolve(cfg["data"]["eval_set_path"]))
    relevant = [set(e["relevant_chunk_ids"]) for e in eval_set]
    emb = cfg["embeddings"]
    qvecs = encode_texts([e["query"] for e in eval_set], emb["model_name"],
                         normalize=bool(emb.get("normalize", True)), device=emb.get("device", "cpu"))

    ranked = query_collection(get_collection(cfg), qvecs, 10)
    main_metrics = metrics(ranked, relevant)
    per_query = []
    for e, r in zip(eval_set, ranked):
        rank = next((i for i, cid in enumerate(r, start=1) if cid in set(e["relevant_chunk_ids"])), None)
        per_query.append({"query_id": e["query_id"], "query": e["query"], "title": e["title"],
                          "relevant": e["relevant_chunk_ids"], "rank": rank, "top3": r[:3]})

    print(f"Запитів: {len(eval_set)}")
    print(json.dumps(main_metrics, indent=2))
    for p in per_query:
        print(f"{p['query_id']}  rank={str(p['rank']):<5} {p['title']}")

    result = {"n_queries": len(eval_set), "index": cfg["index"], "metrics": main_metrics,
              "per_query": per_query}
    if args.experiments:
        result["experiments"] = run_experiments(cfg, eval_set, qvecs, relevant)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результати збережено: {out}")


if __name__ == "__main__":
    main()
