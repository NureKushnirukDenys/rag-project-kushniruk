"""ЛБ-3, завдання 4: щільний пошук top-k чанків за запитом з командного рядка.

Запуск:  python -m src.retrieval.search "What is the Linux kernel?" [--k 5] [--json]
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import chromadb

from src.config import load_settings, resolve
from src.embeddings.encoder import encode_texts


def get_collection(cfg: dict[str, Any]):
    client = chromadb.PersistentClient(path=str(resolve(cfg["index"]["persist_dir"])))
    return client.get_collection(cfg["index"]["collection"])


def dense_search(query: str, k: int, cfg: dict[str, Any], collection=None) -> list[dict[str, Any]]:
    "Кодує запит тією самою моделлю і повертає top-k чанків з оцінкою подібності."
    emb = cfg["embeddings"]
    collection = collection or get_collection(cfg)
    qvec = encode_texts(
        [query], emb["model_name"], normalize=bool(emb.get("normalize", True)),
        device=emb.get("device", "cpu"),
    )
    res = collection.query(
        query_embeddings=qvec, n_results=k, include=["documents", "metadatas", "distances"]
    )
    space = cfg["index"].get("space", "cosine")
    hits = []
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        # Chroma повертає відстань; для cosine подібність = 1 - відстань
        score = 1.0 - dist if space in ("cosine", "ip") else -dist
        hits.append({"rank": rank, "chunk_id": cid, "score": round(float(score), 4),
                     "distance": round(float(dist), 4), **meta, "text": doc})
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Пошук top-k чанків (ЛБ-3)")
    parser.add_argument("query", help="Запит природною мовою (англійською)")
    parser.add_argument("--k", type=int, default=None, help="Кількість результатів (типово 5)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--json", action="store_true", help="Вивести результат у форматі JSON")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    k = args.k or int(cfg.get("retrieval", {}).get("top_k", 5))
    hits = dense_search(args.query, k, cfg)

    if args.json:
        print(json.dumps({"query": args.query, "results": hits}, ensure_ascii=False, indent=2))
        return
    print(f"Запит: {args.query}\n")
    print(f"{'#':<3}{'score':<8}{'chunk_id':<20}title")
    print("-" * 70)
    for h in hits:
        print(f"{h['rank']:<3}{h['score']:<8.4f}{h['chunk_id']:<20}{h['title']}")
        print(f"   {h['text'][:160]}...")


if __name__ == "__main__":
    main()
