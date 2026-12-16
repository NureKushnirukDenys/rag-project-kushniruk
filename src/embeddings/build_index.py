"""ЛБ-3, завдання 2-3: кодування чанків корпусу та побудова векторного індексу Chroma.

Запуск:  python -m src.embeddings.build_index [--config config/settings.yaml] [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from src.config import load_settings, resolve
from src.embeddings.encoder import encode_texts, get_model


def load_chunks(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    "Метадані з ЛБ-2, що зберігаються разом із вектором (лише скалярні значення)."
    meta = chunk.get("metadata") or {}
    return {
        "doc_id": str(chunk["doc_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "title": meta.get("title", ""),
        "url": meta.get("url", ""),
    }


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**2


def hnsw_config(index_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "hnsw": {
            "space": index_cfg.get("space", "cosine"),
            "max_neighbors": int(index_cfg.get("max_neighbors", 16)),
            "ef_construction": int(index_cfg.get("ef_construction", 100)),
            "ef_search": int(index_cfg.get("ef_search", 100)),
        }
    }


def build_collection(
    client: chromadb.api.ClientAPI,
    name: str,
    index_cfg: dict[str, Any],
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
    add_batch: int = 1000,
):
    "Створює (заново) колекцію і додає вектори разом з текстом та метаданими."
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(
        name=name, configuration=hnsw_config(index_cfg), embedding_function=None
    )
    for start in range(0, len(chunks), add_batch):
        part = chunks[start : start + add_batch]
        collection.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=vectors[start : start + add_batch],
            documents=[c["text"] for c in part],
            metadatas=[chunk_metadata(c) for c in part],
        )
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(description="Побудова векторного індексу (ЛБ-3)")
    parser.add_argument("--config", default=None, help="Шлях до YAML-налаштувань")
    parser.add_argument("--rebuild", action="store_true", help="Перекодувати чанки, ігноруючи кеш")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    emb_cfg, idx_cfg = cfg["embeddings"], cfg["index"]
    chunks = load_chunks(resolve(cfg["data"]["chunks_path"]))
    persist_dir = resolve(idx_cfg["persist_dir"])
    persist_dir.mkdir(parents=True, exist_ok=True)
    cache_path = persist_dir.parent / "embeddings.npy"
    ids_path = persist_dir.parent / "embeddings_ids.json"

    ids = [c["chunk_id"] for c in chunks]
    if not args.rebuild and cache_path.exists() and ids_path.exists() \
            and json.loads(ids_path.read_text(encoding="utf-8")) == ids:
        vectors = np.load(cache_path)
        encode_time = 0.0
        print(f"Використано кеш ембедингів: {cache_path}")
    else:
        t0 = time.perf_counter()
        vectors = encode_texts(
            [c["text"] for c in chunks],
            emb_cfg["model_name"],
            batch_size=int(emb_cfg.get("batch_size", 64)),
            normalize=bool(emb_cfg.get("normalize", True)),
            device=emb_cfg.get("device", "cpu"),
            show_progress=True,
        )
        encode_time = time.perf_counter() - t0
        np.save(cache_path, vectors)
        ids_path.write_text(json.dumps(ids), encoding="utf-8")

    t0 = time.perf_counter()
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = build_collection(client, idx_cfg["collection"], idx_cfg, chunks, vectors)
    index_time = time.perf_counter() - t0

    model = get_model(emb_cfg["model_name"], emb_cfg.get("device", "cpu"))
    stats = {
        "model": emb_cfg["model_name"],
        "max_seq_length": model.max_seq_length,
        "vectors": collection.count(),
        "dimension": int(vectors.shape[1]),
        "space": idx_cfg.get("space", "cosine"),
        "hnsw": hnsw_config(idx_cfg)["hnsw"],
        "encode_seconds": round(encode_time, 1),
        "index_seconds": round(index_time, 1),
        "chroma_dir_mb": round(dir_size_mb(persist_dir), 2),
        "embeddings_npy_mb": round(cache_path.stat().st_size / 1024**2, 2),
    }
    stats_path = persist_dir.parent / "index_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Статистику збережено: {stats_path}")


if __name__ == "__main__":
    main()
