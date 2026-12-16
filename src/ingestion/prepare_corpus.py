from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset


def clean_text(raw_text: str) -> str:
    "Нормалізує кодування у UTF-8, прибирає базові HTML-теги та зайві пробіли."
    utf8_text = raw_text.encode("utf-8", errors="replace").decode("utf-8")
    normalized = unicodedata.normalize("NFC", utf8_text)
    no_html = re.sub(r"<[^>]+>", " ", normalized)
    return re.sub(r"\s+", " ", no_html).strip()


def filter_documents(docs: list[dict[str, Any]], min_chars: int = 100) -> list[dict[str, Any]]:
    "Очищає текст та відфільтровує документи коротші за min_chars символів."
    cleaned_docs: list[dict[str, Any]] = []
    for doc in docs:
        cleaned = clean_text(doc.get("text", ""))
        if len(cleaned) >= min_chars:
            cleaned_docs.append({
                **doc,
                "text": cleaned,
            })
    return cleaned_docs


def chunk_text_words(
    doc_id: str,
    text: str,
    chunk_size: int = 250,
    overlap_ratio: float = 0.15,
    extra_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    " Розбиває текст на чанки фіксованого розміру (за словами як наближенням токенів) з перекриттям 10-20% та додає doc_id, chunk_index і стабільний chunk_id. "
    if not (200 <= chunk_size <= 500):
        raise ValueError("chunk_size має бути в межах 200-500 токенів/слів")
    if not (0.10 <= overlap_ratio <= 0.20):
        raise ValueError("overlap_ratio має бути в межах 0.10-0.20")

    words = text.split()
    overlap = max(1, int(round(chunk_size * overlap_ratio)))
    step = max(1, chunk_size - overlap)

    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    for start in range(0, len(words), step):
        part = words[start : start + chunk_size]
        if not part:
            break
        chunk_id = f"{doc_id}_chunk_{chunk_index:04d}"
        record: dict[str, Any] = {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "text": " ".join(part),
        }
        if extra_metadata:
            record["metadata"] = extra_metadata
        chunks.append(record)
        if start + chunk_size >= len(words):
            break
        chunk_index += 1
    return chunks


def load_wikipedia_subset(
    max_docs: int = 2000,
    dataset_name: str = "wikimedia/wikipedia",
    config_name: str = "20231101.simple",
    split: str = "train",
) -> list[dict[str, Any]]:
    "Завантажує підмножину документів (500-10000) з Hugging Face."
    if not (500 <= max_docs <= 10000):
        raise ValueError("max_docs має бути в межах від 500 до 10000 документів")

    stream = load_dataset(dataset_name, config_name, split=split, streaming=True)
    docs: list[dict[str, Any]] = []
    for idx, row in enumerate(stream):
        if len(docs) >= max_docs:
            break
        doc_id = str(row.get("id") or row.get("title") or f"doc_{idx}")
        docs.append({
            "doc_id": doc_id,
            "title": row.get("title", ""),
            "text": row.get("text", ""),
            "url": row.get("url", ""),
        })
    return docs


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    "Зберігає список словників у форматі JSONL (один JSON-об'єкт на рядок)."
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compute_top_words(chunks: list[dict[str, Any]], top_n: int = 20) -> list[tuple[str, int]]:
    "Обчислює топ-N найчастотніших слів у чанках."
    counter: Counter[str] = Counter()
    for ch in chunks:
        for token in re.findall(r"[A-Za-z0-9_'-]+", ch["text"].lower()):
            counter[token] += 1
    return counter.most_common(top_n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Підготовка корпусу для ЛР-2")
    parser.add_argument("--max-docs", type=int, default=2000, help="Кількість документів (500-10000)")
    parser.add_argument("--min-chars", type=int, default=100, help="Мінімальна довжина після очищення")
    parser.add_argument("--chunk-size", type=int, default=250, help="Розмір чанка у словах (200-500)")
    parser.add_argument("--overlap-ratio", type=float, default=0.15, help="Перекриття (0.10-0.20)")
    parser.add_argument("--output", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--sample-count", type=int, default=10, help="Кількість документів для ручної перевірки")
    args = parser.parse_args()

    raw_docs = load_wikipedia_subset(max_docs=args.max_docs)
    cleaned_docs = filter_documents(raw_docs, min_chars=args.min_chars)

    all_chunks: list[dict[str, Any]] = []
    for doc in cleaned_docs:
        doc_chunks = chunk_text_words(
            doc_id=doc["doc_id"],
            text=doc["text"],
            chunk_size=args.chunk_size,
            overlap_ratio=args.overlap_ratio,
            extra_metadata={"title": doc.get("title", ""), "url": doc.get("url", "")},
        )
        all_chunks.extend(doc_chunks)

    save_jsonl(all_chunks, args.output)

    avg_words = (
        sum(len(ch["text"].split()) for ch in all_chunks) / len(all_chunks)
        if all_chunks
        else 0.0
    )
    top_words = compute_top_words(all_chunks, top_n=20)

    print(f"Документів до очищення: {len(raw_docs)}")
    print(f"Документів після очищення: {len(cleaned_docs)}")
    print(f"Усього чанків: {len(all_chunks)}")
    print(f"Середній розмір чанка (слів): {avg_words:.2f}")
    print("Топ-20 слів:", top_words)

    sample_n = min(args.sample_count, len(cleaned_docs))
    if sample_n > 0:
        print(f"\n--- Ручна перевірка ({sample_n} випадкових документів) ---")
        for idx, doc in enumerate(random.sample(cleaned_docs, sample_n), start=1):
            preview = doc["text"][:300].replace("\n", " ")
            print(f"{idx}. [{doc['doc_id']}] {doc.get('title', '')}: {preview}...")


if __name__ == "__main__":
    main()