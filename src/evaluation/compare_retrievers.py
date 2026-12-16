"""ЛБ-4, завдання 2-3: порівняння dense / BM25 / hybrid (RRF) на оцінювальному наборі ЛБ-3
та приклади видачі ретриверів.

Запуск:  python -m src.evaluation.compare_retrievers
Результати: results/lab-4/retrieval_metrics.json, results/lab-4/retriever_examples.txt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.config import PROJECT_ROOT, load_settings, resolve
from src.evaluation.recall_at_k import load_eval_set, metrics
from src.retrieval.hybrid import MODES, Retriever, rrf_fuse

OUT_DIR = PROJECT_ROOT / "results" / "lab-4"

# Приклади для звіту: перефразування, точні терміни, змішаний запит
EXAMPLE_QUERIES = [
    "Who was Alan Turing?",
    "Which simple card sorting algorithm swaps pairs of cards until everything is in order?",
    "When was Internet Explorer 1 first released?",
    "What is BSD and which systems are based on it?",
    "Why do some governments block the internet?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Порівняння ретриверів (ЛБ-4)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    retriever = Retriever(cfg)
    eval_set = load_eval_set(resolve(cfg["data"]["eval_set_path"]))
    relevant = [set(q["relevant_chunk_ids"]) for q in eval_set]
    depth = max(10, retriever.candidate_k)

    # 1) списки кандидатів кожного ретривера (глибина candidate_k) — один раз
    runs = {"dense": [], "bm25": []}
    times = {"dense": 0.0, "bm25": 0.0}
    retriever.bm25("warm up", 1)   # побудова BM25-індексу не входить у час запиту
    retriever.dense("warm up", 1)
    for q in eval_set:
        for m in runs:
            t0 = time.perf_counter()
            runs[m].append(retriever.search(q["query"], depth, m))
            times[m] += time.perf_counter() - t0

    rows = {}
    for m in ("dense", "bm25"):
        ranked = [[h["chunk_id"] for h in hs] for hs in runs[m]]
        rows[m] = {**metrics(ranked, relevant), "ms_per_query": round(1000 * times[m] / len(eval_set), 1)}
    # 2) RRF з різними k (k = 60 — типове значення з методички)
    rrf_rows = {}
    for k in (1, 10, 30, 60, 100):
        fused = [rrf_fuse({"dense": d, "bm25": b}, k=k) for d, b in zip(runs["dense"], runs["bm25"])]
        rrf_rows[f"rrf_k={k}"] = metrics([[h["chunk_id"] for h in hs] for hs in fused], relevant)
    rows["hybrid"] = {**rrf_rows[f"rrf_k={retriever.rrf_k}"],
                      "ms_per_query": round(1000 * (times["dense"] + times["bm25"]) / len(eval_set), 1)}

    # 3) по-запитні ранги першого релевантного чанка
    per_query = []
    for i, q in enumerate(eval_set):
        fused = rrf_fuse({"dense": runs["dense"][i], "bm25": runs["bm25"][i]}, k=retriever.rrf_k)
        row = {"query_id": q["query_id"], "query": q["query"]}
        for m, hs in (("dense", runs["dense"][i]), ("bm25", runs["bm25"][i]), ("hybrid", fused)):
            ids = [h["chunk_id"] for h in hs]
            row[m] = next((r for r, cid in enumerate(ids, start=1) if cid in relevant[i]), None)
        d5 = {h["chunk_id"] for h in runs["dense"][i][:5]}
        b5 = {h["chunk_id"] for h in runs["bm25"][i][:5]}
        row["overlap@5"] = len(d5 & b5)
        per_query.append(row)
    overlap = sum(r["overlap@5"] for r in per_query) / len(per_query)

    result = {"eval_set": str(cfg["data"]["eval_set_path"]), "queries": len(eval_set),
              "candidate_k": retriever.candidate_k, "rrf_k": retriever.rrf_k,
              "metrics": rows, "rrf_k_sweep": rrf_rows,
              "mean_overlap_dense_bm25@5": round(overlap, 2), "per_query_first_relevant_rank": per_query}
    (OUT_DIR / "retrieval_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    print(f"Оцінювальний набір: {len(eval_set)} запитів; candidate_k={retriever.candidate_k}, "
          f"rrf_k={retriever.rrf_k}\n")
    print(f"{'ретривер':<10}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR@10':>8}{'мс/запит':>10}")
    for m in MODES:
        r = rows[m]
        print(f"{m:<10}{r['recall@1']:>7.3f}{r['recall@5']:>7.3f}{r['recall@10']:>7.3f}"
              f"{r['mrr@10']:>8.3f}{r['ms_per_query']:>10.1f}")
    print("\nЧутливість RRF до k:")
    for name, r in rrf_rows.items():
        print(f"  {name:<10} R@1={r['recall@1']:.3f} R@5={r['recall@5']:.3f} MRR@10={r['mrr@10']:.3f}")
    print(f"\nСередній перетин top-5 dense і BM25: {overlap:.2f} з 5")
    print("\nРанг першого релевантного чанка (dense / bm25 / hybrid), де ретривери розходяться:")
    for r in per_query:
        if len({r['dense'], r['bm25'], r['hybrid']}) > 1:
            print(f"  {r['query_id']}: {r['dense']} / {r['bm25']} / {r['hybrid']}  {r['query'][:60]}")

    # 4) приклади видачі для звіту
    lines = []
    for q in EXAMPLE_QUERIES:
        lines.append(f"Запит: {q}")
        res = {m: retriever.search(q, 5, m) for m in MODES}
        for m in MODES:
            lines.append(f"  {m.upper()}:")
            for h in res[m]:
                extra = ("  ranks " + ", ".join(f"{a}={b}" for a, b in h["ranks"].items())) if "ranks" in h else ""
                lines.append(f"    {h['rank']}. {h['chunk_id']:<16} {h['title'][:32]:<33} "
                             f"score={h['score']}{extra}")
        lines.append("")
    (OUT_DIR / "retriever_examples.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nЗбережено: {OUT_DIR / 'retrieval_metrics.json'}, {OUT_DIR / 'retriever_examples.txt'}")


if __name__ == "__main__":
    main()
