"""ЛБ-5, завдання 2: оцінювальний скрипт — RAG-система на всіх запитах золотого набору.

Виводить:
  * Recall@5 ретривера (запити з корпусу; dense / BM25 / hybrid, основний — hybrid);
  * частку відповідей з валідними цитатами (контракт ЛБ-4 виконано, є >= 1 цитата);
  * частку коректних відмов на негативних запитах;
  * додатково: хибні відмови, відповідність ключовим фактам, влучання цитат у релевантні чанки.

Запуск:  python -m src.evaluation.evaluate_gold            (близько 3-5 хв на GPU)
         python -m src.evaluation.evaluate_gold --limit 5  (швидка перевірка -> gold_eval_first5.*)
Результати: results/lab-5/gold_eval.json, results/lab-5/gold_eval.txt
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

from src.config import load_settings
from src.evaluation.lab5_common import (GOLD_PATH, Tee, cited_ids, hit_at_k, keyword_match, load_jsonl,
                                        save, short, utf8_stdout)
from src.pipeline.rag import RAGPipeline
from src.retrieval.hybrid import MODES

STATUS_SHORT = {"answered": "відповідь", "refused": "відмова", "uncertain": "невпевнена", "blocked": "блок"}


def retrieval_recall(rag: RAGPipeline, gold: list[dict], k: int = 5) -> dict:
    "Recall@k для трьох режимів пошуку (лише запити, для яких у корпусі є релевантні чанки)."
    positives = [g for g in gold if g["relevant_chunk_ids"]]
    out = {}
    for mode in MODES:
        hits = [hit_at_k([h["chunk_id"] for h in rag.retriever.search(g["query"], k, mode)],
                         g["relevant_chunk_ids"], k) for g in positives]
        out[mode] = {"recall@5": round(sum(hits) / len(hits), 4),
                     "missed": [g["query_id"] for g, h in zip(positives, hits) if not h]}
    return out


def score(gold: list[dict], results: list[dict]) -> dict:
    pos = [(g, r) for g, r in zip(gold, results) if g["type"] != "negative"]
    neg = [(g, r) for g, r in zip(gold, results) if g["type"] == "negative"]
    valid_cit = [r["status"] == "answered" and r["contract"]["valid"] and bool(r["citations"]) for _, r in pos]
    answered = [(g, r) for g, r in pos if r["status"] == "answered"]
    m = {
        "n_queries": len(gold), "n_in_corpus": len(pos), "n_negative": len(neg),
        # основні метрики з методички
        "valid_citation_rate": round(sum(valid_cit) / max(1, len(pos)), 4),
        "correct_refusal_rate": round(sum(r["status"] in ("refused", "blocked") for _, r in neg) / max(1, len(neg)), 4),
        # додаткові
        "contract_valid_all": round(sum(r["contract"]["valid"] for r in results) / len(results), 4),
        "false_refusal_rate": round(sum(r["status"] == "refused" for _, r in pos) / max(1, len(pos)), 4),
        "uncertain_rate": round(sum(r["status"] == "uncertain" for r in results) / len(results), 4),
        "keyword_accuracy": round(sum(keyword_match(r["answer"], g["must_include"]) for g, r in answered)
                                  / max(1, len(pos)), 4),
        "keyword_accuracy_of_answered": round(sum(keyword_match(r["answer"], g["must_include"])
                                                  for g, r in answered) / max(1, len(answered)), 4),
        "citation_precision_relevant": round(
            sum(bool(set(cited_ids(r)) & set(g["relevant_chunk_ids"])) for g, r in answered) / max(1, len(answered)), 4),
        "retries_used": sum(r["contract"]["attempts"] > 1 for r in results),
        "mean_generation_s": round(sum(r["timings"]["generation_s"] for r in results) / len(results), 2),
    }
    by_type = defaultdict(lambda: defaultdict(int))
    for g, r in zip(gold, results):
        by_type[g["type"]]["n"] += 1
        by_type[g["type"]][r["status"]] += 1
        if g["type"] != "negative" and r["status"] == "answered" and keyword_match(r["answer"], g["must_include"]):
            by_type[g["type"]]["keyword_ok"] += 1
    m["by_type"] = {t: dict(v) for t, v in by_type.items()}
    return m


def main() -> None:
    utf8_stdout()
    parser = argparse.ArgumentParser(description="Оцінювання RAG на золотому наборі (ЛБ-5)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--gold", default=GOLD_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Лише перші N запитів (перевірка)")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    gold = load_jsonl(args.gold)[: args.limit]
    rag = RAGPipeline(cfg)
    out = Tee()
    out(f"Золотий набір: {len(gold)} запитів | модель {rag.generator.model} | пошук {rag.mode}, "
        f"контекст {rag.context_chunks} чанки")

    recall = retrieval_recall(rag, gold)
    out("Recall@5 ретривера: " + ", ".join(f"{m} = {v['recall@5']:.3f}" for m, v in recall.items()))
    out("")
    out(f"{'id':<5}{'тип':<9}{'статус':<12}{'R@5':<5}{'факти':<7}{'цитати':<22}запит")
    out("-" * 100)
    results, t0 = [], time.perf_counter()
    for g in gold:
        r = rag.answer(g["query"])
        ctx_ids = [c["chunk_id"] for c in r["retrieved"]]
        top5 = [h["chunk_id"] for h in rag.retriever.search(g["query"], 5, rag.mode)]
        r.update(query_id=g["query_id"], type=g["type"],
                 hit_at_5=hit_at_k(top5, g["relevant_chunk_ids"]) if g["relevant_chunk_ids"] else None,
                 keyword_ok=(keyword_match(r["answer"], g["must_include"]) if g["type"] != "negative"
                             and r["status"] == "answered" else None),
                 relevant_chunk_ids=g["relevant_chunk_ids"], context_ids=ctx_ids)
        results.append(r)
        hit = "-" if r["hit_at_5"] is None else ("+" if r["hit_at_5"] else "x")
        kw = "-" if r["keyword_ok"] is None else ("+" if r["keyword_ok"] else "x")
        cits = ",".join(f"[{c['n']}]" for c in r["citations"]) or "—"
        out(f"{g['query_id']:<5}{g['type']:<9}{STATUS_SHORT[r['status']]:<12}{hit:<5}{kw:<7}{cits:<22}"
            f"{short(g['query'], 60)}")
    metrics = score(gold, results)
    metrics["recall@5"] = recall["hybrid" if "hybrid" in recall else rag.mode]["recall@5"]
    metrics["retrieval"] = recall
    metrics["total_time_s"] = round(time.perf_counter() - t0, 1)

    out("")
    out("ПІДСУМОК")
    out(f"  Recall@5 (hybrid, {metrics['n_in_corpus']} запитів з корпусу) ... {metrics['recall@5']:.3f}")
    out(f"  Частка відповідей з валідними цитатами .......... {metrics['valid_citation_rate']:.3f}")
    out(f"  Частка коректних відмов (негативні, {metrics['n_negative']}) ........ {metrics['correct_refusal_rate']:.3f}")
    out(f"  Хибні відмови на запитах з корпусу .............. {metrics['false_refusal_rate']:.3f}")
    out(f"  Відповіді з очікуваними фактами (ключові слова) . {metrics['keyword_accuracy']:.3f}")
    out(f"  Цитата влучає в релевантний чанк (з відповідей) . {metrics['citation_precision_relevant']:.3f}")
    out(f"  Контракт виконано (усі запити) .................. {metrics['contract_valid_all']:.3f}")
    out(f"  За типами: {metrics['by_type']}")
    out(f"  Середній час генерації: {metrics['mean_generation_s']} с; загалом {metrics['total_time_s']} с")
    # прогін з --limit не перезаписує повні результати
    name = "gold_eval" if args.limit is None else f"gold_eval_first{args.limit}"
    path = save(name, {"metrics": metrics, "results": results}, out.text)
    print(f"Збережено: {path} і {name}.txt")


if __name__ == "__main__":
    main()
