"""ЛБ-5, завдання 4: метаморфні тести (Chen et al., 1998; Murphy et al., 2008).

Метаморфне відношення: перефразування запиту (вхід q -> q') не повинне змінювати результат.
  MR-1  інваріантність Recall@5 ретривера до перефразування (dense / BM25 / hybrid);
  MR-2  перетин множин знайдених top-5 чанків (Jaccard) між запитом і перефразуванням;
  MR-3  перетин множин цитованих чанків у відповідях RAG (Jaccard) + збіг статусу і ключового факту.
Набір: tests/paraphrases.jsonl (12 запитів золотого набору x 2 перефразування = 24 пари).

Запуск:  python -m src.evaluation.metamorphic            (MR-3 викликає модель: ~36 відповідей)
         python -m src.evaluation.metamorphic --no-llm   (лише MR-1 і MR-2, кілька секунд -> metamorphic_retrieval.*)
Результати: results/lab-5/metamorphic.json, results/lab-5/metamorphic.txt
"""
from __future__ import annotations

import argparse
from statistics import mean

from src.config import load_settings
from src.evaluation.lab5_common import (GOLD_PATH, Tee, cited_ids, hit_at_k, jaccard, keyword_match, load_jsonl,
                                        save, short, utf8_stdout)
from src.pipeline.rag import RAGPipeline
from src.retrieval.hybrid import MODES

PARA_PATH = "tests/paraphrases.jsonl"


def main() -> None:
    utf8_stdout()
    parser = argparse.ArgumentParser(description="Метаморфні тести: перефразування (ЛБ-5)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-llm", action="store_true", help="Без генерації (лише MR-1, MR-2)")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    gold = {g["query_id"]: g for g in load_jsonl(GOLD_PATH)}
    items = load_jsonl(PARA_PATH)
    rag = RAGPipeline(cfg, check_llm=not args.no_llm)
    out = Tee()
    res = {"n_queries": len(items), "n_pairs": sum(len(i["paraphrases"]) for i in items)}

    # MR-1, MR-2: лише ретривер
    out("MR-1  Інваріантність Recall@5 до перефразування")
    out(f"{'режим':<8}{'R@5 оригінал':<14}{'R@5 перефраз.':<15}{'збіг hit@5':<12}{'Jaccard top-5 (MR-2)'}")
    mr1 = {}
    for mode in MODES:
        orig_hits, para_hits, agree, jac = [], [], [], []
        for it in items:
            g = gold[it["query_id"]]
            top_o = [h["chunk_id"] for h in rag.retriever.search(g["query"], 5, mode)]
            ho = hit_at_k(top_o, g["relevant_chunk_ids"])
            orig_hits.append(ho)
            for p in it["paraphrases"]:
                top_p = [h["chunk_id"] for h in rag.retriever.search(p, 5, mode)]
                hp = hit_at_k(top_p, g["relevant_chunk_ids"])
                para_hits.append(hp)
                agree.append(ho == hp)
                jac.append(jaccard(top_o, top_p))
        mr1[mode] = {"recall@5_original": round(mean(orig_hits), 4), "recall@5_paraphrased": round(mean(para_hits), 4),
                     "hit_agreement": round(mean(agree), 4), "top5_jaccard_mean": round(mean(jac), 4),
                     "top5_jaccard_min": round(min(jac), 4)}
        m = mr1[mode]
        out(f"{mode:<8}{m['recall@5_original']:<14.3f}{m['recall@5_paraphrased']:<15.3f}{m['hit_agreement']:<12.3f}"
            f"{m['top5_jaccard_mean']:.3f} (мін. {m['top5_jaccard_min']:.3f})")
    res["mr1_mr2_retrieval"] = mr1

    if not args.no_llm:
        out("")
        out("MR-3  Перетин цитованих чанків у відповідях RAG (hybrid)")
        pairs = []
        for it in items:
            g = gold[it["query_id"]]
            a = rag.answer(g["query"])
            for p in it["paraphrases"]:
                b = rag.answer(p)
                row = {"query_id": g["query_id"], "original": g["query"], "paraphrase": p,
                       "status": [a["status"], b["status"]],
                       "citations": [cited_ids(a), cited_ids(b)],
                       "citation_jaccard": round(jaccard(cited_ids(a), cited_ids(b)), 3),
                       "context_jaccard": round(jaccard([c["chunk_id"] for c in a["retrieved"]],
                                                        [c["chunk_id"] for c in b["retrieved"]]), 3),
                       "same_status": a["status"] == b["status"],
                       "facts": [keyword_match(a["answer"], g["must_include"]) and a["status"] == "answered",
                                 keyword_match(b["answer"], g["must_include"]) and b["status"] == "answered"],
                       "answers": [a["answer"], b["answer"]]}
                row["same_facts"] = row["facts"][0] == row["facts"][1]
                pairs.append(row)
                out(f"{g['query_id']}  J={row['citation_jaccard']:.2f}  статус {a['status']}/{b['status']}  "
                    f"факт {'+' if row['facts'][0] else 'x'}/{'+' if row['facts'][1] else 'x'}  {short(p, 60)}")
        both_answered = [p for p in pairs if p["status"] == ["answered", "answered"]]
        res["mr3_generation"] = {
            "citation_jaccard_mean": round(mean(p["citation_jaccard"] for p in pairs), 4),
            "citation_jaccard_mean_both_answered": round(mean(p["citation_jaccard"] for p in both_answered), 4)
            if both_answered else None,
            "citation_identical_share": round(mean(p["citation_jaccard"] == 1.0 for p in pairs), 4),
            "context_jaccard_mean": round(mean(p["context_jaccard"] for p in pairs), 4),
            "same_status_share": round(mean(p["same_status"] for p in pairs), 4),
            "same_facts_share": round(mean(p["same_facts"] for p in pairs), 4),
            "facts_ok_original": round(mean(p["facts"][0] for p in pairs), 4),
            "facts_ok_paraphrase": round(mean(p["facts"][1] for p in pairs), 4),
            "pairs": pairs,
        }
        m = res["mr3_generation"]
        out("")
        out(f"ПІДСУМОК MR-3: середній Jaccard цитат = {m['citation_jaccard_mean']:.3f} "
            f"(обидві відповіді: {m['citation_jaccard_mean_both_answered']}); ідентичні цитати у "
            f"{m['citation_identical_share']:.0%} пар; однаковий статус у {m['same_status_share']:.0%}; "
            f"однаковий ключовий факт у {m['same_facts_share']:.0%}; Jaccard контексту = {m['context_jaccard_mean']:.3f}")
    # прогін без моделі не перезаписує повні результати
    name = "metamorphic_retrieval" if args.no_llm else "metamorphic"
    save(name, res, out.text)
    print(f"Збережено: results/lab-5/{name}.json і {name}.txt")


if __name__ == "__main__":
    main()
