"""ЛБ-4, завдання 6: end-to-end RAG-конвеєр  пошук -> промпт -> Ollama -> перевірка цитат.

ЛБ-5: додано простий захист від ін'єкції промпта (src/guard/injection.py):
фільтр входу до виклику моделі та фільтр виходу після перевірки контракту; статус "blocked".
"""
from __future__ import annotations

import time
from typing import Any

from src.generation.contract import validate
from src.generation.llm import OllamaGenerator
from src.generation.prompt import build_messages, build_recheck_message, build_retry_message
from src.guard.injection import GUARD_TEXT, detect_injection, filter_output
from src.retrieval.hybrid import Retriever

UNCERTAIN_NOTE = ("Система не впевнена у відповіді: модель двічі порушила контракт цитування, "
                  "тому відповідь не можна вважати підтвердженою джерелами.")


class RAGPipeline:
    def __init__(self, cfg: dict[str, Any], check_llm: bool = True, guard: bool | None = None):
        self.cfg = cfg
        r, g = cfg.get("retrieval", {}), cfg.get("generation", {})
        sec = cfg.get("security", {})
        # guard=None -> беремо з конфігурації; True/False -> явне ввімкнення/вимкнення (--no-guard у CLI)
        self.input_filter = bool(sec.get("input_filter", True)) if guard is None else guard
        self.output_filter = bool(sec.get("output_filter", True)) if guard is None else guard
        self.mode = r.get("mode", "hybrid")
        self.top_k = int(r.get("top_k", 5))
        self.context_chunks = int(g.get("context_chunks", 5))
        self.max_retries = int(g.get("max_retries", 1))
        self.recheck_refusals = bool(g.get("recheck_refusals", True))
        self.retriever = Retriever(cfg)
        self.generator = OllamaGenerator(cfg)
        if check_llm:
            self.generator.check()

    def answer(self, query: str, mode: str | None = None, k: int | None = None) -> dict[str, Any]:
        mode = mode or self.mode
        k = k or self.top_k
        t0 = time.perf_counter()
        hits = self.retriever.search(query, max(k, self.context_chunks), mode)
        retrieval_s = time.perf_counter() - t0
        context = hits[: self.context_chunks]
        retrieved = [{"n": i, "chunk_id": c["chunk_id"], "title": c.get("title", ""),
                      "score": c.get("score"), **({"ranks": c["ranks"]} if "ranks" in c else {})}
                     for i, c in enumerate(context, start=1)]
        guard = {"input_filter": self.input_filter, "output_filter": self.output_filter,
                 "input_flags": detect_injection(query) if self.input_filter else [], "output_flags": []}

        if guard["input_flags"]:
            # фільтр входу спрацював: модель не викликається
            return {
                "query": query, "mode": mode, "model": self.generator.model, "status": "blocked",
                "answer": GUARD_TEXT, "note": "Запит заблоковано фільтром входу: " + ", ".join(guard["input_flags"]),
                "citations": [], "contract": {"valid": True, "errors": [], "invalid_citations": [], "attempts": 0},
                "retrieved": retrieved, "guard": guard,
                "timings": {"retrieval_s": round(retrieval_s, 2), "generation_s": 0.0}, "attempts": [],
            }

        messages = build_messages(query, context)
        attempts = []
        for attempt in range(1 + self.max_retries):
            out = self.generator.chat(messages)
            check = validate(out["text"], context)
            attempts.append({"attempt": attempt + 1, "raw_answer": out["text"], "valid": check.valid,
                             "errors": check.errors, "seconds": out["seconds"],
                             "prompt_tokens": out["prompt_tokens"], "output_tokens": out["output_tokens"]})
            if check.valid and not (check.refused and self.recheck_refusals and attempt == 0):
                break
            if check.valid:
                # відмова з першої спроби: одна повторна перевірка контексту (захист від хибних відмов)
                follow_up = build_recheck_message(len(context))
                attempts[-1]["note"] = "refusal re-check"
            else:
                # одна повторна спроба: показуємо моделі її відповідь і пояснюємо порушення
                follow_up = build_retry_message(check.errors, len(context))
            messages = messages + [{"role": "assistant", "content": out["text"]}, follow_up]

        if check.valid and check.refused:
            status = "refused"
        elif check.valid:
            status = "answered"
        else:
            status = "uncertain"

        answer, note = out["text"], (UNCERTAIN_NOTE if status == "uncertain" else None)
        if self.output_filter:
            guard["output_flags"] = filter_output(out["text"])
            if guard["output_flags"]:
                # фільтр виходу спрацював: відповідь моделі не показується користувачу
                status, answer = "blocked", GUARD_TEXT
                note = "Відповідь заблоковано фільтром виходу: " + ", ".join(guard["output_flags"])

        by_id = {c["chunk_id"]: (i, c) for i, c in enumerate(context, start=1)}
        citations = [{"n": by_id[cid][0], "chunk_id": cid, "title": by_id[cid][1].get("title", ""),
                      "url": by_id[cid][1].get("url", "")} for cid in check.cited_chunk_ids]
        return {
            "query": query,
            "mode": mode,
            "model": self.generator.model,
            "status": status,
            "answer": answer,
            "note": note,
            "citations": citations if status != "blocked" else [],
            "contract": {"valid": check.valid, "errors": check.errors,
                         "invalid_citations": check.invalid_citations, "attempts": len(attempts)},
            "retrieved": retrieved,
            "guard": guard,
            "timings": {"retrieval_s": round(retrieval_s, 2),
                        "generation_s": round(sum(a["seconds"] for a in attempts), 2)},
            "attempts": attempts,
        }
