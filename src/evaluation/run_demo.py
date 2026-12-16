"""ЛБ-4, завдання 6: демонстрація end-to-end RAG на 7 запитах (5 у межах корпусу, 2 поза ним).

Запуск:  python -m src.evaluation.run_demo
Результати: results/lab-4/demo_answers.json, results/lab-4/demo_answers.txt
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys

from src.cli import print_result
from src.config import PROJECT_ROOT, load_settings
from src.pipeline.rag import RAGPipeline

OUT_DIR = PROJECT_ROOT / "results" / "lab-4"

DEMO_QUERIES = [
    ("in-corpus", "Who was Alan Turing and how did he help win World War II?"),
    ("in-corpus", "Who started the Linux kernel and when?"),
    ("in-corpus", "What are the four main actions a computer performs?"),
    ("in-corpus", "What is the difference between high-level and low-level programming languages?"),
    ("in-corpus", "Which simple card sorting algorithm swaps pairs of cards until everything is in order?"),
    ("out-of-corpus", "What is a hash table and why is it used in computer science?"),
    ("out-of-corpus", "Who won the 2022 FIFA World Cup?"),
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Демонстрація RAG на 7 запитах (ЛБ-4)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--mode", default=None)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rag = RAGPipeline(cfg)
    results, text = [], io.StringIO()
    for kind, q in DEMO_QUERIES:
        r = rag.answer(q, mode=args.mode)
        r["kind"] = kind
        results.append(r)
        with contextlib.redirect_stdout(text):
            print_result(r)
            print()
        print_result(r)
    summary = {
        "queries": len(results),
        "answered": sum(r["status"] == "answered" for r in results),
        "refused": sum(r["status"] == "refused" for r in results),
        "uncertain": sum(r["status"] == "uncertain" for r in results),
        "contract_valid": sum(r["contract"]["valid"] for r in results),
        "retries_used": sum(r["contract"]["attempts"] > 1 for r in results),
        "correct_refusals_out_of_corpus": sum(r["status"] == "refused" for r in results
                                              if r["kind"] == "out-of-corpus"),
        "mean_generation_s": round(sum(r["timings"]["generation_s"] for r in results) / len(results), 2),
    }
    (OUT_DIR / "demo_answers.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "demo_answers.txt").write_text(text.getvalue(), encoding="utf-8")
    print("Підсумок:", json.dumps(summary, ensure_ascii=False))
    print(f"Збережено: {OUT_DIR / 'demo_answers.json'}, {OUT_DIR / 'demo_answers.txt'}")


if __name__ == "__main__":
    main()
