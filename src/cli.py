"""ЛБ-4, завдання 6: єдиний CLI-скрипт RAG-системи SimpleWiki RAG Assistant.

Приклади:
  python -m src.cli "Who was Alan Turing?"
  python -m src.cli "Who was Alan Turing?" --mode bm25 --k 5
  python -m src.cli "Who was Alan Turing?" --json-out results/lab-4/answer.json
  python -m src.cli "Who was Alan Turing?" --json            # JSON у консоль
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from src.config import load_settings
from src.generation.llm import OllamaUnavailable
from src.pipeline.rag import RAGPipeline
from src.retrieval.hybrid import MODES

STATUS_UA = {"answered": "відповідь з цитатами", "refused": "відмова (недостатньо контексту)",
             "uncertain": "невпевнена відповідь (контракт порушено)"}


def print_result(r: dict) -> None:
    line = "=" * 78
    print(line)
    print(f"Запит:   {r['query']}")
    print(f"Пошук:   {r['mode']}   |   модель: {r['model']}")
    print(line)
    print("Знайдені чанки (контекст промпта):")
    for c in r["retrieved"]:
        ranks = ""
        if "ranks" in c:
            ranks = "  ranks: " + ", ".join(f"{k}={v}" for k, v in c["ranks"].items())
        print(f"  [{c['n']}] {c['chunk_id']:<18} {c['title'][:34]:<35}{ranks}")
    print("-" * 78)
    print("Відповідь:")
    print(textwrap.fill(r["answer"], width=78, initial_indent="  ", subsequent_indent="  "))
    print("-" * 78)
    print(f"Статус:  {STATUS_UA[r['status']]}")
    if r["citations"]:
        print("Джерела:")
        for c in r["citations"]:
            print(f"  [{c['n']}] {c['chunk_id']} - {c['title']} ({c['url']})")
    cc = r["contract"]
    print(f"Контракт: {'OK' if cc['valid'] else 'ПОРУШЕНО'}; спроб: {cc['attempts']}"
          + (f"; помилки: {'; '.join(cc['errors'])}" if cc["errors"] else ""))
    if r.get("note"):
        print(f"Увага:   {r['note']}")
    t = r["timings"]
    print(f"Час:     пошук {t['retrieval_s']} с, генерація {t['generation_s']} с")
    print(line)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # кирилиця у консолі Windows
    parser = argparse.ArgumentParser(description="SimpleWiki RAG Assistant (ЛБ-4)")
    parser.add_argument("query", help="Запитання англійською мовою")
    parser.add_argument("--mode", choices=MODES, default=None, help="Режим пошуку (типово hybrid)")
    parser.add_argument("--k", type=int, default=None, help="Скільки чанків шукати (типово 5)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--json", action="store_true", help="Вивести результат у консоль як JSON")
    parser.add_argument("--json-out", default=None, help="Зберегти результат у JSON-файл")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    try:
        rag = RAGPipeline(cfg)
    except OllamaUnavailable as e:
        print(f"Помилка: {e}", file=sys.stderr)
        sys.exit(2)
    result = rag.answer(args.query, mode=args.mode, k=args.k)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result(result)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Результат збережено: {out}")


if __name__ == "__main__":
    main()
