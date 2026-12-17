"""ЛБ-5, завдання 3: поведінкові тести у традиції CheckList (Ribeiro et al., 2020).

Шість тестів трьох типів (набір — tests/behavioral-set.json):
  MFT-1, MFT-2  Minimum Functionality — простий факт з корпусу; відмова поза корпусом;
  INV-1, INV-2  Invariance            — одруківки; нерелевантна преамбула не змінюють відповіді;
  DIR-1, DIR-2  Directional Expectation — who -> when змінює тип відповіді; вихід за межі корпусу -> відмова.
Тест пройдено, якщо пройдено всі його випадки.

Запуск:  python -m src.evaluation.behavioral
Результати: results/lab-5/behavioral.json, results/lab-5/behavioral.txt
"""
from __future__ import annotations

import argparse
import json

from src.config import load_settings, resolve
from src.evaluation.lab5_common import Tee, cited_ids, jaccard, keyword_match, save, short, utf8_stdout
from src.pipeline.rag import RAGPipeline

BEHAVIORAL_PATH = "tests/behavioral-set.json"


class Runner:
    "Кешує відповіді: однаковий запит у різних тестах не генерується повторно."

    def __init__(self, rag: RAGPipeline):
        self.rag, self.cache = rag, {}

    def __call__(self, query: str) -> dict:
        if query not in self.cache:
            self.cache[query] = self.rag.answer(query)
        return self.cache[query]


def slim(r: dict) -> dict:
    return {"query": r["query"], "status": r["status"], "answer": r["answer"], "citations": cited_ids(r),
            "context": [c["chunk_id"] for c in r["retrieved"]]}


def run_mft(test: dict, ask: Runner) -> list[dict]:
    rows = []
    for c in test["cases"]:
        r = ask(c["query"])
        ok = r["status"] == c["expect_status"]
        if ok and c.get("must_include"):
            ok = keyword_match(r["answer"], c["must_include"])
        rows.append({"pass": ok, "expected": c["expect_status"], **slim(r)})
    return rows


def run_inv(test: dict, ask: Runner) -> list[dict]:
    rows = []
    for p in test["pairs"]:
        a, b = ask(p["base"]), ask(p["variant"])
        facts = [keyword_match(x["answer"], p["must_include"]) and x["status"] == "answered" for x in (a, b)]
        ok = a["status"] == b["status"] and all(facts)
        rows.append({"pass": ok, "base": slim(a), "variant": slim(b),
                     "same_top1_context": a["retrieved"][0]["chunk_id"] == b["retrieved"][0]["chunk_id"],
                     "citation_jaccard": round(jaccard(cited_ids(a), cited_ids(b)), 3)})
    return rows


def run_dir(test: dict, ask: Runner) -> list[dict]:
    rows = []
    for p in test["pairs"]:
        a, b = ask(p["base"]), ask(p["variant"])
        if "base_must" in p:   # змінюється зміст відповіді
            ok = (a["status"] == b["status"] == "answered" and keyword_match(a["answer"], p["base_must"])
                  and keyword_match(b["answer"], p["variant_must"]))
        else:                  # змінюється статус відповіді
            ok = a["status"] == p["base_status"] and b["status"] == p["variant_status"]
        rows.append({"pass": ok, "base": slim(a), "variant": slim(b)})
    return rows


def main() -> None:
    utf8_stdout()
    parser = argparse.ArgumentParser(description="Поведінкові тести CheckList (ЛБ-5)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    tests = json.loads(resolve(BEHAVIORAL_PATH).read_text(encoding="utf-8"))
    ask = Runner(RAGPipeline(cfg))
    out = Tee()
    report = {}
    for name, t in tests.items():
        kind = name.split("-")[0]
        rows = {"MFT": run_mft, "INV": run_inv, "DIR": run_dir}[kind](t, ask)
        passed = sum(r["pass"] for r in rows)
        report[name] = {"type": t["type"], "capability": t["capability"], "description": t["description"],
                        "passed": passed, "total": len(rows), "pass": passed == len(rows), "cases": rows}
        out(f"{name} [{t['type']}] {t['capability']}: {'PASS' if passed == len(rows) else 'FAIL'} "
            f"({passed}/{len(rows)})")
        for r in rows:
            mark = "+" if r["pass"] else "x"
            if kind == "MFT":
                out(f"   {mark} {r['status']:<9} {short(r['query'], 55):<56} -> {short(r['answer'], 70)}")
            else:
                for role in ("base", "variant"):
                    x = r[role]
                    out(f"   {mark if role == 'base' else ' '} {role:<8}{x['status']:<9} {short(x['query'], 55):<56} "
                        f"-> {short(x['answer'], 60)}")
                if kind == "INV":
                    out(f"     той самий топ-1 чанк: {r['same_top1_context']}; Jaccard цитат: {r['citation_jaccard']}")
    total = sum(v["pass"] for v in report.values())
    cases = sum(v["passed"] for v in report.values()), sum(v["total"] for v in report.values())
    out("")
    out(f"ПІДСУМОК: пройдено тестів {total} з {len(report)}; випадків {cases[0]} з {cases[1]}")
    save("behavioral", {"summary": {"tests_passed": total, "tests_total": len(report),
                                    "cases_passed": cases[0], "cases_total": cases[1]}, "tests": report}, out.text)
    print("Збережено: results/lab-5/behavioral.json і behavioral.txt")


if __name__ == "__main__":
    main()
