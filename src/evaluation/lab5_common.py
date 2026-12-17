"""ЛБ-5: спільні функції оцінювання (набори тестів, метрики, збереження результатів)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

from src.config import PROJECT_ROOT, resolve

OUT_DIR = PROJECT_ROOT / "results" / "lab-5"
GOLD_PATH = "tests/gold-set.jsonl"


def utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # кирилиця у консолі Windows


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with resolve(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def keyword_match(answer: str, must_include: list[list[str]]) -> bool:
    """Відповідь містить очікувані факти: для кожної групи знайдено хоча б одну альтернативу.
    Простий «оракул» на ключових словах: строгіший за відсутність перевірки, але м'якший за точне порівняння."""
    low = answer.lower()
    return all(any(alt.lower() in low for alt in group) for group in must_include)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def hit_at_k(ranked_ids: list[str], relevant: Iterable[str], k: int = 5) -> bool:
    return bool(set(relevant) & set(ranked_ids[:k]))


def cited_ids(result: dict[str, Any]) -> list[str]:
    return [c["chunk_id"] for c in result.get("citations", [])]


def short(text: str, n: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def save(name: str, data: Any, text: str | None = None) -> Path:
    "Зберігає results/lab-5/<name>.json (і .txt з читабельною таблицею, якщо передано)."
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if text is not None:
        (OUT_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return path


class Tee:
    "Друкує у консоль і одночасно накопичує текст для .txt-звіту."

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self.lines.append(line)

    @property
    def text(self) -> str:
        return "\n".join(self.lines) + "\n"
