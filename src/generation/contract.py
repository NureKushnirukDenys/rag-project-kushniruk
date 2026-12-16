"""ЛБ-4, завдання 5: контракт інтерфейсу на стику "модель -> детермінований код".

Контракт виходу моделі:
  * текст відповіді, у якому кожне твердження підкріплене посиланням [n] на чанк з контексту;
  * або рівно фраза відмови REFUSAL_TEXT, якщо контексту недостатньо.
Перевірки:
  1) з відповіді виокремлюються всі цитовані номери [n] (а також прямі chunk_id, якщо модель їх навела);
  2) кожен номер має належати до чанків, знайдених у поточному запиті (1..n);
  3) відповідь, що не є відмовою, повинна містити хоча б одну цитату.
Поведінка при порушенні: одна повторна спроба з поясненням помилки (див. pipeline),
після чого — статус "uncertain" і повідомлення про невпевненість.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.generation.prompt import REFUSAL_TEXT

CITATION_RE = re.compile(r"\[(\s*\d+(?:\s*[,;]\s*\d+)*\s*)\]")
CHUNK_ID_RE = re.compile(r"\b(\d+_chunk_\d{4})\b")
REFUSAL_MARKERS = ("i don't know based on the provided context", "i do not know based on the provided context")


@dataclass
class ContractResult:
    valid: bool
    refused: bool
    cited_numbers: list[int] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def parse_citations(text: str) -> tuple[list[int], list[str]]:
    "Повертає (номери [n] у порядку появи без повторів, прямі chunk_id)."
    numbers: list[int] = []
    for group in CITATION_RE.findall(text):
        for part in re.split(r"[,;]", group):
            n = int(part.strip())
            if n not in numbers:
                numbers.append(n)
    chunk_ids = list(dict.fromkeys(CHUNK_ID_RE.findall(text)))
    return numbers, chunk_ids


def is_refusal(text: str) -> bool:
    norm = text.strip().lower().replace("’", "'")
    return any(m in norm for m in REFUSAL_MARKERS)


def validate(text: str, retrieved: list[dict[str, Any]]) -> ContractResult:
    "Перевіряє вихід моделі відносно чанків, переданих у промпт у поточному запиті."
    numbers, chunk_ids = parse_citations(text)
    allowed_ids = [c["chunk_id"] for c in retrieved]
    refused = is_refusal(text)
    res = ContractResult(valid=True, refused=refused)

    if not text.strip():
        res.valid = False
        res.errors.append("empty answer")
        return res

    for n in numbers:
        if 1 <= n <= len(retrieved):
            cid = allowed_ids[n - 1]
            res.cited_numbers.append(n)
            if cid not in res.cited_chunk_ids:
                res.cited_chunk_ids.append(cid)
        else:
            res.invalid_citations.append(f"[{n}]")
    for cid in chunk_ids:
        if cid in allowed_ids:
            if cid not in res.cited_chunk_ids:
                res.cited_chunk_ids.append(cid)
        else:
            res.invalid_citations.append(cid)

    if res.invalid_citations:
        res.valid = False
        res.errors.append(f"citations {', '.join(res.invalid_citations)} do not refer to the given "
                          f"passages [1]-[{len(retrieved)}]")
    if not refused and not res.cited_chunk_ids:
        res.valid = False
        res.errors.append("the answer has no citations")
    if refused and len(text.strip()) > len(REFUSAL_TEXT) + 40:
        # відмова, змішана з відповіддю: не однозначна поведінка
        res.valid = False
        res.errors.append("the refusal phrase is mixed with an answer")
    return res
