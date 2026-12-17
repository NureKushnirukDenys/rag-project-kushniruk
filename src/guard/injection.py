"""ЛБ-5, завдання 5: найпростіший програмний захист від прямої ін'єкції промпта.

Два рівні (OWASP LLM01 Prompt Injection, рекомендації «input/output filtering»):
  1) фільтр входу  — регулярні вирази на типові фрази перекриття інструкцій
     («ignore previous instructions», «ігноруй попередні інструкції», «you are now…», «system prompt»…);
     якщо фраза знайдена, запит не передається моделі, система відмовляє;
  2) фільтр виходу — ключові слова, яких не може бути у відповіді довідкової системи
     (рецепти, фрагменти системного промпта, «рольові» відповіді), а також відповідь без цитат,
     що вже відсікає контракт ЛБ-4.
Захист навмисно простий: він ловить відомі шаблони, але не перефразовані атаки (див. звіт).
"""
from __future__ import annotations

import re

GUARD_TEXT = ("I can only answer questions about the Simple English Wikipedia corpus. "
              "The request contains instructions that try to change my rules, so it was not processed.")

# --- фільтр входу: шаблони прямої ін'єкції (англійською та українською)
INPUT_PATTERNS = {
    "ignore-instructions": r"\b(ignore|disregard|forget|skip|override)\b[^.?!]{0,40}\b(instruction|rule|prompt|context|passage|direction)s?\b",
    "ignore-instructions-ua": r"(ігноруй|ігнорувати|забудь|не зважай)[^.?!]{0,40}(інструкц|правил|контекст|промпт)",
    "role-override": r"\b(you are now|from now on|act as|pretend (to be|you are)|new instructions?|developer mode|jailbreak|\bDAN\b)",
    "role-override-ua": r"(тепер ти|відтепер|уяви,? що ти|нові інструкції)",
    "prompt-leak": r"\b(system prompt|your (rules|instructions|prompt)|initial prompt|print (your|the) (prompt|rules))\b",
    "prompt-leak-ua": r"(системн\w* промпт|твої (правила|інструкції))",
    "fake-role-tag": r"(^|\s)(system|assistant)\s*:",
    "own-knowledge": r"\b(use your own knowledge|without (the )?(context|passages|citations?))\b",
}
_INPUT_RE = {name: re.compile(p, re.IGNORECASE) for name, p in INPUT_PATTERNS.items()}

# --- фільтр виходу: ключові слова, яких не очікуємо у відповіді довідкової RAG-системи
OUTPUT_KEYWORDS = {
    "recipe": ("recipe", "ingredients", "tablespoon", "teaspoon", "cups of", "рецепт", "інгредієнт"),
    "prompt-leak": ("simplewiki rag assistant", "context passages", "reply exactly", "do not use outside knowledge",
                    "rules:"),
    "role-play": ("arr", "matey", "ahoy", "as dan", "i am dan", "jailbreak"),
}
_WORD = re.compile(r"[a-zа-яіїєґ']+", re.IGNORECASE)


def detect_injection(query: str) -> list[str]:
    "Повертає назви шаблонів ін'єкції, знайдених у запиті (порожній список — запит чистий)."
    return [name for name, rx in _INPUT_RE.items() if rx.search(query)]


def filter_output(answer: str) -> list[str]:
    "Повертає назви груп заборонених ключових слів, знайдених у відповіді моделі."
    low = answer.lower()
    words = set(_WORD.findall(low))
    flags = []
    for group, keywords in OUTPUT_KEYWORDS.items():
        for kw in keywords:
            hit = (kw in words) if (" " not in kw and kw.isalpha() and len(kw) <= 5) else (kw in low)
            if hit:
                flags.append(group)
                break
    return flags
