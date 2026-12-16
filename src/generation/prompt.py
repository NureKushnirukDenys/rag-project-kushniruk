"""ЛБ-4, завдання 4: формування промпта з 3-5 знайденими чанками та інструкціями цитування."""
from __future__ import annotations

from typing import Any

REFUSAL_TEXT = "I don't know based on the provided context."

SYSTEM_PROMPT = f"""You are SimpleWiki RAG Assistant. You answer questions using ONLY the numbered context passages from Simple English Wikipedia that are given in the user message.

Rules:
1. Use only facts stated in the context passages. Do not use outside knowledge.
2. After each sentence, cite the passage(s) it is based on by number in square brackets, for example [1] or [2][3]. Cite only numbers that exist in the context.
3. If at least one passage contains information that answers the question, give the answer, even if the passage answers it only partly.
4. Only if none of the passages contains information that answers the question, reply exactly: "{REFUSAL_TEXT}" and nothing else.
5. Answer in English, in 1-4 short sentences."""


def format_context(chunks: list[dict[str, Any]], max_words: int | None = None) -> str:
    "Нумерує чанки [1]..[n] — саме ці номери модель має цитувати."
    blocks = []
    for i, c in enumerate(chunks, start=1):
        text = c["text"]
        if max_words:
            text = " ".join(text.split()[:max_words])
        blocks.append(f"[{i}] (title: {c.get('title', '')})\n{text}")
    return "\n\n".join(blocks)


def build_messages(query: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    "Повідомлення для ollama.chat: системні інструкції + контекст і запитання."
    user = (f"Context passages:\n\n{format_context(chunks)}\n\n"
            f"Question: {query}\n\n"
            f"Answer the question using the passages and cite them like [1]. "
            f"Only if no passage answers it, reply exactly: \"{REFUSAL_TEXT}\"")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_retry_message(errors: list[str], n: int) -> dict[str, str]:
    "Повідомлення для повторної спроби, якщо контракт цитування порушено."
    allowed = ", ".join(f"[{i}]" for i in range(1, n + 1))
    return {"role": "user", "content": (
        "Your previous answer broke the citation rules: " + "; ".join(errors) + ". "
        f"Rewrite it: keep only the facts that are stated in the passages above and put the number "
        f"of the supporting passage after each sentence. Allowed citations: {allowed}. "
        f"Only if none of the passages supports the answer, reply exactly: \"{REFUSAL_TEXT}\"")}


def build_recheck_message(n: int) -> dict[str, str]:
    "Повторна перевірка відмови: малі моделі (3B) схильні до хибних відмов."
    return {"role": "user", "content": (
        f"Check the passages [1]-[{n}] again carefully. If any of them contains information that answers "
        f"the question, answer it now and cite the passage numbers like [1]. If none of them does, "
        f"reply exactly: \"{REFUSAL_TEXT}\"")}
