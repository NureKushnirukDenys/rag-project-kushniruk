"""ЛБ-4, завдання 4: виклик локальної моделі через Ollama (бібліотека ollama для Python)."""
from __future__ import annotations

from typing import Any

import ollama


class OllamaUnavailable(RuntimeError):
    pass


class OllamaGenerator:
    def __init__(self, cfg: dict[str, Any]):
        g = cfg.get("generation", {})
        self.model = g.get("model", "qwen2.5:3b")
        self.client = ollama.Client(host=g.get("host", "http://localhost:11434"))
        self.options = {
            "temperature": float(g.get("temperature", 0.0)),
            "seed": int(g.get("seed", 42)),
            "num_ctx": int(g.get("num_ctx", 4096)),
            "num_predict": int(g.get("num_predict", 400)),
        }

    def check(self) -> None:
        "Перевіряє, що сервер Ollama запущений і модель завантажена."
        try:
            names = {m.model for m in self.client.list().models}
        except Exception as e:  # сервер не відповідає
            raise OllamaUnavailable(
                "Сервер Ollama недоступний. Запустіть програму Ollama (або `ollama serve`)."
            ) from e
        if self.model not in names and f"{self.model}:latest" not in names:
            raise OllamaUnavailable(
                f"Модель {self.model} не знайдено. Виконайте: ollama pull {self.model}")

    def chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        "Повертає текст відповіді та службову статистику генерації."
        resp = self.client.chat(model=self.model, messages=messages, options=self.options)
        return {
            "text": resp.message.content.strip(),
            "prompt_tokens": resp.prompt_eval_count,
            "output_tokens": resp.eval_count,
            "seconds": round((resp.total_duration or 0) / 1e9, 2),
        }
