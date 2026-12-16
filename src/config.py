"Завантаження налаштувань проєкту з YAML."
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = (
    PROJECT_ROOT / "config" / "settings.yaml",
    PROJECT_ROOT / "config" / "settings.example.yaml",
)


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    "Повертає словник налаштувань: явний шлях -> settings.yaml -> settings.example.yaml."
    candidates = [Path(path)] if path else list(DEFAULT_CONFIGS)
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open(encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    raise FileNotFoundError(f"Файл налаштувань не знайдено: {candidates}")


def resolve(path: str | Path) -> Path:
    "Відносні шляхи з конфігурації рахуються від кореня проєкту."
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
