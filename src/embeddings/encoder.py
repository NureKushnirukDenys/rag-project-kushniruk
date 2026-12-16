"Обгортка над моделлю sentence-transformers (одна модель для чанків і запитів)."
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=2)
def get_model(model_name: str, device: str = "cpu") -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device)


def encode_texts(
    texts: list[str],
    model_name: str,
    batch_size: int = 64,
    normalize: bool = True,
    device: str = "cpu",
    show_progress: bool = False,
) -> np.ndarray:
    "Кодує список текстів у матрицю (n, dim) типу float32."
    model = get_model(model_name, device)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return vectors.astype(np.float32)
