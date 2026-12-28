"""Common retrieval interface and deterministic ranking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    rank: int
    score: float


def rank_scores(scores: np.ndarray, ids: list[str], top_k: int) -> list[SearchHit]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if len(scores) != len(ids):
        raise ValueError("scores and ids differ in length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    k = min(top_k, len(scores))
    if not k:
        return []
    cutoff = float(np.partition(scores, len(scores) - k)[len(scores) - k])
    candidates = np.flatnonzero(scores >= cutoff)
    ordered = sorted(candidates, key=lambda i: (-float(scores[i]), ids[i]))[:k]
    return [
        SearchHit(ids[i], rank, float(scores[i])) for rank, i in enumerate(ordered, 1)
    ]


class BaseRetriever(ABC):
    @abstractmethod
    def fit(self, corpus: Sequence[Document]) -> "BaseRetriever":
        pass

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[SearchHit]:
        pass

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "BaseRetriever":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(model).__name__}")
        return model
