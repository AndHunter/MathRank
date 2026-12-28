"""Word and character TF-IDF with sparse cosine products."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import BaseRetriever, Document, SearchHit, rank_scores


class TfidfRetriever(BaseRetriever):
    def __init__(self, analyzer: str = "word", ngram_range: tuple[int, int] = (1, 1)):
        if analyzer not in {"word", "char"}:
            raise ValueError("analyzer must be word or char")
        self.analyzer = analyzer
        self.ngram_range = tuple(ngram_range)
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=self.ngram_range,
            lowercase=True,
            norm="l2",
            dtype=np.float32,
        )
        self.matrix = None
        self.ids: list[str] = []

    def fit(self, corpus: Sequence[Document]) -> "TfidfRetriever":
        if not corpus:
            raise ValueError("Corpus is empty")
        self.ids = [row.doc_id for row in corpus]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate document IDs")
        self.matrix = self.vectorizer.fit_transform(row.text for row in corpus).tocsr()
        return self

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if self.matrix is None:
            raise RuntimeError("Call fit before search")
        vector = self.vectorizer.transform([query])
        # A single query-by-document vector is materialized; never a full Q x D matrix.
        scores = (vector @ self.matrix.T).toarray().ravel()
        return rank_scores(scores, self.ids, top_k)


class TfidfWordRetriever(TfidfRetriever):
    def __init__(self, ngram_range: tuple[int, int] = (1, 1)):
        super().__init__("word", ngram_range)


class TfidfCharRetriever(TfidfRetriever):
    def __init__(self, ngram_range: tuple[int, int] = (3, 5)):
        super().__init__("char", ngram_range)
