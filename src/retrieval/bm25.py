"""Sparse BM25 and math-aware BM25 inverted indexes."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Sequence

import numpy as np

from src.preprocessing.math_tokenizer import MathTokenizer

from .base import BaseRetriever, Document, SearchHit, rank_scores

WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


class BM25Retriever(BaseRetriever):
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.k1 = float(k1)
        self.b = float(b)
        self.ids: list[str] = []
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        self.lengths = np.array([], dtype=np.float32)
        self.avg_length = 0.0

    def tokenize(self, text: str) -> list[str]:
        return WORD_RE.findall(text.casefold())

    def fit(self, corpus: Sequence[Document]) -> "BM25Retriever":
        if not corpus:
            raise ValueError("Corpus is empty")
        self.ids = [row.doc_id for row in corpus]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate document IDs")
        lists: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, row in enumerate(corpus):
            terms = self.tokenize(row.text)
            lengths.append(len(terms))
            for term, freq in Counter(terms).items():
                lists[term].append((i, freq))
        n = len(corpus)
        self.lengths = np.asarray(lengths, dtype=np.float32)
        self.avg_length = float(self.lengths.mean()) or 1.0
        self.postings = {}
        self.idf = {}
        for term, values in lists.items():
            self.postings[term] = (
                np.fromiter((i for i, _ in values), dtype=np.int32),
                np.fromiter((freq for _, freq in values), dtype=np.float32),
            )
            df = len(values)
            self.idf[term] = math.log1p((n - df + 0.5) / (df + 0.5))
        return self

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if not self.ids:
            raise RuntimeError("Call fit before search")
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in sorted(set(self.tokenize(query))):
            value = self.postings.get(term)
            if value is None:
                continue
            indexes, frequencies = value
            normalization = frequencies + self.k1 * (
                1 - self.b + self.b * self.lengths[indexes] / self.avg_length
            )
            scores[indexes] += self.idf[term] * (
                frequencies * (self.k1 + 1) / normalization
            )
        return rank_scores(scores, self.ids, top_k)


class MathAwareBM25Retriever(BM25Retriever):
    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        normalize_notation: bool = True,
        canonicalize_variables: bool = False,
    ):
        super().__init__(k1, b)
        self.normalize_notation = normalize_notation
        self.canonicalize_variables = canonicalize_variables
        self.math_tokenizer = MathTokenizer(normalize_notation, canonicalize_variables)

    def tokenize(self, text: str) -> list[str]:
        return self.math_tokenizer(text)
