"""Indexed AST and proof-backed symbolic retrieval baselines."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.features.equivalence import canonical_signature
from src.features.math_ast import AstFeatures, extract_ast
from src.features.symbolic import ast_score, pair_features, symbolic_score
from src.preprocessing.math_parser import ParsedProblem, parse_problem

from .base import BaseRetriever, Document, SearchHit, rank_scores


@dataclass
class _Indexed:
    problem: ParsedProblem
    ast: AstFeatures
    signature: str | None


class _StructureRetriever(BaseRetriever):
    def __init__(self, symbolic: bool = False, candidate_limit: int = 160):
        self.symbolic = symbolic
        self.candidate_limit = candidate_limit
        self.ids: list[str] = []
        self.items: list[_Indexed | None] = []
        self.postings: dict[str, list[int]] = {}
        self.signature_postings: dict[str, list[int]] = {}

    def fit(self, corpus: Sequence[Document]):
        self.ids = [doc.doc_id for doc in corpus]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate document IDs")
        self.items = []
        posting: dict[str, list[int]] = defaultdict(list)
        signatures: dict[str, list[int]] = defaultdict(list)
        for i, doc in enumerate(corpus):
            problem = parse_problem(doc.text)
            ast = extract_ast(problem)
            signature = canonical_signature(problem) if self.symbolic else None
            self.items.append(
                _Indexed(problem, ast, signature)
                if ast.status == "parsed" or signature
                else None
            )
            for token in set(ast.subtrees) | set(ast.paths):
                posting[token].append(i)
            if signature:
                signatures[signature].append(i)
        self.postings = dict(posting)
        self.signature_postings = dict(signatures)
        return self

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        if not self.ids:
            return []
        problem = parse_problem(query)
        ast = extract_ast(problem)
        signature = canonical_signature(problem) if self.symbolic else None
        votes = Counter()
        for token in set(ast.subtrees) | set(ast.paths):
            indices = self.postings.get(token, ())
            weight = math.log1p(len(self.ids) / (1 + len(indices)))
            for i in indices:
                votes[i] += weight
        candidates = set(i for i, _ in votes.most_common(self.candidate_limit))
        if signature:
            candidates.update(self.signature_postings.get(signature, ()))
        scores = np.zeros(len(self.ids), dtype=np.float64)
        for i in candidates:
            item = self.items[i]
            if item is None:
                continue
            features = pair_features(
                problem,
                item.problem,
                ast,
                item.ast,
                signature,
                item.signature,
                compute_equivalence=self.symbolic,
                signatures_precomputed=True,
            )
            scores[i] = (
                symbolic_score(features) if self.symbolic else ast_score(features)
            )
        return rank_scores(scores, self.ids, top_k)


class AstSimilarityRetriever(_StructureRetriever):
    def __init__(self, candidate_limit: int = 160):
        super().__init__(False, candidate_limit)


class SymbolicRetriever(_StructureRetriever):
    def __init__(self, candidate_limit: int = 160):
        super().__init__(True, candidate_limit)
