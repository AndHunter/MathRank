"""Query-document features computed without labels or generator metadata."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Mapping, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.equivalence import Verdict, canonical_signature
from src.features.math_ast import extract_ast
from src.features.symbolic import pair_features
from src.preprocessing.math_parser import parse_problem
from src.retrieval.base import Document, SearchHit
from src.retrieval.fusion import Candidate

RETRIEVAL_SOURCES = ("bm25", "math_bm25", "e5_c", "frozen_e5", "symbolic")
TEXT_FEATURES = (
    "tfidf_word",
    "tfidf_char",
    "token_jaccard",
    "length_difference",
    "length_ratio",
    "lexical_overlap",
    "lexical_overlap_query",
)
MATH_FEATURES = (
    "ast_similarity",
    "operator_similarity",
    "relation_match",
    "canonical_match",
    "degree_difference",
    "degree_missing",
    "subtree_similarity",
    "path_similarity",
    "equivalent_proven",
    "non_equivalent_proven",
    "equivalence_unknown",
    "parser_coverage",
    "parser_missing",
    "formula_count_difference",
    "depth_difference",
    "raw_ast_similarity",
)
RETRIEVAL_FEATURES = tuple(
    x
    for name in RETRIEVAL_SOURCES
    for x in (f"{name}_score", f"{name}_rank", f"{name}_missing")
) + ("rrf_score", "source_count")
BASE_FEATURES = (
    tuple(
        x
        for x in RETRIEVAL_FEATURES
        if not x.startswith("symbolic_") and x not in {"rrf_score", "source_count"}
    )
    + TEXT_FEATURES
)
ALL_RETRIEVAL_TEXT_FEATURES = RETRIEVAL_FEATURES + TEXT_FEATURES
ALL_FEATURES = RETRIEVAL_FEATURES + TEXT_FEATURES + MATH_FEATURES

_WORDS = re.compile(r"\w+", re.UNICODE)


class RankingFeatureExtractor:
    def __init__(self, corpus: Sequence[Document], *, lazy_math: bool = False):
        self.docs = list(corpus)
        self.positions = {doc.doc_id: i for i, doc in enumerate(corpus)}
        if len(self.positions) != len(corpus):
            raise ValueError("Duplicate document IDs")
        texts = [doc.text for doc in corpus]
        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=1
        )
        self.word_matrix = self.word_vectorizer.fit_transform(texts)
        self.char_matrix = self.char_vectorizer.fit_transform(texts)
        self.tokens = [Counter(_WORDS.findall(text.casefold())) for text in texts]
        self.lazy_math = lazy_math
        if lazy_math:
            self.parsed = self.ast = self.signatures = None
        else:
            self.parsed = [parse_problem(text) for text in texts]
            self.ast = [extract_ast(item) for item in self.parsed]
            self.signatures = [canonical_signature(item) for item in self.parsed]

    @lru_cache(maxsize=32768)
    def _lazy_document_math(self, i: int):
        parsed = parse_problem(self.docs[i].text)
        return parsed, extract_ast(parsed), canonical_signature(parsed)

    def _document_math(self, i: int):
        if self.lazy_math:
            return self._lazy_document_math(i)
        return self.parsed[i], self.ast[i], self.signatures[i]

    def extract(
        self,
        query: str,
        candidates: Sequence[Candidate],
        results: Mapping[str, Sequence[SearchHit]],
    ) -> list[dict[str, float]]:
        word = self.word_vectorizer.transform([query])
        char = self.char_vectorizer.transform([query])
        qtokens = Counter(_WORDS.findall(query.casefold()))
        qparsed = parse_problem(query)
        qast = extract_ast(qparsed)
        qsignature = canonical_signature(qparsed)
        lookup = {
            name: {hit.doc_id: hit for hit in hits} for name, hits in results.items()
        }
        indices = [self.positions[candidate.doc_id] for candidate in candidates]
        # A single sparse product avoids thousands of huge-vocabulary sparse
        # matrix allocations while computing the same pairwise cosine scores.
        word_scores = (self.word_matrix[indices] @ word.T).toarray().ravel()
        char_scores = (self.char_matrix[indices] @ char.T).toarray().ravel()
        rows = []
        for candidate, i, word_score, char_score in zip(
            candidates, indices, word_scores, char_scores
        ):
            dparsed, dast, dsignature = self._document_math(i)
            dtokens = self.tokens[i]
            common = set(qtokens) & set(dtokens)
            union = set(qtokens) | set(dtokens)
            pair = pair_features(
                qparsed,
                dparsed,
                qast,
                dast,
                qsignature,
                dsignature,
                compute_equivalence=True,
                signatures_precomputed=True,
            )
            row: dict[str, float] = {}
            for name in RETRIEVAL_SOURCES:
                hit = lookup.get(name, {}).get(candidate.doc_id)
                row[f"{name}_score"] = float(hit.score) if hit else 0.0
                row[f"{name}_rank"] = float(hit.rank) if hit else 0.0
                row[f"{name}_missing"] = float(hit is None)
            row.update(
                rrf_score=float(candidate.rrf_score),
                source_count=float(candidate.source_count),
                tfidf_word=float(word_score),
                tfidf_char=float(char_score),
                token_jaccard=len(common) / len(union) if union else 0.0,
                length_difference=float(abs(len(query) - len(self.docs[i].text))),
                length_ratio=min(len(query), len(self.docs[i].text))
                / max(len(query), len(self.docs[i].text), 1),
                lexical_overlap=float(sum(min(qtokens[t], dtokens[t]) for t in common)),
                lexical_overlap_query=len(common) / max(len(qtokens), 1),
                ast_similarity=float(pair.normalized_similarity),
                operator_similarity=float(pair.operator_similarity),
                relation_match=float(pair.relation_match),
                canonical_match=float(pair.canonical_match),
                degree_difference=float(pair.degree_difference or 0),
                degree_missing=float(pair.degree_difference is None),
                subtree_similarity=float(pair.subtree_jaccard),
                path_similarity=float(pair.path_jaccard),
                equivalent_proven=float(pair.equivalence == Verdict.EQUIVALENT),
                non_equivalent_proven=float(pair.equivalence == Verdict.NON_EQUIVALENT),
                equivalence_unknown=float(pair.equivalence == Verdict.UNKNOWN),
                parser_coverage=(
                    float(qast.status == "parsed") + float(dast.status == "parsed")
                )
                / 2,
                parser_missing=float(
                    qast.status != "parsed" or dast.status != "parsed"
                ),
                formula_count_difference=float(
                    abs(len(qparsed.formulas) - len(dparsed.formulas))
                ),
                depth_difference=float(pair.depth_difference),
                raw_ast_similarity=float(pair.raw_similarity),
            )
            if set(row) != set(ALL_FEATURES) or not all(
                math.isfinite(x) for x in row.values()
            ):
                raise ValueError("Incomplete or nonfinite ranking features")
            rows.append(row)
        return rows
