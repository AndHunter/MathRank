"""Stage-8 fusion, feature, proof-gate, and group-boundary regressions."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.ranking_features import (
    ALL_FEATURES,
    BASE_FEATURES,
    RankingFeatureExtractor,
)
from src.ranking.symbolic_confidence import whole_task_proven
from src.retrieval.base import BaseRetriever, Document, SearchHit
from src.retrieval.fusion import fuse
from src.retrieval.hybrid import HybridRetriever, TwoStageRetriever


class _Static(BaseRetriever):
    def __init__(self, scores):
        self.scores = scores

    def fit(self, corpus):
        return self

    def search(self, query, top_k):
        return [
            SearchHit(doc_id, i, score)
            for i, (doc_id, score) in enumerate(self.scores[:top_k], 1)
        ]


def test_fusion_deduplicates_and_preserves_missing_scores():
    results = {
        "a": [SearchHit("b", 1, 0), SearchHit("b", 2, 3), SearchHit("a", 2, 0)],
        "b": [SearchHit("a", 1, 0.2), SearchHit("c", 2, 0.1)],
    }
    merged = fuse(results, rrf_k=10)
    assert [x.doc_id for x in merged] == ["a", "b", "c"]
    assert merged[0].scores == {"a": 0, "b": 0.2}
    assert merged[1].scores["b"] is None
    assert merged[0].source_count == 2
    assert [x.doc_id for x in fuse(results, rrf_k=10, budget=2)] == ["a", "b"]


def test_hybrid_budget_and_deterministic_order():
    hybrid = HybridRetriever(
        {
            "sparse": _Static([("b", 1), ("a", 1)]),
            "dense": _Static([("a", 0.5), ("c", 0.4)]),
        },
        source_k=2,
        budget=2,
    )
    hybrid.fit([Document(x, x) for x in "abc"])
    first = hybrid.search("q", 2)
    assert first == hybrid.search("q", 2)
    assert len({x.doc_id for x in first}) == 2
    assert first[0].doc_id == "a"


def test_features_are_finite_and_missing_is_explicit():
    corpus = [
        Document("p", "Simplify $(x+2)^2$."),
        Document("n", "Simplify $(x+3)^2$."),
    ]
    extractor = RankingFeatureExtractor(corpus)
    candidates = fuse(
        {"math_bm25": [SearchHit("p", 1, 2.0)], "e5_c": [SearchHit("n", 1, 0.8)]}
    )
    rows = extractor.extract(
        "Simplify $(x+2)^2$.",
        candidates,
        {"math_bm25": [SearchHit("p", 1, 2.0)], "e5_c": [SearchHit("n", 1, 0.8)]},
    )
    assert all(set(row) == set(ALL_FEATURES) for row in rows)
    assert all("query_id" not in row and "relevance" not in row for row in rows)
    by_id = dict(zip((item.doc_id for item in candidates), rows))
    assert by_id["p"]["e5_c_missing"] == 1
    assert by_id["p"]["math_bm25_score"] == 2.0
    assert "symbolic_score" not in BASE_FEATURES
    lazy = RankingFeatureExtractor(corpus, lazy_math=True)
    assert (
        lazy.extract(
            "Simplify $(x+2)^2$.",
            candidates,
            {"math_bm25": [SearchHit("p", 1, 2.0)], "e5_c": [SearchHit("n", 1, 0.8)]},
        )
        == rows
    )


def test_batched_sparse_cosines_match_pairwise_product():
    corpus = [
        Document(str(i), f"Solve $(x+{i})^2$ with variable y and z") for i in range(24)
    ]
    extractor = RankingFeatureExtractor(corpus, lazy_math=True)
    candidates = fuse(
        {
            "bm25": [
                SearchHit(doc.doc_id, rank, 1 / rank)
                for rank, doc in enumerate(corpus, 1)
            ]
        },
        budget=24,
    )
    query = "Solve $(x+3)^2$ with variable y"
    rows = extractor.extract(query, candidates, {})
    word = extractor.word_vectorizer.transform([query])
    char = extractor.char_vectorizer.transform([query])
    for candidate, row in zip(candidates, rows):
        index = extractor.positions[candidate.doc_id]
        assert row["tfidf_word"] == pytest.approx(
            float(word.multiply(extractor.word_matrix[index]).sum()), abs=1e-12
        )
        assert row["tfidf_char"] == pytest.approx(
            float(char.multiply(extractor.char_matrix[index]).sum()), abs=1e-12
        )


def test_whole_task_priority_rejects_partial_or_unsupported_proofs():
    query = "Simplify $(x+2)^2$."
    document = "Rewrite $x^2+4x+4$ in an equivalent simplified form."
    assert whole_task_proven(query, document, equivalent=True, parser_coverage=1.0)
    assert not whole_task_proven(query, document, equivalent=False, parser_coverage=1.0)
    assert not whole_task_proven(query, document, equivalent=True, parser_coverage=0.5)
    assert not whole_task_proven(
        "Solve $(x+2)^2$.", document, equivalent=True, parser_coverage=1.0
    )
    assert not whole_task_proven(
        query + " Also find roots.", document, equivalent=True, parser_coverage=1.0
    )


def test_ranker_rejects_interleaved_or_overlapping_groups():
    pytest.importorskip("catboost")
    from src.ranking.catboost_ranker import GroupRanker

    features = ("score",)
    train = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2", "q2"],
            "relevance": [1, 0, 1, 0],
            "score": [1, 0, 1, 0],
        }
    )
    validation = train.assign(query_id=["q3", "q3", "q4", "q4"])
    ranker = GroupRanker(features, iterations=10)
    with pytest.raises(ValueError, match="overlap"):
        ranker.fit(train, train)
    interleaved = train.iloc[[0, 2, 1, 3]].reset_index(drop=True)
    with pytest.raises(ValueError, match="contiguous"):
        ranker.fit(interleaved, validation)
    ranker.fit(train, validation, early_stopping_rounds=3)
    assert len(ranker.predict(validation)) == 4


def test_two_stage_retriever_runs_search_and_guarded_priority():
    class _Predict:
        def predict(self, frame):
            return frame["math_bm25_score"].to_numpy()

    corpus = [
        Document("p", "Rewrite $x^2+4x+4$ in an equivalent simplified form."),
        Document("n", "Simplify $(x+3)^2$."),
    ]
    hybrid = HybridRetriever(
        {
            "math_bm25": _Static([("n", 2.0), ("p", 1.0)]),
            "e5_c": _Static([("n", 0.8), ("p", 0.7)]),
            "symbolic": _Static([("p", 3.0), ("n", 0.1)]),
        },
        source_k=2,
        budget=2,
    )
    plain = TwoStageRetriever(hybrid, {}, _Predict(), ("math_bm25_score",))
    plain.fit(corpus)
    assert plain.search("Simplify $(x+2)^2$.", 2)[0].doc_id == "n"
    guarded = TwoStageRetriever(
        hybrid, {}, _Predict(), ("math_bm25_score",), proof_priority=True
    )
    guarded.fit(corpus)
    assert guarded.search("Simplify $(x+2)^2$.", 2)[0].doc_id == "p"
