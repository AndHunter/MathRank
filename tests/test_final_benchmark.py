"""Final benchmark metric separation, chunk integrity, and self exclusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from scripts.analyze_final_results import _per_query, bootstrap_mean
from src.evaluation.final_runner import (
    FinalRunner,
    filter_self,
    frame_hits,
    opaque_id,
)
from src.retrieval.base import Document, SearchHit


def test_official_and_three_equivalent_metrics_are_distinct():
    qrels = {"easy": {"q": "easy"}, "medium": {"q": "medium"}, "hard": {"q": "hard"}}
    rows = _per_query(
        "q", ["medium", "other", "easy"], qrels, oracle_pool={"medium", "easy"}
    )
    easy, medium, hard = rows
    assert easy["recall@1"] == 0 and medium["recall@1"] == 1
    assert hard["recall@100"] == 0
    assert easy["any_equivalent_hit@1"] == 1
    assert easy["any_equivalent_recall@1"] == pytest.approx(1 / 3)
    assert easy["any_equivalent_recall@5"] == pytest.approx(2 / 3)
    assert hard["oracle_recall_candidates"] == 0


def test_paired_bootstrap_and_self_filter():
    hits = [SearchHit("q", 1, 3.0), SearchHit("b", 2, 2.0), SearchHit("a", 3, 1.0)]
    assert filter_self(hits, "q", 2) == [SearchHit("b", 1, 2.0), SearchHit("a", 2, 1.0)]
    delta, low, high = bootstrap_mean(np.ones(100), 1000, 5)
    assert (delta, low, high) == (1, 1, 1)


def test_resumable_sparse_ranking_store(tmp_path):
    corpus = [
        Document("d1", "algebra x plus one"),
        Document("d2", "geometry circle radius"),
    ]
    queries = [Document("q1", "algebra x"), Document("q2", "circle")]
    config = {
        "retrieval": {
            "query_chunk_size": 1,
            "top_k": 2,
            "word_ngram_range": [1, 1],
            "bm25_k1": 1.2,
            "bm25_b": 0.75,
            "symbolic_candidate_limit": 16,
        }
    }
    runner = FinalRunner(config, corpus, queries, tmp_path, "frozen-toy")
    summary = runner.run_sparse("tfidf_word")
    assert summary["queries"] == 2
    assert runner.store("tfidf_word").all_complete()
    assert runner.run_sparse("tfidf_word") == summary
    chunk = runner.store("tfidf_word").read(0, 1)
    assert frame_hits(chunk)["q1"][0].doc_id == "d1"
    bad = pd.DataFrame(
        {
            "query_id": ["other"],
            "doc_ids": [["d1"]],
            "scores": [[1.0]],
            "latency_ms": [1.0],
        }
    )
    with pytest.raises(ValueError, match="order"):
        runner.store("tfidf_word").write(0, 1, bad)


def test_official_id_markers_do_not_break_zero_score_ties(tmp_path):
    corpus = [Document("x::eq::easy", "alpha"), Document("x::nm::hard", "beta")]
    query = [Document("q", "unseenword")]
    config = {
        "retrieval": {
            "query_chunk_size": 1,
            "top_k": 2,
            "word_ngram_range": [1, 1],
            "bm25_k1": 1.2,
            "bm25_b": 0.75,
            "symbolic_candidate_limit": 16,
        }
    }
    runner = FinalRunner(config, corpus, query, tmp_path, "opaque-test")
    runner.run_sparse("bm25")
    hits = frame_hits(runner.store("bm25").read(0, 1))["q"]
    assert [hit.doc_id for hit in hits] == sorted(
        (doc.doc_id for doc in corpus), key=opaque_id
    )
