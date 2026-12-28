import math

import pytest

from src.evaluation.metrics import query_metrics
from src.retrieval.base import SearchHit


def hits(*ids):
    return [SearchHit(doc_id, rank, 1.0 / rank) for rank, doc_id in enumerate(ids, 1)]


def test_one_relevant_document():
    result = query_metrics(hits("gold", "other"), {"gold": 1})
    assert result["hit@1"] == result["recall@1"] == 1
    assert result["mrr@10"] == result["ndcg@10"] == 1


def test_multiple_relevant_documents():
    result = query_metrics(hits("a", "x", "b"), {"a": 1, "b": 1})
    assert result["hit@1"] == 1
    assert result["recall@1"] == 0.5
    assert result["recall@5"] == 1
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert result["ndcg@10"] == pytest.approx(expected)


def test_missing_relevant_document():
    result = query_metrics(hits("a", "b"), {"gold": 1})
    assert result["hit@1"] == result["recall@100"] == 0
    assert result["mrr@10"] == result["ndcg@10"] == 0


def test_duplicate_results_are_compacted():
    result = query_metrics(hits("a", "a", "gold"), {"gold": 1})
    assert result["first_relevant_rank"] == 2
    assert result["mrr@10"] == 0.5
    assert result["recall@1"] == 0


def test_equal_scores_follow_deterministic_input_ranks():
    tied = [SearchHit("other", 1, 0.5), SearchHit("gold", 2, 0.5)]
    result = query_metrics(tied, {"gold": 1})
    assert result["mrr@10"] == 0.5
    assert result["hit@1"] == 0


def test_empty_qrels_rejected():
    with pytest.raises(ValueError):
        query_metrics(hits("a"), {})
