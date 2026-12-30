"""Checks for the reviewer follow-up metric definitions."""

import numpy as np

from article_followup.scripts.reproduce_diagnostics import (
    metrics,
    paired_binary_ci,
    rank_map,
)


def test_single_publisher_gold_metrics() -> None:
    values = metrics(np.array([0, 1, 5, 11], dtype=int))
    assert values["recall@1"] == 0.25
    assert values["recall@5"] == 0.5
    assert values["recall@10"] == 0.5
    assert values["recall@100"] == 0.75
    assert np.isclose(values["mrr@10"], (1 + 1 / 5) / 4)
    assert np.isclose(values["ndcg@10"], (1 + 1 / np.log2(6)) / 4)


def test_rank_map_and_paired_interval() -> None:
    assert rank_map(["a", "b", "c"]) == {"a": 1, "b": 2, "c": 3}
    first = np.array([1, 0, 5, 11], dtype=int)
    second = np.array([0, 1, 0, 11], dtype=int)
    difference, low, high = paired_binary_ci(first, second)
    assert difference == 0.25
    assert low <= difference <= high
    assert paired_binary_ci(first, second) == (difference, low, high)
