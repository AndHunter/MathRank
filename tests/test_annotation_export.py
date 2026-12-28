"""The review exporter must never create unverified relevance labels."""

import json
from pathlib import Path

import pytest

from scripts.export_annotations import export, split_for_family

ROOT = Path(__file__).resolve().parents[1]


def reviewed_queue():
    queue = json.loads(
        (ROOT / "data/annotation/pilot_v0.json").read_text(encoding="utf-8")
    )
    rows = []
    for query in queue["queries"]:
        for index, candidate in enumerate(query["candidates"]):
            rows.append(
                {
                    "query_id": query["query_id"],
                    "document_id": candidate["document_id"],
                    "equivalence": "equivalent" if index == 0 else "non_equivalent",
                    "method_similarity": "same" if index < 2 else "different",
                    "reason": "Fixture label for exporter test only",
                }
            )
    return queue, {
        "queue_version": queue["version"],
        "reviewer_id": "alice",
        "reviews": rows,
    }


def test_export_requires_two_complete_independent_reviews():
    queue, first = reviewed_queue()
    with pytest.raises(ValueError, match="different reviewer"):
        export(queue, first, first)
    second = {**first, "reviewer_id": "bob", "reviews": first["reviews"][:-1]}
    with pytest.raises(ValueError, match="Incomplete"):
        export(queue, first, second)


def test_disagreement_excludes_entire_query_from_qrels():
    queue, first = reviewed_queue()
    second = json.loads(json.dumps({**first, "reviewer_id": "bob"}))
    second["reviews"][0]["equivalence"] = "non_equivalent"
    result = export(queue, first, second)
    assert len(result["eligible_queries"]) == len(queue["queries"]) - 1
    assert not any(row["query_id"] == "q01" for row in result["qrels"])
    assert result["adjudication"][0]["query_id"] == "q01"
    assert {row["split"] for row in result["qrels"]} <= {"train", "dev", "test"}
    assert split_for_family("linear_system") == split_for_family("linear_system")
