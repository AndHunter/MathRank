"""Validate two independent reviews and export only agreed pilot labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"equivalent", "non_equivalent", "uncertain"}
METHODS = {"same", "different", "uncertain"}


def family_splits(families: list[str]) -> dict[str, str]:
    unique = sorted(
        set(families),
        key=lambda family: hashlib.sha256(
            f"mathrank-independent-v1:{family}".encode()
        ).hexdigest(),
    )
    n = len(unique)
    if n < 3:
        raise ValueError("At least three independent families are required")
    train_end = min(n - 2, max(1, round(0.6 * n)))
    dev_end = min(n - 1, train_end + max(1, round(0.2 * n)))
    return {
        family: "train" if index < train_end else "dev" if index < dev_end else "test"
        for index, family in enumerate(unique)
    }


def validate_review(review: dict, queue: dict) -> dict[tuple[str, str], dict]:
    if review.get("queue_version") != queue["version"]:
        raise ValueError("Queue version mismatch")
    if not review.get("reviewer_id"):
        raise ValueError("Missing reviewer ID")
    expected = {
        (q["query_id"], c["document_id"])
        for q in queue["queries"]
        for c in q["candidates"]
    }
    rows = review.get("reviews")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Incomplete review")
    indexed = {(r["query_id"], r["document_id"]): r for r in rows}
    if set(indexed) != expected or len(indexed) != len(rows):
        raise ValueError("Missing, duplicate, or foreign pair")
    for row in rows:
        if (
            row.get("equivalence") not in LABELS
            or row.get("method_similarity") not in METHODS
        ):
            raise ValueError("Invalid label")
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("Each label needs a reason")
    return indexed


def agreement(left: dict, right: dict, key: str, categories: set[str]) -> dict:
    ids = sorted(left)
    observed = sum(left[i][key] == right[i][key] for i in ids) / len(ids)
    p_left = {c: sum(left[i][key] == c for i in ids) / len(ids) for c in categories}
    p_right = {c: sum(right[i][key] == c for i in ids) / len(ids) for c in categories}
    chance = sum(p_left[c] * p_right[c] for c in categories)
    kappa = (observed - chance) / (1 - chance) if chance < 1 else None
    return {"observed": observed, "cohen_kappa": kappa, "pairs": len(ids)}


def export(queue: dict, first: dict, second: dict) -> dict:
    if first.get("reviewer_id") == second.get("reviewer_id"):
        raise ValueError("Independent reviews require different reviewer IDs")
    left = validate_review(first, queue)
    right = validate_review(second, queue)
    eligible, adjudication, qrels = [], [], []
    splits = family_splits([q["family_id"] for q in queue["queries"]])
    for query in queue["queries"]:
        qid = query["query_id"]
        ids = [(qid, c["document_id"]) for c in query["candidates"]]
        disputed = [
            pair
            for pair in ids
            if left[pair]["equivalence"] != right[pair]["equivalence"]
            or left[pair]["method_similarity"] != right[pair]["method_similarity"]
            or left[pair]["equivalence"] == "uncertain"
            or left[pair]["method_similarity"] == "uncertain"
        ]
        if disputed:
            adjudication.extend(
                {
                    "query_id": qid,
                    "document_id": pair[1],
                    "first": left[pair],
                    "second": right[pair],
                }
                for pair in disputed
            )
            continue
        positive = [
            pair[1] for pair in ids if left[pair]["equivalence"] == "equivalent"
        ]
        if not positive:
            adjudication.append({"query_id": qid, "issue": "no agreed positive"})
            continue
        split = splits[query["family_id"]]
        eligible.append(
            {
                "query_id": qid,
                "family_id": query["family_id"],
                "split": split,
                "candidate_ids": [pair[1] for pair in ids],
            }
        )
        qrels.extend(
            {"query_id": qid, "document_id": doc_id, "relevance": 1, "split": split}
            for doc_id in positive
        )
    return {
        "queue_version": queue["version"],
        "status": "dual_review_agreement_only",
        "reviewers": [first["reviewer_id"], second["reviewer_id"]],
        "equivalence_agreement": agreement(left, right, "equivalence", LABELS),
        "method_agreement": agreement(left, right, "method_similarity", METHODS),
        "eligible_queries": eligible,
        "qrels": qrels,
        "adjudication": adjudication,
        "note": "Qrels are valid only within each query's fixed judged candidate_ids, not a global open corpus.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_1", type=Path)
    parser.add_argument("review_2", type=Path)
    parser.add_argument(
        "--queue", type=Path, default=ROOT / "data/annotation/pilot_v0.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/annotation/confirmed/pilot_v0_export.json",
    )
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    first = json.loads(args.review_1.read_text(encoding="utf-8"))
    second = json.loads(args.review_2.read_text(encoding="utf-8"))
    result = export(queue, first, second)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"Eligible queries: {len(result['eligible_queries'])}; adjudication items: {len(result['adjudication'])}"
    )


if __name__ == "__main__":
    main()
