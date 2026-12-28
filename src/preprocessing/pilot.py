"""Small development pilot with explicit verification provenance."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import sympy as sp


def build_pilot(
    dev_rows: list[dict],
    output: Path,
    review_file: Path,
    seed: int,
    verified_count: int = 24,
    pending_count: int = 20,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    review_file.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    x = sp.symbols("x")
    queries, corpus, verified_qrels, pending_qrels, review = [], [], [], [], []
    controlled_query_expressions = {}
    controlled_doc_expressions = {}
    pairs = [(2 * i + 2, 2 * i + 5) for i in range(verified_count)]
    rng.shuffle(pairs)
    unrelated_pool = [
        (x + 1000 + 3 * j) * (x + 1200 + 5 * j) for j in range(verified_count * 5)
    ]
    rng.shuffle(unrelated_pool)
    for i, (a, b) in enumerate(pairs[:verified_count]):
        original = (x + a) * (x + b)
        equivalent = sp.expand(original)
        near = equivalent + 1
        random_expr = unrelated_pool[i]
        assert sp.simplify(original - equivalent) == 0
        assert sp.simplify(original - near) != 0
        assert sp.simplify(original - random_expr) != 0
        qid = f"algebra_{i:03d}"
        controlled_query_expressions[qid] = original
        queries.append(
            {
                "query_id": qid,
                "source_id": qid,
                "source_type": "controlled_algebra",
                "verification_status": "symbolically_verified",
                "text": f"Simplify the expression ${sp.latex(original)}$.",
            }
        )
        variants = [
            ("positive", equivalent, "Simplify the expression"),
            ("hard_negative", near, "Simplify the expression"),
            ("random_negative", random_expr, "Simplify the expression"),
        ]
        for role, expression, prompt in variants:
            controlled_doc_expressions[f"{qid}::{role}"] = expression
            corpus.append(
                {
                    "doc_id": f"{qid}::{role}",
                    "query_id": qid,
                    "role": role,
                    "source_type": "controlled_algebra",
                    "verification_status": "symbolically_verified",
                    "text": f"{prompt} ${sp.latex(expression)}$.",
                }
            )
        verified_qrels.append(
            {
                "query_id": qid,
                "doc_id": f"{qid}::positive",
                "score": 1,
                "verification_status": "symbolically_verified",
            }
        )
    for qid, query_expression in controlled_query_expressions.items():
        for doc_id, doc_expression in controlled_doc_expressions.items():
            same = sp.Poly(query_expression - doc_expression, x).is_zero
            assert same == (doc_id == f"{qid}::positive"), (qid, doc_id)
    # Olympiad pairs are suggestions for expert review, never scored automatically.
    candidates = [row for row in dev_rows if row["char_len"] >= 80]
    rng.shuffle(candidates)
    candidates = candidates[:pending_count]
    by_topic = {}
    for row in dev_rows:
        for topic in row.get("major_topics") or []:
            by_topic.setdefault(topic, []).append(row)
    for row in candidates:
        qid = f"olympiad_{row['id']}"
        topic = (row.get("major_topics") or [None])[0]
        same_topic = [
            other
            for other in by_topic.get(topic, [])
            if other["id"] != row["id"] and other["group_id"] != row["group_id"]
        ]
        other_topic = [
            other
            for other in dev_rows
            if other["id"] != row["id"]
            and topic not in (other.get("major_topics") or [])
        ]
        if not same_topic or not other_topic:
            continue
        hard = rng.choice(same_topic)
        random_doc = rng.choice(other_topic)
        queries.append(
            {
                "query_id": qid,
                "source_id": row["id"],
                "source_type": "mathnet_dev",
                "verification_status": "manual_pending",
                "text": row["raw_text"],
            }
        )
        docs = [
            ("positive", f"Solve the following problem:\n{row['raw_text']}", row["id"]),
            ("hard_negative", hard["raw_text"], hard["id"]),
            ("random_negative", random_doc["raw_text"], random_doc["id"]),
        ]
        for role, text, source_id in docs:
            corpus.append(
                {
                    "doc_id": f"{qid}::{role}",
                    "query_id": qid,
                    "role": role,
                    "source_type": "mathnet_dev",
                    "verification_status": "manual_pending",
                    "source_id": source_id,
                    "text": text,
                }
            )
        pending_qrels.append(
            {
                "query_id": qid,
                "doc_id": f"{qid}::positive",
                "score": 1,
                "verification_status": "manual_pending",
            }
        )
        review.append(
            {
                "query_id": qid,
                "source_id": row["id"],
                "query_text": row["raw_text"],
                "positive_text": docs[0][1],
                "hard_negative_text": docs[1][1],
                "random_negative_text": docs[2][1],
                "review_status": "pending",
                "reviewer": "",
                "notes": "Verify equivalence and both non-equivalence judgments.",
            }
        )
    with review_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(review[0]) if review else ["query_id"]
        )
        writer.writeheader()
        writer.writerows(review)
    return {
        "queries": queries,
        "corpus": corpus,
        "verified_qrels": verified_qrels,
        "pending_qrels": pending_qrels,
        "manual_review_rows": len(review),
    }


def validate_pilot(pilot: dict) -> None:
    qids = {row["query_id"] for row in pilot["queries"]}
    docs = {row["doc_id"] for row in pilot["corpus"]}
    assert len(qids) == len(pilot["queries"])
    assert len(docs) == len(pilot["corpus"])
    assert all(
        row["query_id"] in qids and row["doc_id"] in docs and row["score"] == 1
        for kind in ("verified_qrels", "pending_qrels")
        for row in pilot[kind]
    )
    assert {row["query_id"] for row in pilot["verified_qrels"]}.isdisjoint(
        row["query_id"] for row in pilot["pending_qrels"]
    )
    roles = {(row["query_id"], row["role"]) for row in pilot["corpus"]}
    assert all(
        (qid, role) in roles
        for qid in qids
        for role in ("positive", "hard_negative", "random_negative")
    )
    assert len(pilot["corpus"]) == 3 * len(qids)
