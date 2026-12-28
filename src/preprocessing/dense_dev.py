"""Additional symbolic families and an explicitly incomplete expanded corpus."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import sympy as sp

from .verified_dev import opaque_id, sha256

X, Z, U, V = sp.symbols("x z u v", real=True)
KINDS = (
    "quadratic_roots",
    "absolute_interval",
    "trigonometric_identity",
    "linear_system",
)


def build_dense_dev(
    output: Path,
    mathnet_dev: Path,
    seed: int = 20261225,
    per_kind: int = 20,
    distractors: int = 200,
    original_dev: Path | None = None,
) -> dict:
    rng = random.Random(seed + 4)
    queries, corpus, qrels = [], [], []
    semantic = {}
    for kind in KINDS:
        order = list(range(per_kind))
        rng.shuffle(order)
        for i, j in enumerate(order):
            a, b = 11 + 7 * j, 3 + j
            qid = opaque_id(seed + 4, kind, i, "query")
            family = opaque_id(seed + 4, kind, i, "family")
            if kind == "quadratic_roots":
                r1, r2 = a, a + b
                polynomial = sp.expand((X - r1) * (X - r2))
                query_key = sp.solveset(sp.Eq(polynomial, 0), X, domain=sp.S.Reals)
                positive_key = sp.solveset(
                    sp.Eq((Z - r1) * (Z - r2), 0), Z, domain=sp.S.Reals
                )
                hard_key = sp.solveset(
                    sp.Eq((X - r1) * (X - r2 - 1), 0), X, domain=sp.S.Reals
                )
                random_key = sp.FiniteSet(50000 + j, 60000 + j)
                texts = (
                    f"Solve ${sp.latex(polynomial)}=0$ for real $x$.",
                    f"Determine real roots of $(z-{r1})(z-{r2})=0$.",
                    f"Determine real roots of $(x-{r1})(x-{r2 + 1})=0$.",
                    f"Find real roots of $(x-{50000 + j})(x-{60000 + j})=0$.",
                )
            elif kind == "absolute_interval":
                left, right = a - b, a + b
                query_key = sp.solveset(sp.Abs(X - a) <= b, X, domain=sp.S.Reals)
                positive_key = sp.Interval(left, right)
                hard_key = sp.Interval.open(left, right)
                random_key = sp.Interval(50000 + j, 50010 + j)
                texts = (
                    rf"Find real $x$ such that $|x-{a}|\le {b}$.",
                    rf"Find real $z$ with ${left}\le z\le {right}$.",
                    rf"Find real $x$ with ${left}<x<{right}$.",
                    rf"Find real $x$ with ${50000 + j}\le x\le {50010 + j}$.",
                )
            elif kind == "trigonometric_identity":
                constant = a + b
                query_key = sp.trigsimp(sp.sin(X) ** 2 + sp.cos(X) ** 2 + constant)
                positive_key = sp.Integer(constant + 1)
                hard_key = sp.trigsimp(sp.sin(X) ** 2 + 2 * sp.cos(X) ** 2 + constant)
                random_key = sp.Integer(constant + 1000)
                texts = (
                    rf"Simplify $\sin^2 x+\cos^2 x+{constant}$ for real $x$.",
                    rf"Write the constant expression ${constant + 1}$ in simplest form.",
                    rf"Simplify $\sin^2 x+2\cos^2 x+{constant}$ for real $x$.",
                    rf"Simplify the constant expression ${constant + 1000}$.",
                )
            else:
                r1, r2 = a, b
                s, t = r1 + r2, 2 * r1 - r2
                query_key = sp.linsolve([sp.Eq(X + Z, s), sp.Eq(2 * X - Z, t)], (X, Z))
                positive_key = sp.linsolve(
                    [sp.Eq(3 * U, s + t), sp.Eq(U + V, s)], (U, V)
                )
                hard_key = sp.linsolve(
                    [sp.Eq(X + Z, s), sp.Eq(2 * X - Z, t + 1)], (X, Z)
                )
                random_key = sp.FiniteSet((50000 + j, 60000 + j))
                texts = (
                    rf"Find real $(x,z)$ satisfying $x+z={s}$ and $2x-z={t}$.",
                    rf"Find real $(u,v)$ satisfying $3u={s + t}$ and $u+v={s}$.",
                    rf"Find real $(x,z)$ satisfying $x+z={s}$ and $2x-z={t + 1}$.",
                    rf"Find real $(x,z)$ satisfying $x={50000 + j}$ and $z={60000 + j}$.",
                )
            keys = (query_key, positive_key, hard_key, random_key)
            if keys[0] != keys[1] or keys[0] in keys[2:]:
                raise ValueError(f"Symbolic verification failed: {kind}/{i}")
            queries.append(
                {
                    "query_id": qid,
                    "text": texts[0],
                    "family_id": family,
                    "task_kind": kind,
                    "verification_status": "symbolically_verified",
                }
            )
            semantic[qid] = (kind, keys[0])
            for role, text, key in zip(
                ("positive", "hard_negative", "random_negative"),
                texts[1:],
                keys[1:],
                strict=True,
            ):
                did = opaque_id(seed + 4, kind, i, role)
                corpus.append(
                    {
                        "doc_id": did,
                        "text": text,
                        "family_id": family,
                        "task_kind": kind,
                        "role": role,
                        "verification_status": "symbolically_verified",
                    }
                )
                semantic[did] = (kind, key)
                if role == "positive":
                    qrels.append(
                        {
                            "query_id": qid,
                            "doc_id": did,
                            "score": 1,
                            "verification_status": "symbolically_verified",
                        }
                    )
    gold = {row["query_id"]: row["doc_id"] for row in qrels}
    for query in queries:
        matches = [
            row["doc_id"]
            for row in corpus
            if semantic[row["doc_id"]] == semantic[query["query_id"]]
        ]
        if matches != [gold[query["query_id"]]]:
            raise ValueError("Ambiguous supplemental qrels")
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for name, rows in (
        ("queries.parquet", queries),
        ("corpus.parquet", corpus),
        ("qrels.parquet", qrels),
    ):
        path = output / name
        pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
        files.append(
            {
                "path": name,
                "rows": len(rows),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    # Real MathNet dev problems are *unlabeled distractors*. Never evaluate their
    # relevance automatically; equivalent cases may be hidden among them.
    source = pq.read_table(
        mathnet_dev, columns=["id", "clean_text", "group_id"]
    ).to_pylist()
    seen_groups = set()
    selected = []
    for row in sorted(
        source, key=lambda x: hashlib.sha256((str(seed) + x["id"]).encode()).digest()
    ):
        if not row["clean_text"] or row["group_id"] in seen_groups:
            continue
        seen_groups.add(row["group_id"])
        selected.append(
            {
                "doc_id": hashlib.sha256(
                    ("unlabeled|" + row["id"]).encode()
                ).hexdigest()[:20],
                "text": row["clean_text"],
                "source_type": "independent_mathnet_dev",
                "label_status": "unjudged",
            }
        )
        if len(selected) == distractors:
            break
    if len(selected) != distractors:
        raise ValueError("Not enough independent MathNet dev groups")
    combined = []
    if original_dev is not None:
        combined.extend(
            {
                "doc_id": row["doc_id"],
                "text": row["text"],
                "source_type": "stage3_controlled",
                "label_status": "verified",
            }
            for row in pq.read_table(original_dev / "corpus.parquet").to_pylist()
        )
    combined.extend(
        {
            "doc_id": row["doc_id"],
            "text": row["text"],
            "source_type": "stage4_controlled",
            "label_status": "verified",
        }
        for row in corpus
    )
    combined.extend(selected)
    if len({row["doc_id"] for row in combined}) != len(combined):
        raise ValueError("Expanded corpus contains duplicate IDs")
    extended_path = output / "expanded_corpus_unjudged.parquet"
    pq.write_table(pa.Table.from_pylist(combined), extended_path, compression="zstd")
    files.append(
        {
            "path": extended_path.name,
            "rows": len(combined),
            "size": extended_path.stat().st_size,
            "sha256": sha256(extended_path),
        }
    )
    manifest = {
        "seed": seed,
        "per_kind": per_kind,
        "new_task_kinds": list(KINDS),
        "verification": "symbolic for controlled qrels; MathNet distractors unjudged",
        "expanded_corpus_qrels_complete": False,
        "files": files,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
