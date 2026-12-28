"""Symbolically checked, independent development retrieval benchmark."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import sympy as sp

X, Z = sp.symbols("x z", real=True)
KINDS = ("expansion", "linear_equation", "rational_domain", "linear_inequality")


def opaque_id(seed: int, kind: str, i: int, role: str) -> str:
    value = f"{seed}|{kind}|{i}|{role}".encode()
    return hashlib.sha256(value).hexdigest()[:20]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_verified_dev(output: Path, seed: int = 20261225, per_kind: int = 30) -> dict:
    """Produce 4*per_kind queries, each with exactly one verified positive."""
    rng = random.Random(seed)
    queries, corpus, qrels = [], [], []
    semantic = {}
    for kind in KINDS:
        order = list(range(per_kind))
        rng.shuffle(order)
        for i, j in enumerate(order):
            a, b = 7 + 3 * j, 101 + 5 * j
            root = 1000 + 100 * j
            qid = opaque_id(seed, kind, i, "query")
            family = opaque_id(seed, kind, i, "family")
            if kind == "expansion":
                original = (X + a) * (X + b)
                positive = sp.expand((Z + a) * (Z + b)).subs(Z, X)
                hard = (X + a) * (X + b + 1)
                random_expr = (X + 10000 + j) * (X + 20000 + j)
                texts = (
                    rf"Expand $(x+{a})(x+{b})$.",
                    rf"Write as a polynomial in $z$: ${sp.latex(sp.expand((Z + a) * (Z + b)))}$.",
                    rf"Expand $(x+{a})(x+{b + 1})$.",
                    rf"Expand $(x+{10000 + j})(x+{20000 + j})$.",
                )
                keys = [
                    sp.expand(expr) for expr in (original, positive, hard, random_expr)
                ]
                assert keys[0] == keys[1] and keys[0] not in keys[2:]
            elif kind == "linear_equation":
                c = a * root + b
                query_eq = sp.Eq(a * X + b, c)
                positive_eq = sp.Eq(a * Z, c - b)
                hard_eq = sp.Eq(a * X + b, c + 1)
                random_eq = sp.Eq(X, 50000 + j)
                keys = [
                    sp.solveset(eq, variable, domain=sp.S.Reals)
                    for eq, variable in (
                        (query_eq, X),
                        (positive_eq, Z),
                        (hard_eq, X),
                        (random_eq, X),
                    )
                ]
                assert keys[0] == keys[1] and keys[0] not in keys[2:]
                texts = (
                    rf"Solve for $x$: ${a}x+{b}={c}$.",
                    rf"Determine all $z$ satisfying ${a}z={c - b}$.",
                    rf"Solve for $x$: ${a}x+{b}={c + 1}$.",
                    rf"Solve for $x$: $x={50000 + j}$.",
                )
            elif kind == "rational_domain":
                query_expr = sp.cancel((X + a) * (X + b) / (X + a))
                positive_expr = (Z + b).subs(Z, X)
                hard_expr = X + b
                random_expr = X + 10000 + j
                keys = [
                    (sp.simplify(expr), excluded)
                    for expr, excluded in (
                        (query_expr, -a),
                        (positive_expr, -a),
                        (hard_expr, a),
                        (random_expr, -(10000 + j)),
                    )
                ]
                assert keys[0] == keys[1] and keys[0] not in keys[2:]
                texts = (
                    rf"Simplify $\frac{{(x+{a})(x+{b})}}{{x+{a}}}$ for $x\ne -{a}$.",
                    rf"For $z\ne -{a}$, simplify $z+{b}$.",
                    rf"Simplify $x+{b}$ for $x\ne {a}$.",
                    rf"Simplify $x+{10000 + j}$ for $x\ne -{10000 + j}$.",
                )
            else:
                c = a * root + b
                keys = [
                    sp.Interval(root, sp.oo),
                    sp.Interval(root, sp.oo),
                    sp.Interval.open(root, sp.oo),
                    sp.Interval(50000 + j, sp.oo),
                ]
                assert sp.reduce_inequalities([a * X + b >= c], X).equals(X >= root)
                assert keys[0] == keys[1] and keys[0] not in keys[2:]
                texts = (
                    rf"Solve ${a}x+{b}\ge {c}$ over the real numbers.",
                    rf"Find all real $z$ with $z\ge {root}$.",
                    rf"Solve ${a}x+{b}>{c}$ over the real numbers.",
                    rf"Find all real $x$ with $x\ge {50000 + j}$.",
                )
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
                doc_id = opaque_id(seed, kind, i, role)
                corpus.append(
                    {
                        "doc_id": doc_id,
                        "text": text,
                        "family_id": family,
                        "task_kind": kind,
                        "role": role,
                        "verification_status": "symbolically_verified",
                    }
                )
                semantic[doc_id] = (kind, key)
                if role == "positive":
                    qrels.append(
                        {
                            "query_id": qid,
                            "doc_id": doc_id,
                            "score": 1,
                            "verification_status": "symbolically_verified",
                        }
                    )
    # Validate labels against the entire corpus, not just each generated triple.
    corpus_ids = [row["doc_id"] for row in corpus]
    gold = {row["query_id"]: row["doc_id"] for row in qrels}
    for query in queries:
        qid = query["query_id"]
        same = [did for did in corpus_ids if semantic[did] == semantic[qid]]
        if same != [gold[qid]]:
            raise ValueError(f"Ambiguous controlled qrels for {qid}: {same}")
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
    manifest = {
        "format_version": 1,
        "seed": seed,
        "per_kind": per_kind,
        "task_kinds": list(KINDS),
        "verification": "symbolic; not expert Olympiad labels",
        "files": files,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
