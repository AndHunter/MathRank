"""Run a deterministic, offline retrieval experiment on tiny original examples."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.tfidf import TfidfWordRetriever


def main() -> None:
    corpus = [
        Document("eq", r"Solve $2x+3=11$ for $x$."),
        Document("geom", "Find the area of a triangle with base 4 and height 5."),
        Document("ineq", r"Solve $2x+3<11$ for $x$."),
    ]
    query = r"Find $x$ such that $2x+3=11$."
    for model in (TfidfWordRetriever(), BM25Retriever(), MathAwareBM25Retriever()):
        hits = model.fit(corpus).search(query, 3)
        assert len(hits) == 3
        assert {hit.doc_id for hit in hits} == {row.doc_id for row in corpus}
        assert [hit.rank for hit in hits] == [1, 2, 3]
        assert all(hit.score >= 0 for hit in hits)
        print(f"{type(model).__name__}: {[hit.doc_id for hit in hits]}")


if __name__ == "__main__":
    main()
