import numpy as np
import pytest

from src.evaluation.benchmark import load_verified_dev
from src.preprocessing.math_tokenizer import MathTokenizer
from src.preprocessing.verified_dev import build_verified_dev
from src.retrieval.base import Document, rank_scores
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.tfidf import TfidfCharRetriever, TfidfWordRetriever


def test_math_tokenizer_preserves_semantic_signs_and_structure():
    tokenize = MathTokenizer(normalize_notation=True, canonicalize_variables=False)
    plus = tokenize(r"Solve $x^2+\frac{1}{y}\leq 3$ for $x\ne 0$.")
    minus = tokenize(r"Solve $x^2-\frac{1}{y}>3$ for $x=0$.")
    assert "M:OP:+" in plus and "M:OP:-" in minus
    assert "M:OP:^" in plus and "M:CMD:frac" in plus
    assert "M:REL:<=" in plus
    assert "M:REL:!=" in plus and "M:REL:>" in minus
    assert plus != minus
    assert MathTokenizer(True, False)(r"$x\leq 2$") == MathTokenizer(True, False)(
        "$x≤ 2$"
    )
    assert MathTokenizer(True, True)("$x+y=3$") == MathTokenizer(True, True)("$a+b=3$")
    assert MathTokenizer(False, False)(r"$x\leq 2$") != MathTokenizer(False, False)(
        "$x≤ 2$"
    )


@pytest.mark.parametrize(
    "model",
    [
        TfidfWordRetriever((1, 1)),
        TfidfCharRetriever((3, 5)),
        BM25Retriever(),
        MathAwareBM25Retriever(),
    ],
)
def test_fit_search_save_load_roundtrip(model, tmp_path):
    docs = [
        Document("d2", "Solve $x+1=2$ for x."),
        Document("d1", "Find the area of a triangle."),
        Document("d3", "Solve $x-1=2$ for x."),
    ]
    model.fit(docs)
    hits = model.search("Solve $x+1=2$ for x.", 3)
    assert 1 <= len(hits) <= 3
    assert "d2" in {hit.doc_id for hit in hits}
    assert len({hit.doc_id for hit in hits}) == len(hits)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    path = tmp_path / "model.joblib"
    model.save(path)
    assert type(model).load(path).search("Solve $x+1=2$ for x.", 3) == hits


def test_equal_scores_use_opaque_id_tie_break():
    hits = rank_scores(np.array([1.0, 1.0, 1.0]), ["z", "a", "m"], 3)
    assert [hit.doc_id for hit in hits] == ["a", "m", "z"]
    assert [hit.doc_id for hit in rank_scores(np.array([0.0, 0.0]), ["b", "a"], 2)] == [
        "a",
        "b",
    ]
    assert [
        hit.doc_id
        for hit in rank_scores(np.array([-0.5, 0.0, -0.5]), ["z", "b", "a"], 3)
    ] == ["b", "a", "z"]
    assert len(rank_scores(np.array([0.0, 0.0]), ["b", "a"], 100)) == 2


def test_verified_dev_has_120_unique_families_and_valid_qrels(tmp_path):
    manifest = build_verified_dev(tmp_path, seed=7, per_kind=30)
    docs, queries, qrels = load_verified_dev(tmp_path)
    assert len(queries) == 120 and len(docs) == 360
    assert len(qrels) == 120
    assert manifest["verification"].startswith("symbolic")
    assert len({row["family_id"] for row in queries}) == 120
