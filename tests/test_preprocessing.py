import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing.leakage import CandidateIndex  # noqa: E402
from src.preprocessing.pilot import build_pilot, validate_pilot  # noqa: E402
from src.preprocessing.text import (
    clean_markdown,
    features,
    formula_signature,
    formulas,
    match_text,
    normalize_unicode_space,
    year_from_competition,
)  # noqa: E402


def test_math_symbols_and_latex_survive_cleaning():
    raw = "# Task\r\nLet  $a  \\leq  b$\u00a0and $x≠y$.\r\n![figure](a.png)"
    clean = clean_markdown(raw)
    assert "$a \\leq b$" in clean
    assert "$x≠y$" in clean
    assert "[image: figure]" in clean
    assert normalize_unicode_space("x ≤ y\u00a0") == "x ≤ y"
    assert "\\leq" in match_text(raw)


def test_formula_extraction_keeps_distinct_delimiters():
    value = r"Find $x^2=1$ and $$\frac{a}{b}\geq 2$$; also \(u+v\) and \[\sqrt{n}\]."
    found = formulas(value)
    assert len(found) == 4
    assert [item["display"] for item in found] == [
        "inline",
        "display",
        "inline",
        "display",
    ]
    assert formula_signature(" x ^ 2 = 1 ") == "x^2=1"
    extracted = features(value)
    assert extracted["formula_count"] == 4
    assert "fraction" in extracted["formula_types"]
    assert "relation" in extracted["formula_types"]
    assert year_from_competition("APMO 2016 Final") == 2016
    assert year_from_competition("APMO Final") is None


def test_index_finds_normalized_and_rare_formula_candidates():
    rows = [
        {
            "id": "family1::orig",
            "family_id": "family1",
            "raw_text": "A  $x^{2}+13y=42$",
            "match_text": "a $x^{2}+13y=42$",
            "formulas": ["x^{2}+13y=42"],
        },
        {
            "id": "family2::orig",
            "family_id": "family2",
            "raw_text": "Unrelated triangle task",
            "match_text": "unrelated triangle task",
            "formulas": [],
        },
    ]
    index = CandidateIndex(rows)
    query = {
        "id": "other",
        "raw_text": "B  $x^{2}+13y=42$",
        "match_text": "b $x^{2}+13y=42$",
        "formulas": ["x^{2}+13y=42"],
    }
    assert "rare_formula" not in index.find(query)
    query["raw_text"] = "A  $x^{2}+13y=42$"
    query["match_text"] = "a $x^{2}+13y=42$"
    assert index.find(query)["exact_text"][0] == 0


def test_index_returns_all_links_for_group_closure():
    rows = [
        {
            "id": str(i),
            "raw_text": "same problem text",
            "match_text": "same problem text",
            "formulas": [],
        }
        for i in range(3)
    ]
    links = CandidateIndex(rows).find_all(rows[0], same_index=0)
    assert {i for reason, i, _ in links if reason == "exact_text"} == {1, 2}


def test_pilot_separates_verified_and_pending(tmp_path):
    dev = [
        {
            "id": f"row{i}",
            "group_id": f"g{i}",
            "char_len": 100,
            "major_topics": ["Algebra" if i % 2 else "Geometry"],
            "raw_text": f"Find all values in task number {i}. " * 4,
        }
        for i in range(10)
    ]
    pilot = build_pilot(
        dev,
        tmp_path / "pilot",
        tmp_path / "review.csv",
        seed=13,
        verified_count=24,
        pending_count=4,
    )
    validate_pilot(pilot)
    assert len(pilot["verified_qrels"]) == 24
    assert len(pilot["pending_qrels"]) == 4
    assert all(
        row["verification_status"] == "symbolically_verified"
        for row in pilot["verified_qrels"]
    )
    assert all(
        row["verification_status"] == "manual_pending" for row in pilot["pending_qrels"]
    )
    assert (tmp_path / "review.csv").exists()


def test_prepared_splits_and_qrels_are_disjoint():
    processed = Path(__file__).resolve().parents[1] / "data/processed"
    if not (processed / "mathnet_all.parquet").exists():
        pytest.skip("Run scripts/prepare_data.py to create integration artifacts")
    table = pq.read_table(
        processed / "mathnet_all.parquet",
        columns=["id", "group_id", "split", "leakage_reasons"],
    ).to_pylist()
    groups = {
        name: {row["group_id"] for row in table if row["split"] == name}
        for name in ("train", "dev", "excluded")
    }
    assert groups["train"].isdisjoint(groups["dev"] | groups["excluded"])
    assert groups["dev"].isdisjoint(groups["excluded"])
    assert all(
        not row["leakage_reasons"] for row in table if row["split"] in {"train", "dev"}
    )
    qrels = pq.read_table(processed / "retrieve_qrels.parquet").to_pylist()
    query_ids = set(
        pq.read_table(processed / "retrieve_queries.parquet", columns=["id"])[
            "id"
        ].to_pylist()
    )
    corpus_ids = set(
        pq.read_table(processed / "retrieve_corpus.parquet", columns=["id"])[
            "id"
        ].to_pylist()
    )
    assert all(
        row["query_id"] in query_ids and row["doc_id"] in corpus_ids for row in qrels
    )
    assert len({(row["query_id"], row["tier"]) for row in qrels}) == len(qrels)
