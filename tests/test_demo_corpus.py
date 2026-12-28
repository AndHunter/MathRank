"""Release corpus is reproducible and unrelated to official qrels."""

import json

from scripts.build_demo_corpus import DEMO, build


def test_release_corpus_is_deterministic_and_attributed():
    target = DEMO / "problems_v1.jsonl"
    before = target.read_bytes()
    assert build() == target
    assert target.read_bytes() == before
    rows = [json.loads(line) for line in before.decode("utf-8").splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 48
    assert all(row["id"].startswith("demo-") for row in rows)
    assert all(row["source"] == "MathRank original demo examples" for row in rows)
    assert all(row["license"] == "CC0-1.0" for row in rows)
