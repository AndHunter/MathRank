"""Integrity checks for the frozen final article audit inputs."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from article_followup.scripts import reproduce_diagnostics
from article_followup.scripts.export_rankings import source_rows
from article_followup.scripts.verify_public_sample import main as verify_public_sample

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"


def test_catboost_trial_interpretations() -> None:
    trials = pd.read_csv(OUT / "ranker_loss_trials.csv")
    choices = pd.read_csv(OUT / "ranker_loss_selection.csv")
    assert len(trials) == 6
    assert set(trials.loss) == {"YetiRank", "PairLogit"}
    assert trials.groupby("loss").feature_variant.nunique().eq(3).all()
    assert len(choices) == 4
    actual = choices[choices.is_executed_rule].iloc[0]
    assert actual.variant_count == 3
    assert actual.winner_by_code_tie_break == "PairLogit"
    ambiguous = choices[
        (choices.variant_count == 2)
        & (choices.variants == "all_retrieval_no_pair_math+with_math")
    ].iloc[0]
    assert (
        ambiguous.yeti_rank_sum_mrr_at_10 == ambiguous.pair_logit_sum_mrr_at_10 == 2.0
    )
    assert ambiguous.winner_by_code_tie_break == "YetiRank"


def test_speed_sample_and_failure_partition() -> None:
    protocol = json.loads((OUT / "speed_protocol.json").read_text(encoding="utf-8"))
    assert (
        len(protocol["timed_query_ids"])
        == len(set(protocol["timed_query_ids"]))
        == 1000
    )
    assert len(protocol["warmup_query_ids"]) == 50
    assert not set(protocol["timed_query_ids"]) & set(protocol["warmup_query_ids"])
    assert all(
        set(order) == set(protocol["methods"])
        for order in protocol["method_order_by_run"]
    )
    partition = pd.read_csv(OUT / "hybrid_failure_breakdown.csv")
    assert partition.queries.tolist() == [9005, 437, 4926, 632]
    assert partition.queries.sum() == 15000


def test_text_free_ranking_export_schema() -> None:
    frame = pd.DataFrame(
        [{"query_id": "q", "doc_ids": ["a", "b"], "scores": [2.0, 1.0]}]
    )
    assert list(source_rows(frame, "bm25")) == [("q", "a", 1, 2.0), ("q", "b", 2, 1.0)]
    pool = pd.DataFrame(
        [{"query_id": "q", "candidates_json": '[{"doc_id":"b","rrf_score":0.4}]'}]
    )
    assert list(source_rows(pool, "fixed_candidates")) == [("q", "b", 1, 0.4)]


def test_frozen_sample_survives_git_line_endings(tmp_path: Path, monkeypatch) -> None:
    sample = [f"q{i}" for i in range(100)]
    lf = (json.dumps(sample, indent=2) + "\n").encode()
    crlf = lf.replace(b"\n", b"\r\n")
    (tmp_path / "sample_ids.json").write_bytes(lf)
    (tmp_path / "sampling_plan.json").write_text(
        json.dumps({"sample_sha256": hashlib.sha256(crlf).hexdigest()}),
        encoding="utf-8",
    )
    monkeypatch.setattr(reproduce_diagnostics, "OUT", tmp_path)
    assert reproduce_diagnostics.frozen_sample() == set(sample)


def test_published_sample_rankings_have_unique_ranks() -> None:
    verify_public_sample()
