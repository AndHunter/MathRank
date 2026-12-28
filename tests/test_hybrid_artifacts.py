"""Integrity checks for the fixed stage-8 candidate and training artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.features.equivalence import canonical_signature
from src.preprocessing.math_parser import parse_problem


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "data/processed/ranking/ranking_corpus.parquet").exists(),
    reason="Stage 8 research Parquet is intentionally excluded from Git",
)


def test_ranking_data_manifest_and_independence():
    folder = ROOT / "data/processed/ranking"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["groups"] == 240
    assert manifest["documents"] == 720
    assert manifest["qrels"] == 240
    assert manifest["candidate_missed_groups"] == 0
    for name, digest in manifest["files"].items():
        assert sha256(folder / name) == digest
    provenance = pd.read_parquet(folder / "ranking_group_provenance.parquet")
    old = pd.read_parquet(ROOT / "data/processed/training/groups.parquet")
    holdout = pd.read_parquet(ROOT / "data/processed/training/holdout_groups.parquet")
    assert not set(provenance.source_task_id) & (
        set(old.source_task_id) | set(holdout.source_task_id)
    )
    assert not set(provenance.source_group_id) & (
        set(old.source_group_id) | set(holdout.source_group_id)
    )
    assert not set(provenance.query_signature) & (
        set(old.query_signature) | set(holdout.query_signature)
    )
    corpus = pd.read_parquet(folder / "ranking_corpus.parquet")
    signatures = {canonical_signature(parse_problem(text)) for text in corpus.text}
    old_pairs = pd.read_parquet(
        ROOT / "data/processed/training/pairs.parquet", columns=["document_signature"]
    )
    assert len(signatures) == len(corpus)
    assert not signatures & set(old_pairs.document_signature.dropna())
    qrels = pd.read_parquet(folder / "ranking_qrels.parquet")
    assert qrels.groupby("query_id").size().eq(1).all()
    assert qrels.verification_method.eq("symbolic_exact").all()


def test_dev_pools_are_fixed_and_models_do_not_see_labels():
    folder = ROOT / "data/processed/ranking"
    train = pd.read_parquet(folder / "ranking_train.parquet")
    assert {"query_id", "document_id", "group_id", "relevance"} <= set(train)
    assert train.groupby("query_id").relevance.sum().ge(1).all()
    manifest = json.loads(
        (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
    )
    assert not set(manifest["train_query_ids"]) & set(manifest["validation_query_ids"])
    for model in manifest["models"]:
        assert sha256(ROOT / model["model_path"]) == model["model_sha256"]
        assert not {
            "query_id",
            "document_id",
            "group_id",
            "relevance",
            "template_family",
            "source_task_id",
        } & set(model["feature_importance"])
    for name, count in (("original_120", 120), ("supplemental_80", 80)):
        frame = pd.read_parquet(folder / f"{name}_features.parquet")
        pool = pd.read_parquet(folder / f"{name}_candidates.parquet")
        assert "relevance" not in frame
        assert frame.query_id.nunique() == count
        assert not frame.duplicated(["query_id", "document_id"]).any()
        assert set(zip(frame.query_id, frame.document_id)) == set(
            zip(pool.query_id, pool.document_id)
        )
        assert frame.groupby("query_id").size().le(200).all()
        assert not set(frame.query_id) & (
            set(manifest["train_query_ids"]) | set(manifest["validation_query_ids"])
        )


def test_saved_reranking_predictions_stay_inside_fixed_pool():
    folder = ROOT / "data/processed/ranking"
    pools = {}
    for dataset_id in ("original_120", "supplemental_80"):
        frame = pd.read_parquet(folder / f"{dataset_id}_candidates.parquet")
        pools[dataset_id] = {
            qid: set(group.document_id) for qid, group in frame.groupby("query_id")
        }
    with (ROOT / "reports/hybrid_predictions.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        if row["system"] in {
            "ranker_text",
            "ranker_all_retrieval",
            "ranker_math",
            "full_hybrid",
        }:
            assert set(row["hits"]) <= pools[row["dataset_id"]][row["query_id"]]
            assert len(row["hits"]) == len(set(row["hits"]))
