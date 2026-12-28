"""Published Stage 6 data must preserve its comparison and leakage guarantees."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

BASE = Path(__file__).resolve().parents[1] / "data/processed/training"


@pytest.mark.skipif(
    not (BASE / "groups.parquet").exists() or not (BASE / "pairs.parquet").exists(),
    reason="Build Stage 6 Parquet artifacts first; they are excluded from Git",
)
def test_training_manifest_and_balanced_design():
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = BASE / item["path"]
        assert path.stat().st_size == item["size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    groups = pd.read_parquet(BASE / "groups.parquet")
    holdout = pd.read_parquet(BASE / "holdout_groups.parquet")
    pairs = pd.read_parquet(BASE / "pairs.parquet")
    triplets = pd.read_parquet(BASE / "triplets.parquet")
    assert not set(groups.source_group_id) & set(holdout.source_group_id)
    assert not set(groups.query_signature) & set(holdout.query_signature)
    assert set(pairs.verification_method) == {"symbolic_exact"}
    assert triplets.groupby("dataset_id").group_id.nunique().to_dict() == {
        "A_random": len(groups),
        "B_hard": len(groups),
        "C_mixed": len(groups),
    }
    assert triplets.groupby(["dataset_id", "group_id"]).size().eq(2).all()
    assert (triplets.anchor_signature == triplets.positive_signature).all()
    assert (triplets.anchor_signature != triplets.negative_signature).all()
    anchors = triplets.groupby("group_id")["anchor"].nunique()
    positives = triplets.groupby("group_id")["positive"].nunique()
    assert anchors.eq(1).all() and positives.eq(1).all()


@pytest.mark.skipif(
    not (BASE / "pairs.parquet").exists()
    or not (BASE / "manual_review_queue.parquet").exists(),
    reason="Build Stage 6 Parquet artifacts first; they are excluded from Git",
)
def test_real_review_queue_is_not_supervised():
    pairs = pd.read_parquet(BASE / "pairs.parquet")
    queue = pd.read_parquet(BASE / "manual_review_queue.parquet")
    assert set(queue.review_status) == {"pending"}
    assert set(queue.verification_method) == {"unverified_full_problem"}
    assert not set(queue.candidate_text) & set(pairs.document)
