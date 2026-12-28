"""Stage 7 published comparison keeps data and selection boundaries intact."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/finetuning_manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="Evaluate Stage 7 first")
def test_finetuning_outputs_and_selection():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in manifest["outputs"].items():
        assert (
            hashlib.sha256((ROOT / "reports" / name).read_bytes()).hexdigest()
            == expected
        )
    results = pd.read_csv(ROOT / "reports/finetuning_results.csv")
    assert len(results) == 12
    assert set(results.dataset_id) == {"original_120", "supplemental_80", "holdout_80"}
    assert set(results.model_id) == {"frozen_e5", "A_random", "B_hard", "C_mixed"}
    dev = results[results.dataset_id.isin(["original_120", "supplemental_80"])]
    selected = dev.groupby("model_id")["mrr@10"].mean().idxmax()
    choice = json.loads(
        (ROOT / "reports/selected_encoder.json").read_text(encoding="utf-8")
    )
    assert choice["model_id"] == selected == manifest["selected_encoder"]
    assert choice["holdout_used_for_selection"] is False
    per_query = pd.read_csv(ROOT / "reports/finetuning_per_query.csv")
    for dataset_id, frame in per_query.groupby("dataset_id"):
        query_sets = [set(sub.query_id) for _, sub in frame.groupby("model_id")]
        assert all(ids == query_sets[0] for ids in query_sets)


@pytest.mark.skipif(not MANIFEST.exists(), reason="Evaluate Stage 7 first")
def test_frozen_e5_matches_stage4_control():
    stage4 = pd.read_csv(ROOT / "reports/dense_results.csv")
    current = pd.read_csv(ROOT / "reports/finetuning_results.csv")
    for dataset_id in ["original_120", "supplemental_80"]:
        old = stage4[
            (stage4.dataset_id == dataset_id) & (stage4.model_id == "e5_raw")
        ].iloc[0]
        new = current[
            (current.dataset_id == dataset_id) & (current.model_id == "frozen_e5")
        ].iloc[0]
        for metric in [
            "hit@1",
            "recall@5",
            "recall@10",
            "recall@100",
            "mrr@10",
            "ndcg@10",
        ]:
            assert abs(old[metric] - new[metric]) < 1e-10
