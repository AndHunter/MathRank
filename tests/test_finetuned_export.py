"""A selected fine-tuned export must work with existing DenseRetriever."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from src.models.encoder import EncoderSpec
from src.retrieval.base import Document
from src.retrieval.dense import DenseRetriever

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/finetuning_train_manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="Train Stage 7 models first")
def test_finetuned_export_dense_roundtrip(tmp_path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    row = next(
        item for item in manifest["summaries"] if item["dataset_id"] == "A_random"
    )
    export = ROOT / row["export_path"]
    if not (export / "config.json").exists() or not any(
        (export / name).exists() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        pytest.skip("Pinned Stage 7 weights are not included in the repository")
    spec = EncoderSpec(
        model_id="intfloat/multilingual-e5-small",
        revision=manifest["initial_model_revision"],
        family="e5",
        max_length=512,
        batch_size=2,
        device="auto",
        local_path=row["export_path"],
        artifact_sha256=row["export_weights_sha256"],
    )
    model = DenseRetriever(spec, ROOT / "data/model_cache/hub", tmp_path / "embeddings")
    documents = [
        Document("a", "Simplify $x^2+2xy+y^2$."),
        Document("b", "Simplify $x^2+3xy+y^2$."),
    ]
    model.fit(documents)
    hits = model.search("Simplify $(u+v)^2$.", 2)
    assert len(hits) == 2 and {hit.doc_id for hit in hits} == {"a", "b"}
    assert all(np.isfinite(hit.score) for hit in hits)
    path = tmp_path / "index.npz"
    model.save(path)
    loaded = DenseRetriever.load(path)
    restored = loaded.search("Simplify $(u+v)^2$.", 2)
    assert [hit.doc_id for hit in restored] == [hit.doc_id for hit in hits]
    assert np.allclose(
        [hit.score for hit in restored], [hit.score for hit in hits], atol=1e-5
    )
