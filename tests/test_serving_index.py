"""Index compatibility, checksums and data provenance."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import joblib
import pytest
import yaml

from src.serving.config import ROOT, load_settings
from src.serving.indexing import (
    build_index,
    index_folder,
    index_spec,
    load_corpus,
    load_index,
    sha256_file,
)


@pytest.fixture
def demo_settings(tmp_path):
    values = copy.deepcopy(load_settings().values)
    values["corpus"]["path"] = str(tmp_path / "corpus.jsonl")
    values["index"]["root"] = str(tmp_path / "indices")
    (tmp_path / "corpus.jsonl").write_bytes(
        (ROOT / "data/demo/problems.jsonl").read_bytes()
    )
    config = tmp_path / "production.yaml"
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    return load_settings(config)


def test_versioned_index_cache_and_search(demo_settings):
    first = build_index(demo_settings, "math_bm25")
    second = build_index(demo_settings, "math_bm25")
    assert first == second
    docs, _, corpus_sha = load_corpus(demo_settings)
    loaded = load_index(demo_settings, "math_bm25", docs, corpus_sha)
    assert loaded.manifest["version"] == first["version"]
    assert len(loaded.model.search("Solve $2x+3=11$", 5)) == 5
    assert first["spec"]["parameters"]["normalize_notation"] is True
    assert first["spec"]["parameters"]["canonicalize_variables"] is False


def test_corrupt_index_rejected_before_deserialization(demo_settings):
    build_index(demo_settings, "math_bm25")
    docs, _, corpus_sha = load_corpus(demo_settings)
    artifact = index_folder(demo_settings, "math_bm25", corpus_sha) / "index.joblib"
    artifact.write_bytes(b"not a trusted pickle")
    with pytest.raises(ValueError, match="checksum"):
        load_index(demo_settings, "math_bm25", docs, corpus_sha)


def test_corpus_change_requires_new_index(demo_settings):
    old = build_index(demo_settings, "math_bm25")
    corpus = demo_settings.corpus_path
    corpus.write_text(
        corpus.read_text(encoding="utf-8")
        + json.dumps(
            {
                "id": "new-original",
                "text": "Find x if x+1=5.",
                "source": "MathRank original demo examples",
                "license": "CC0-1.0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    docs, _, corpus_sha = load_corpus(demo_settings)
    with pytest.raises(FileNotFoundError, match="Compatible index unavailable"):
        load_index(demo_settings, "math_bm25", docs, corpus_sha)
    assert build_index(demo_settings, "math_bm25")["version"] != old["version"]


def test_model_parameters_checked_even_when_file_hash_matches_manifest(demo_settings):
    build_index(demo_settings, "math_bm25")
    docs, _, corpus_sha = load_corpus(demo_settings)
    folder = index_folder(demo_settings, "math_bm25", corpus_sha)
    artifact = folder / "index.joblib"
    model = joblib.load(artifact)
    model.k1 = 9.0
    joblib.dump(model, artifact, compress=3)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files_sha256"]["index.joblib"] = sha256_file(artifact)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="parameters mismatch"):
        load_index(demo_settings, "math_bm25", docs, corpus_sha)


def test_corpus_schema_rejects_qrels(demo_settings):
    demo_settings.corpus_path.write_text(
        json.dumps(
            {
                "id": "demo",
                "text": "Solve x=1.",
                "source": "original",
                "license": "CC0-1.0",
                "qrels": {"demo": 1},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected id,text,source,license"):
        load_corpus(demo_settings)


def test_frozen_encoder_snapshot_checksum_is_pinned(demo_settings, tmp_path):
    values = demo_settings.values["methods"]["e5"]
    values["model_cache"] = str(tmp_path / "model_cache")
    snapshot = (
        tmp_path
        / "model_cache"
        / "models--intfloat--multilingual-e5-small"
        / "snapshots"
        / values["revision"]
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"changed weights")
    _, _, corpus_sha = load_corpus(demo_settings)
    with pytest.raises(ValueError, match="Pinned E5 checkpoint hash mismatch"):
        index_spec(demo_settings, "e5", corpus_sha)


def test_symbolic_artifact_reproducible_across_processes(demo_settings, tmp_path):
    checksums = []
    versions = []
    for number in (1, 2):
        values = copy.deepcopy(demo_settings.values)
        root = tmp_path / f"build_{number}"
        values["index"]["root"] = str(root)
        config = tmp_path / f"config_{number}.yaml"
        config.write_text(yaml.safe_dump(values), encoding="utf-8")
        environment = os.environ.copy()
        environment.pop("PYTHONHASHSEED", None)
        subprocess.run(
            [
                sys.executable,
                "scripts/build_index.py",
                "--config",
                str(config),
                "--method",
                "symbolic",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        manifest_path = next((root / "symbolic").glob("*/manifest.json"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checksums.append(manifest["files_sha256"]["index.joblib"])
        versions.append(manifest["version"])
        assert manifest["spec"]["python_hash_seed"] == "0"
    assert checksums[0] == checksums[1]
    assert versions[0] == versions[1]
