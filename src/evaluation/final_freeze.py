"""Immutable experiment lock checked before opening official benchmark text."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version

import psutil
import torch
import yaml

from src.evaluation.final_runner import ROOT, load_config, sha256

CODE_FILES = (
    "configs/final_benchmark.yaml",
    "src/evaluation/final_runner.py",
    "src/evaluation/final_freeze.py",
    "src/retrieval/base.py",
    "src/retrieval/bm25.py",
    "src/retrieval/tfidf.py",
    "src/retrieval/symbolic.py",
    "src/retrieval/vector_index.py",
    "src/retrieval/fusion.py",
    "src/features/ranking_features.py",
    "src/features/equivalence.py",
    "src/preprocessing/math_parser.py",
    "src/preprocessing/math_tokenizer.py",
    "src/models/encoder.py",
    "src/ranking/symbolic_confidence.py",
    "scripts/run_final_benchmark.py",
    "scripts/analyze_final_results.py",
    "scripts/freeze_final_benchmark.py",
    "docs/research_hypotheses.md",
    "docs/evaluation_protocol.md",
    "docs/final_benchmark_protocol.md",
)


def _raw_files(config: dict) -> dict[str, str]:
    benchmark = config["benchmark"]
    names = [benchmark["corpus"], benchmark["queries"], *benchmark["qrels"].values()]
    data_manifest = json.loads(
        (ROOT / "data/manifest.json").read_text(encoding="utf-8")
    )
    recorded = {
        "data/raw/" + row["local_path"].replace("\\", "/"): row["sha256"]
        for row in data_manifest["files"]
        if row["repo"] == benchmark["dataset"]
    }
    output = {}
    for name in names:
        digest = sha256(ROOT / name)
        if recorded.get(name) != digest:
            raise ValueError(f"Raw benchmark checksum mismatch: {name}")
        output[name] = digest
    return output


def build_freeze() -> dict:
    config = load_config()
    data_manifest = json.loads(
        (ROOT / "data/manifest.json").read_text(encoding="utf-8")
    )
    if (
        data_manifest["sources"][config["benchmark"]["dataset"]]["revision"]
        != config["benchmark"]["revision"]
    ):
        raise ValueError("Benchmark revision differs from downloaded manifest")
    selected_encoder = json.loads(
        (ROOT / "reports/selected_encoder.json").read_text(encoding="utf-8")
    )
    if (
        selected_encoder["model_id"] != "C_mixed"
        or selected_encoder["holdout_used_for_selection"]
    ):
        raise ValueError("Stage-7 encoder selection changed")
    stage8_config = yaml.safe_load(
        (ROOT / "configs/ranking.yaml").read_text(encoding="utf-8")
    )
    for key in ("source_k", "rrf_k"):
        if config["hybrid"][key] != stage8_config["candidate"][key]:
            raise ValueError(f"Hybrid {key} differs from stage 8")
    if config["hybrid"]["candidate_budget"] != stage8_config["candidate"]["budget"]:
        raise ValueError("Hybrid candidate budget differs from stage 8")
    stage7 = json.loads(
        (ROOT / "reports/finetuning_manifest.json").read_text(encoding="utf-8")
    )
    stage8 = json.loads(
        (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
    )
    if stage8["selected_loss"] != config["hybrid"]["ranker_loss"]:
        raise ValueError("Ranker loss differs from stage-8 selection")
    model_hashes = {}
    frozen = (
        ROOT
        / config["dense"]["model_cache"]
        / "models--intfloat--multilingual-e5-small"
        / "snapshots"
        / config["dense"]["revision"]
        / "model.safetensors"
    )
    model_hashes["frozen_e5"] = sha256(frozen)
    for system, stage7_name in (
        ("e5_a", "A_random"),
        ("e5_b", "B_hard"),
        ("e5_c", "C_mixed"),
    ):
        file = ROOT / config["dense"]["checkpoints"][system] / "model.safetensors"
        digest = sha256(file)
        expected = next(
            row["weights_sha256"]
            for row in stage7["models"]
            if row["model_id"] == stage7_name
        )
        if digest != expected:
            raise ValueError(f"Stage-7 model changed: {system}")
        model_hashes[system] = digest
    ranker_hashes = {}
    for system, variant in (
        ("ranker_text", "text_retrieval"),
        ("ranker_all_retrieval", "all_retrieval_no_pair_math"),
        ("ranker_math", "with_math"),
    ):
        digest = sha256(ROOT / config["hybrid"][system])
        expected = next(
            row["model_sha256"]
            for row in stage8["models"]
            if row["variant"] == variant and row["loss"] == stage8["selected_loss"]
        )
        if digest != expected:
            raise ValueError(f"Stage-8 model changed: {system}")
        ranker_hashes[system] = digest
    code = {name: sha256(ROOT / name) for name in CODE_FILES}
    freeze = {
        "freeze_version": 1,
        "benchmark_dataset": config["benchmark"]["dataset"],
        "benchmark_revision": config["benchmark"]["revision"],
        "systems": config["retrieval"]["systems"],
        "parameters": {
            "retrieval": config["retrieval"],
            "hybrid": config["hybrid"],
            "dense": config["dense"],
            "analysis": config["analysis"],
        },
        "data_manifest_sha256": sha256(ROOT / "data/manifest.json"),
        "raw_files_sha256": _raw_files(config),
        "stage7_manifest_sha256": sha256(ROOT / "reports/finetuning_manifest.json"),
        "stage8_manifest_sha256": sha256(ROOT / "reports/ranking_train_manifest.json"),
        "selected_encoder_sha256": sha256(ROOT / "reports/selected_encoder.json"),
        "stage8_config_sha256": sha256(ROOT / "configs/ranking.yaml"),
        "model_weights_sha256": model_hashes,
        "ranker_weights_sha256": ranker_hashes,
        "code_sha256": code,
        "dependency_versions": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "sympy",
                "catboost",
                "torch",
                "transformers",
                "faiss-cpu",
            )
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hardware": {
            "cpu": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "ram_total_bytes": psutil.virtual_memory().total,
            "accelerator": (
                torch.xpu.get_device_name(0)
                if hasattr(torch, "xpu") and torch.xpu.is_available()
                else torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "CPU"
            ),
        },
        "selection_basis": "stage-8 independent dev; no official retrieval metrics viewed",
    }
    freeze["freeze_id"] = (
        __import__("hashlib")
        .sha256(json.dumps(freeze, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        .hexdigest()[:16]
    )
    return freeze


def verify_freeze(*, check_raw: bool = True) -> dict:
    config = load_config()
    file = ROOT / config["output"]["freeze_manifest"]
    if not file.exists():
        raise FileNotFoundError("Create the pre-test freeze manifest first")
    frozen = json.loads(file.read_text(encoding="utf-8"))
    if frozen["code_sha256"] != {name: sha256(ROOT / name) for name in CODE_FILES}:
        raise ValueError("Code or configuration changed after pre-test freeze")
    if frozen["data_manifest_sha256"] != sha256(ROOT / "data/manifest.json"):
        raise ValueError("Data manifest changed after pre-test freeze")
    for key, name in (
        ("stage7_manifest_sha256", "reports/finetuning_manifest.json"),
        ("stage8_manifest_sha256", "reports/ranking_train_manifest.json"),
        ("selected_encoder_sha256", "reports/selected_encoder.json"),
        ("stage8_config_sha256", "configs/ranking.yaml"),
    ):
        if frozen[key] != sha256(ROOT / name):
            raise ValueError(f"Pre-test selected artifact changed: {name}")
    if check_raw and frozen["raw_files_sha256"] != _raw_files(config):
        raise ValueError("Official files changed after pre-test freeze")
    for system, digest in frozen["model_weights_sha256"].items():
        if system == "frozen_e5":
            file = (
                ROOT
                / config["dense"]["model_cache"]
                / "models--intfloat--multilingual-e5-small"
                / "snapshots"
                / config["dense"]["revision"]
                / "model.safetensors"
            )
        else:
            file = ROOT / config["dense"]["checkpoints"][system] / "model.safetensors"
        if sha256(file) != digest:
            raise ValueError(f"Model weights changed after freeze: {system}")
    for system, digest in frozen["ranker_weights_sha256"].items():
        if sha256(ROOT / config["hybrid"][system]) != digest:
            raise ValueError(f"Ranker changed after freeze: {system}")
    return frozen
