"""Measure serialized stage-8 indexes and ranker/checkpoint weight sizes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark import load_verified_dev
from src.ranking.workflow import load_config, make_retrievers, path, sha256


def main():
    config = load_config()
    output = ROOT / "data/indices/stage8"
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for dataset_id, key in (
        ("original_120", "original_dev"),
        ("supplemental_80", "supplemental_dev"),
    ):
        corpus, _, _ = load_verified_dev(path(config, key))
        _, models, build = make_retrievers(config, corpus)
        folder = output / dataset_id
        folder.mkdir(parents=True, exist_ok=True)
        sizes = {}
        for name, model in models.items():
            file = folder / (
                name + (".npz" if name in {"e5_c", "frozen_e5"} else ".joblib")
            )
            model.save(file)
            sizes[name] = {"index_bytes": file.stat().st_size, "sha256": sha256(file)}
        datasets[dataset_id] = {
            "indexes": sizes,
            "build_seconds": build,
            "total_index_bytes": sum(x["index_bytes"] for x in sizes.values()),
        }
    json.loads(path(config, "stage7_manifest").read_text(encoding="utf-8"))
    frozen = (
        path(config, "model_cache")
        / "models--intfloat--multilingual-e5-small"
        / "snapshots"
        / config["model"]["revision"]
        / "model.safetensors"
    )
    if not frozen.exists():
        raise FileNotFoundError(frozen)
    train = json.loads(
        (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
    )
    result = {
        "datasets": datasets,
        "encoder_weights": {
            "e5_c_bytes": (path(config, "fine_tuned_export") / "model.safetensors")
            .stat()
            .st_size,
            "frozen_e5_bytes": frozen.stat().st_size,
        },
        "rankers": {
            f"{row['variant']}_{row['loss']}": (ROOT / row["model_path"]).stat().st_size
            for row in train["models"]
        },
        "index_definition": "Serialized retriever indexes, excluding original corpus and encoder weights",
    }
    (ROOT / "reports/hybrid_sizes.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value["total_index_bytes"] for key, value in datasets.items()}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
