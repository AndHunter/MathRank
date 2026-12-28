"""Equal-budget A/B/C fine-tuning from one pinned E5 initialization."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq
import yaml

from src.features.math_ast import extract_ast
from src.preprocessing.math_parser import parse_problem
from src.training.dataset import (
    internal_split,
    load_experiments,
    sha256,
    subset_checksum,
)
from src.training.trainer import TrainingConfig, select_device, smoke_step, train_run


def _template_audit(experiments: dict, folder: Path) -> dict:
    sample = experiments["A_random"]
    train_templates = {item.template_family for item in sample}
    holdout = pq.read_table(folder / "holdout_groups.parquet").to_pylist()
    holdout_templates = {item["template_family"] for item in holdout}
    existing = {}
    representative_features = {"train": {}, "holdout": {}, "existing_dev": {}}
    for dataset_id, path in [
        ("original_120", ROOT / "data/processed/baseline_dev/queries.parquet"),
        ("supplemental_80", ROOT / "data/processed/dense_dev/queries.parquet"),
    ]:
        rows = pq.read_table(path).to_pylist()
        existing[dataset_id] = sorted({row["task_kind"] for row in rows})
        for row in rows:
            representative_features["existing_dev"].setdefault(
                row["task_kind"], extract_ast(parse_problem(row["text"]))
            )
    operator_profiles = {}
    for label, rows in [("train", sample), ("holdout", holdout)]:
        profiles = {}
        for item in rows:
            kind = item.template_family if label == "train" else item["template_family"]
            if kind not in profiles:
                text = item.anchor if label == "train" else item["query"]
                feature = extract_ast(parse_problem(text))
                representative_features[label][kind] = feature
                profiles[kind] = sorted(feature.operators)
        operator_profiles[label] = profiles

    def jaccard(a: set, b: set) -> float:
        return len(a & b) / len(a | b) if a or b else 0.0

    structural_overlap = {}
    for other in ["holdout", "existing_dev"]:
        similarities = {}
        for other_kind, other_feature in representative_features[other].items():
            values = []
            for train_kind, train_feature in representative_features["train"].items():
                operator_similarity = jaccard(
                    set(train_feature.operators), set(other_feature.operators)
                )
                path_similarity = jaccard(
                    set(train_feature.paths), set(other_feature.paths)
                )
                values.append(
                    {
                        "train_template": train_kind,
                        "structural_similarity": round(
                            (operator_similarity + path_similarity) / 2, 3
                        ),
                    }
                )
            similarities[other_kind] = max(
                values, key=lambda row: row["structural_similarity"]
            )
        structural_overlap[other] = similarities
    return {
        "train_templates": sorted(train_templates),
        "holdout_templates": sorted(holdout_templates),
        "existing_dev_templates": existing,
        "exact_template_name_overlap_train_holdout": sorted(
            train_templates & holdout_templates
        ),
        "exact_template_name_overlap_existing_dev": sorted(
            train_templates & set().union(*map(set, existing.values()))
        ),
        "operator_profiles": operator_profiles,
        "max_structural_overlap_by_template": structural_overlap,
        "interpretation": "All controlled groups share basic bivariate polynomial primitives; holdout has new formulas but is not a new mathematical domain.",
    }


def _audit_sources(
    experiments, folder: Path, train_ids: list[str], validation_ids: list[str]
) -> dict:
    groups = pq.read_table(folder / "groups.parquet").to_pylist()
    holdout = pq.read_table(folder / "holdout_groups.parquet").to_pylist()
    dev = pq.read_table(
        ROOT / "data/processed/mathnet_dev.parquet", columns=["id", "group_id"]
    ).to_pylist()
    by_id = {row["group_id"]: row for row in groups}
    source_sets = {
        "internal_train": {
            by_id[group_id]["source_group_id"] for group_id in train_ids
        },
        "internal_validation": {
            by_id[group_id]["source_group_id"] for group_id in validation_ids
        },
        "holdout": {row["source_group_id"] for row in holdout},
        "mathnet_dev": {row["group_id"] for row in dev},
    }
    for name, ids in source_sets.items():
        for other, other_ids in source_sets.items():
            if name < other and ids & other_ids:
                raise ValueError(f"Source group leakage: {name}/{other}")
    train_signatures = {row["query_signature"] for row in groups}
    holdout_signatures = {row["query_signature"] for row in holdout}
    if train_signatures & holdout_signatures:
        raise ValueError("Train/holdout mathematical signature overlap")
    manual = pq.read_table(
        folder / "manual_review_queue.parquet", columns=["verification_method"]
    ).to_pylist()
    if any(row["verification_method"] != "unverified_full_problem" for row in manual):
        raise ValueError("Unexpected review queue status")
    return {
        "group_counts": {name: len(values) for name, values in source_sets.items()},
        "pairwise_source_group_overlap": 0,
        "train_holdout_signature_overlap": 0,
        "unverified_real_pairs_excluded": len(manual),
        "internal_train_groups": len(train_ids),
        "internal_validation_groups": len(validation_ids),
    }


def main():
    config_path = ROOT / "configs/training.yaml"
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    folder = ROOT / settings["data"]["folder"]
    experiments, data_manifest = load_experiments(folder)
    seed_for_split = settings["training"]["seeds"][0]
    train_ids, validation_ids = internal_split(
        experiments["A_random"],
        seed_for_split,
        settings["data"]["internal_validation_per_template"],
    )
    audit = _audit_sources(experiments, folder, train_ids, validation_ids)
    audit["templates"] = _template_audit(experiments, folder)
    audit["dataset_checksums"] = {
        dataset_id: {
            "all": subset_checksum(examples, [item.group_id for item in examples]),
            "internal_train": subset_checksum(examples, train_ids),
            "internal_validation": subset_checksum(examples, validation_ids),
        }
        for dataset_id, examples in experiments.items()
    }
    audit["stage6_manifest_sha256"] = sha256(folder / "manifest.json")
    audit["stage6_file_checksums"] = {
        item["path"]: item["sha256"] for item in data_manifest["files"]
    }
    audit["internal_train_ids_sha256"] = hashlib.sha256(
        "\n".join(train_ids).encode()
    ).hexdigest()
    audit["internal_validation_ids_sha256"] = hashlib.sha256(
        "\n".join(validation_ids).encode()
    ).hexdigest()
    (ROOT / "reports/training_data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    spec = settings["model"]
    snapshot = (
        ROOT
        / "data/model_cache/hub"
        / ("models--" + spec["model_id"].replace("/", "--"))
        / "snapshots"
        / spec["revision"]
    )
    if not (snapshot / "model.safetensors").exists():
        raise FileNotFoundError("Pinned E5 weights missing")
    train_cfg = TrainingConfig(
        model_path=str(snapshot),
        original_revision=spec["revision"],
        max_length=spec["max_length"],
        device=spec["device"],
        microbatch_size=settings["training"]["microbatch_size"],
        effective_batch_size=settings["training"]["effective_batch_size"],
        epochs=settings["training"]["epochs"],
        learning_rate=settings["training"]["learning_rate"],
        weight_decay=settings["training"]["weight_decay"],
        temperature=settings["training"]["temperature"],
        warmup_fraction=settings["training"]["warmup_fraction"],
        max_grad_norm=settings["training"]["max_grad_norm"],
        validation_every_steps=settings["training"]["validation_every_steps"],
    )
    smoke_path = ROOT / "reports/smoke_training.json"
    if not smoke_path.exists():
        smoke = smoke_step(train_cfg, experiments["A_random"])
        smoke_path.write_text(json.dumps(smoke, indent=2), encoding="utf-8")
        print("XPU smoke:", smoke, flush=True)
    else:
        smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        if not smoke["weights_changed"] or smoke["device"] != select_device(
            train_cfg.device
        ):
            raise ValueError("Stored smoke check incompatible")
    summaries = []
    checkpoints = ROOT / settings["output"]["checkpoints"]
    logs_dir = ROOT / settings["output"]["logs"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    for seed in settings["training"]["seeds"]:
        for dataset_id in settings["data"]["datasets"]:
            path = checkpoints / f"{dataset_id}_seed{seed}"
            summary = train_run(
                dataset_id,
                experiments[dataset_id],
                train_ids,
                validation_ids,
                train_cfg,
                seed,
                path,
                resume=settings["training"]["resume"],
            )
            summaries.append(summary)
            shutil.copyfile(
                path / "training_log.csv", logs_dir / f"{dataset_id}_seed{seed}.csv"
            )
            shutil.copyfile(
                path / "run_summary.json", logs_dir / f"{dataset_id}_seed{seed}.json"
            )
    manifest = {
        "config_sha256": sha256(config_path),
        "data_manifest_sha256": sha256(folder / "manifest.json"),
        "initial_model_revision": spec["revision"],
        "initial_weights_sha256": sha256(snapshot / "model.safetensors"),
        "seeds": settings["training"]["seeds"],
        "device": select_device(train_cfg.device),
        "train_groups": len(train_ids),
        "validation_groups": len(validation_ids),
        "holdout_groups_untouched_during_training": 80,
        "temperature": train_cfg.temperature,
        "effective_batch_size": train_cfg.effective_batch_size,
        "microbatch_size": train_cfg.microbatch_size,
        "optimizer": "AdamW",
        "epochs": train_cfg.epochs,
        "summaries": summaries,
        "logs": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in logs_dir.iterdir()
            if path.is_file()
        },
        "code_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                ROOT / "src/training/dataset.py",
                ROOT / "src/training/losses.py",
                ROOT / "src/training/trainer.py",
                Path(__file__),
            ]
        },
    }
    (ROOT / "reports/finetuning_train_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "Trained runs:",
        [
            (x["dataset_id"], x["best_step"], x["best_validation_loss"])
            for x in summaries
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
