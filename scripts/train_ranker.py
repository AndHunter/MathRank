"""Train group-aware CatBoost rankers without using development or holdout qrels."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.evaluation.metrics import query_metrics
from src.features.ranking_features import (
    ALL_FEATURES,
    ALL_RETRIEVAL_TEXT_FEATURES,
    BASE_FEATURES,
)
from src.ranking.catboost_ranker import GroupRanker
from src.ranking.workflow import load_config, path, sha256
from src.retrieval.base import SearchHit


def _validation_ids(metadata: pd.DataFrame, fraction: float) -> set[str]:
    result = set()
    for _, group in metadata.groupby("template_family"):
        ordered = sorted(
            group.query_id, key=lambda x: hashlib.sha256(x.encode()).hexdigest()
        )
        result.update(ordered[: round(len(ordered) * fraction)])
    return result


def _mrr(
    model: GroupRanker, frame: pd.DataFrame, qrels: dict[str, dict[str, int]]
) -> float:
    scored = frame.copy()
    scored["prediction"] = model.predict(scored)
    values = []
    for qid, group in scored.groupby("query_id", sort=False):
        ranked = group.sort_values(
            ["prediction", "document_id"], ascending=[False, True]
        )
        hits = [
            SearchHit(row.document_id, i, float(row.prediction))
            for i, row in enumerate(ranked.itertuples(), 1)
        ]
        values.append(query_metrics(hits, qrels[qid])["mrr@10"])
    return sum(values) / len(values)


def main():
    config = load_config()
    source = path(config, "ranking_data")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"Ranking input changed: {name}")
    frame = pd.read_parquet(source / "ranking_train.parquet")
    meta = pd.read_parquet(source / "ranking_group_provenance.parquet")
    qrels_frame = pd.read_parquet(source / "ranking_qrels.parquet")
    qrels = {
        qid: dict(zip(group.document_id, group.relevance))
        for qid, group in qrels_frame.groupby("query_id")
    }
    if set(frame.query_id) != set(meta.query_id):
        raise ValueError("Training feature groups mismatch")
    validation_ids = _validation_ids(meta, config["train_validation_fraction"])
    train = (
        frame[~frame.query_id.isin(validation_ids)]
        .sort_values(["query_id", "candidate_rank"])
        .reset_index(drop=True)
    )
    validation = (
        frame[frame.query_id.isin(validation_ids)]
        .sort_values(["query_id", "candidate_rank"])
        .reset_index(drop=True)
    )
    if set(train.query_id) & set(validation.query_id):
        raise ValueError("Query leakage in internal split")
    covered_train = train.groupby("query_id").relevance.sum()
    fit_train = train[
        train.query_id.isin(covered_train[covered_train > 0].index)
    ].copy()
    if fit_train.query_id.nunique() < 20:
        raise ValueError("Too few covered ranking groups")
    settings = config["ranker"]
    model_dir = path(config, "ranker_models")
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for loss in settings["losses"]:
        for variant, features in (
            ("text_retrieval", BASE_FEATURES),
            ("all_retrieval_no_pair_math", ALL_RETRIEVAL_TEXT_FEATURES),
            ("with_math", ALL_FEATURES),
        ):
            model = GroupRanker(
                features,
                loss_function=loss,
                iterations=settings["iterations"],
                depth=settings["depth"],
                learning_rate=settings["learning_rate"],
                seed=config["seed"],
            )
            model.fit(
                fit_train,
                validation,
                early_stopping_rounds=settings["early_stopping_rounds"],
            )
            model_path = model_dir / f"{variant}_{loss}.cbm"
            model.save(model_path)
            row = {
                "loss": loss,
                "variant": variant,
                "validation_mrr@10": _mrr(model, validation, qrels),
                "fit_groups": int(fit_train.query_id.nunique()),
                "validation_groups": int(validation.query_id.nunique()),
                "missed_train_groups": int((covered_train == 0).sum()),
                "best_iteration": int(model.model.best_iteration_),
                "model_path": str(model_path.relative_to(ROOT)),
                "model_sha256": sha256(model_path),
                "feature_importance": model.feature_importance(),
            }
            rows.append(row)
            print(
                f"{loss} {variant}: internal MRR@10={row['validation_mrr@10']:.4f}",
                flush=True,
            )
    totals = {
        loss: sum(row["validation_mrr@10"] for row in rows if row["loss"] == loss)
        for loss in settings["losses"]
    }
    selected_loss = max(totals, key=lambda x: (totals[x], -settings["losses"].index(x)))
    result = {
        "seed": config["seed"],
        "selected_loss": selected_loss,
        "loss_selection_rule": "max sum internal validation MRR@10 across both feature variants",
        "validation_query_ids": sorted(validation_ids),
        "train_query_ids": sorted(set(train.query_id)),
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "config_sha256": sha256(ROOT / "configs/ranking.yaml"),
        "models": rows,
    }
    (ROOT / "reports/ranking_train_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Selected loss: {selected_loss}", flush=True)


if __name__ == "__main__":
    main()
