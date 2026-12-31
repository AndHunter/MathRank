"""Audit the frozen CatBoost loss selection without refitting any model."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml
from catboost import CatBoostRanker

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.train_ranker import _mrr, _validation_ids  # noqa: E402
from src.features.ranking_features import (  # noqa: E402
    ALL_FEATURES,
    ALL_RETRIEVAL_TEXT_FEATURES,
    BASE_FEATURES,
)
from src.ranking.catboost_ranker import GroupRanker  # noqa: E402

OUT = ROOT / "article_followup/final_audit"
RELEASE = "ad18d18e606dc7fe269f344d3e1ad7022bfdb823"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    tag = subprocess.check_output(
        ["git", "rev-parse", "v1.0.1^{}"], cwd=ROOT, text=True
    ).strip()
    if tag != RELEASE:
        raise ValueError("Release tag changed")
    code = ROOT / "scripts/train_ranker.py"
    if subprocess.run(
        ["git", "diff", "--quiet", RELEASE, "--", "scripts/train_ranker.py"],
        cwd=ROOT,
        check=False,
    ).returncode:
        raise ValueError("Training script differs from the frozen release")
    manifest_path = ROOT / "reports/ranking_train_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    settings = yaml.safe_load(
        (ROOT / "configs/ranking.yaml").read_text(encoding="utf-8")
    )
    if sha(ROOT / "configs/ranking.yaml") != manifest["config_sha256"]:
        raise ValueError("Training configuration checksum mismatch")
    data_folder = ROOT / settings["paths"]["ranking_data"]
    if sha(data_folder / "manifest.json") != manifest["source_manifest_sha256"]:
        raise ValueError("Training data manifest checksum mismatch")
    provenance = pd.read_parquet(data_folder / "ranking_group_provenance.parquet")
    train_frame = pd.read_parquet(data_folder / "ranking_train.parquet")
    qrels_frame = pd.read_parquet(data_folder / "ranking_qrels.parquet")
    qrels = {
        qid: dict(zip(group.document_id, group.relevance))
        for qid, group in qrels_frame.groupby("query_id")
    }
    actual_validation = _validation_ids(
        provenance, settings["train_validation_fraction"]
    )
    actual_train = set(train_frame.query_id) - actual_validation
    if actual_validation != set(manifest["validation_query_ids"]):
        raise ValueError("Validation group IDs differ from original split")
    if actual_train != set(manifest["train_query_ids"]):
        raise ValueError("Train group IDs differ from original split")
    if actual_train & actual_validation:
        raise ValueError("Train/validation group overlap")
    validation_frame = (
        train_frame[train_frame.query_id.isin(actual_validation)]
        .sort_values(["query_id", "candidate_rank"])
        .reset_index(drop=True)
    )
    rows = manifest["models"]
    losses = settings["ranker"]["losses"]
    variants = ["text_retrieval", "all_retrieval_no_pair_math", "with_math"]
    if {(r["loss"], r["variant"]) for r in rows} != {
        (loss, variant) for loss in losses for variant in variants
    }:
        raise ValueError("Frozen comparison does not contain the expected six fits")
    values = defaultdict(dict)
    model_checks = {}
    trial_rows = []
    features_by_variant = {
        "text_retrieval": BASE_FEATURES,
        "all_retrieval_no_pair_math": ALL_RETRIEVAL_TEXT_FEATURES,
        "with_math": ALL_FEATURES,
    }
    for row in rows:
        values[row["loss"]][row["variant"]] = float(row["validation_mrr@10"])
        path = ROOT / row["model_path"].replace("\\", "/")
        model_checks[f"{row['loss']}:{row['variant']}"] = (
            "sha256_match"
            if path.exists() and sha(path) == row["model_sha256"]
            else "missing_or_mismatch"
        )
        if model_checks[f"{row['loss']}:{row['variant']}"] != "sha256_match":
            raise ValueError(f"Original trial model missing or corrupt: {path}")
        model = CatBoostRanker()
        model.load_model(str(path))
        params = model.get_all_params()
        if (
            params["loss_function"] != row["loss"]
            or model.get_best_iteration() != row["best_iteration"]
            or params["depth"] != settings["ranker"]["depth"]
            or params["random_seed"] != settings["seed"]
            or params["iterations"] != settings["ranker"]["iterations"]
            or abs(params["learning_rate"] - settings["ranker"]["learning_rate"]) > 1e-9
        ):
            raise ValueError(
                f"Saved model metadata differs from trial manifest: {path}"
            )
        wrapper = GroupRanker(features_by_variant[row["variant"]])
        wrapper.model = model
        recomputed_mrr = _mrr(wrapper, validation_frame, qrels)
        if abs(recomputed_mrr - float(row["validation_mrr@10"])) > 1e-12:
            raise ValueError(f"Saved model does not reproduce validation MRR: {path}")
        trial_rows.append(
            {
                "loss": row["loss"],
                "feature_variant": row["variant"],
                "validation_mrr_at_10": row["validation_mrr@10"],
                "best_iteration": row["best_iteration"],
                "train_groups": row["fit_groups"],
                "validation_groups": row["validation_groups"],
                "artifact_path": row["model_path"].replace("\\", "/"),
                "artifact_sha256": row["model_sha256"],
                "origin": "frozen_stage8_manifest_and_recomputed_saved_model_validation",
            }
        )
    if any(
        r["train_groups"] != 192 or r["validation_groups"] != 48 for r in trial_rows
    ):
        raise ValueError("Trial group counts differ")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trial_rows).to_csv(OUT / "ranker_loss_trials.csv", index=False)
    totals = {
        loss: sum(values[loss][variant] for variant in variants) for loss in losses
    }
    actual = max(losses, key=lambda loss: (totals[loss], -losses.index(loss)))
    if actual != manifest["selected_loss"]:
        raise ValueError("Recomputed selected loss disagrees with frozen manifest")
    selection_rows = []
    for selected in (*combinations(variants, 2), tuple(variants)):
        sums = {
            loss: sum(values[loss][variant] for variant in selected) for loss in losses
        }
        winner = max(losses, key=lambda loss: (sums[loss], -losses.index(loss)))
        selection_rows.append(
            {
                "variants": "+".join(selected),
                "variant_count": len(selected),
                "yeti_rank_sum_mrr_at_10": sums["YetiRank"],
                "pair_logit_sum_mrr_at_10": sums["PairLogit"],
                "winner_by_code_tie_break": winner,
                "is_executed_rule": len(selected) == 3,
                "origin": "recomputed_from_frozen_trial_metrics",
            }
        )
    pd.DataFrame(selection_rows).to_csv(OUT / "ranker_loss_selection.csv", index=False)
    audit = {
        "release_commit": RELEASE,
        "source_manifest_sha256": sha(manifest_path),
        "source_training_script_sha256": sha(code),
        "manifest_rule_text": manifest["loss_selection_rule"],
        "executed_code_rule": "sum validation MRR@10 across three feature variants; ties favor first configured loss",
        "variant_order": variants,
        "loss_order": losses,
        "validation_mrr_at_10": dict(values),
        "three_variant_totals": totals,
        "selected_loss_recomputed": actual,
        "two_variant_interpretations": selection_rows[:-1],
        "train_group_ids_match": True,
        "validation_group_ids_match": True,
        "fit_groups": 192,
        "validation_groups": 48,
        "seed": settings["seed"],
        "iterations": settings["ranker"]["iterations"],
        "depth": settings["ranker"]["depth"],
        "learning_rate": settings["ranker"]["learning_rate"],
        "early_stopping_rounds": settings["ranker"]["early_stopping_rounds"],
        "model_file_checks": model_checks,
        "historical_artifacts_changed": False,
    }
    (OUT / "ranker_loss_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = (
        "# Уточнение выбора функции потерь CatBoost\n\n"
        "**Ответ для статьи.** Закреплённый код этапа 8 выбрал PairLogit по сумме внутреннего MRR@10 "
        "трёх наборов признаков: 2,624156746 против 2,569874339 у YetiRank. "
        "Слова `both feature variants` в исходном манифесте ошибочны: при двух "
        "вариантах без текстового набора возникает ничья и выбирался бы YetiRank, "
        "тогда как две другие возможные пары выбирают PairLogit. Это существенная "
        "неоднозначность документации, а не изменение сохранённых результатов.\n\n"
        "Релиз v1.0.1 и `reports/ranking_train_manifest.json` не изменены. "
        "[Закреплённый код](https://github.com/AndHunter/MathRank/blob/"
        f"{RELEASE}/scripts/train_ranker.py#L96-L140) обучал `YetiRank` и `PairLogit` "
        "на трёх наборах признаков и выбирал loss по сумме внутреннего MRR@10 всех трёх. "
        "Фраза манифеста `across both feature variants` ошибочно указывает два; "
        "она противоречит и коду, и `docs/hybrid_protocol.md`.\n\n"
        "| Набор | YetiRank | PairLogit |\n| --- | ---: | ---: |\n"
        + "".join(
            f"| `{variant}` | {values['YetiRank'][variant]:.9f} | "
            f"{values['PairLogit'][variant]:.9f} |\n"
            for variant in variants
        )
        + f"| **Сумма трёх** | **{totals['YetiRank']:.9f}** | "
        f"**{totals['PairLogit']:.9f}** |\n\n"
        "Все три возможные пары и фактический вариант сведены в `ranker_loss_selection.csv`; "
        "шесть исходных trial находятся в `ranker_loss_trials.csv`. Шесть `.cbm` присутствуют, "
        "их SHA-256 и встроенные параметры совпали с манифестом. Исходные train/validation ID "
        "пересчитаны из `ranking_group_provenance.parquet` по закреплённому коду и совпали "
        "с манифестом; 192/48 групп, seed 20261226, 200 iterations, depth 4, learning rate 0.05, "
        "early stopping 30. CatBoost был настроен с `allow_writing_files=False`, отдельные "
        "trial-логи отсутствуют. Исходные шесть MRR сверены повторным инференсом "
        "сохранённых моделей на той же внутренней validation; повторного обучения "
        "или оценки на официальном тесте не было.\n"
    )
    (OUT / "ranker_loss_audit.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_loss": actual,
                "totals": totals,
                "model_file_checks": model_checks,
            }
        )
    )


if __name__ == "__main__":
    main()
