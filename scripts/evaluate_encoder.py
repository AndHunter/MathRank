"""Stage 7 fixed-checkpoint evaluation on two dev sets and sealed holdout."""

from __future__ import annotations

import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from src.evaluation.benchmark import evaluate_model, load_verified_dev
from src.models.encoder import EncoderSpec
from src.retrieval.base import Document
from src.retrieval.dense import DenseRetriever
from src.training.dataset import sha256


def _holdout(folder: Path) -> dict:
    rows = pq.read_table(folder / "holdout_pairs.parquet").to_pylist()
    corpus, queries, qrels, roles = [], [], {}, defaultdict(dict)
    for row in rows:
        if row["split"] != "holdout" or row["verification_method"] != "symbolic_exact":
            raise ValueError("Unverified holdout row")
        group_id = row["group_id"]
        role = row["role"]
        doc_id = f"{group_id}:{role}"
        corpus.append(Document(doc_id, row["document"]))
        roles[group_id][role] = doc_id
        if role == "positive":
            queries.append(
                {
                    "query_id": group_id,
                    "text": row["query"],
                    "task_kind": row["template_family"],
                }
            )
            qrels[group_id] = {doc_id: 1}
    if (
        len(queries) != 80
        or len(corpus) != 240
        or any(set(x) != {"positive", "hard_1", "hard_2"} for x in roles.values())
    ):
        raise ValueError("Invalid sealed holdout")
    return {
        "documents": corpus,
        "queries": queries,
        "qrels": qrels,
        "roles": dict(roles),
        "texts": {doc.doc_id: doc.text for doc in corpus},
    }


def _existing(folder: Path) -> dict:
    documents, queries, qrels = load_verified_dev(folder)
    rows = pq.read_table(folder / "corpus.parquet").to_pylist()
    role_by_family = defaultdict(dict)
    for row in rows:
        role_by_family[row["family_id"]][row["role"]] = row["doc_id"]
    roles = {row["query_id"]: role_by_family[row["family_id"]] for row in queries}
    return {
        "documents": documents,
        "queries": queries,
        "qrels": qrels,
        "roles": roles,
        "texts": {doc.doc_id: doc.text for doc in documents},
    }


def _pair_scores(
    model: DenseRetriever, dataset_id: str, data: dict, model_id: str
) -> list[dict]:
    if model.index is None:
        raise ValueError("Model index missing")
    vectors = {
        doc_id: model.index.vectors[i] for i, doc_id in enumerate(model.index.ids)
    }
    queries = data["queries"]
    encoded = model._encoder().encode(
        [row["text"] for row in queries], role="query", batch_size=16
    )
    output = []
    for i, query in enumerate(queries):
        qid = query["query_id"]
        positive_id = next(iter(data["qrels"][qid]))
        positive = float(encoded[i] @ vectors[positive_id])
        negatives = {
            role: doc_id
            for role, doc_id in data["roles"][qid].items()
            if role not in {"positive"}
        }
        for role, doc_id in negatives.items():
            negative = float(encoded[i] @ vectors[doc_id])
            output.append(
                {
                    "dataset_id": dataset_id,
                    "model_id": model_id,
                    "query_id": qid,
                    "task_kind": query["task_kind"],
                    "negative_role": role,
                    "positive_score": positive,
                    "negative_score": negative,
                    "margin": positive - negative,
                    "positive_above_negative": positive > negative,
                }
            )
    return output


def _overlap(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    positive = frame.drop_duplicates("query_id").positive_score.to_numpy()
    negative = frame.negative_score.to_numpy()
    bins = np.linspace(-1, 1, 51)
    a, _ = np.histogram(positive, bins=bins, density=True)
    b, _ = np.histogram(negative, bins=bins, density=True)
    return float(np.minimum(a, b).sum() * (bins[1] - bins[0]))


def _bootstrap(per_query: pd.DataFrame, repeats: int = 10000) -> pd.DataFrame:
    rng = np.random.default_rng(20261225)
    rows = []
    comparisons = [
        ("A_random", "frozen_e5"),
        ("B_hard", "frozen_e5"),
        ("C_mixed", "frozen_e5"),
        ("B_hard", "A_random"),
        ("C_mixed", "B_hard"),
    ]
    for dataset_id, frame in per_query.groupby("dataset_id"):
        pivot = frame.pivot(index="query_id", columns="model_id", values="mrr@10")
        if pivot.isna().any().any():
            raise ValueError("Missing paired query in bootstrap")
        for first, second in comparisons:
            differences = (pivot[first] - pivot[second]).to_numpy()
            samples = differences[
                rng.integers(0, len(differences), size=(repeats, len(differences)))
            ].mean(axis=1)
            low, high = np.percentile(samples, [2.5, 97.5])
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "first": first,
                    "second": second,
                    "mrr_at_10_difference": float(differences.mean()),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "bootstrap_repeats": repeats,
                    "queries": len(differences),
                }
            )
    return pd.DataFrame(rows)


def _models(config: dict, train_manifest: dict) -> list[tuple[str, EncoderSpec]]:
    model = config["model"]
    base = dict(
        model_id=model["model_id"],
        revision=model["revision"],
        family="e5",
        max_length=model["max_length"],
        batch_size=16,
        device=model["device"],
    )
    result = [("frozen_e5", EncoderSpec(**base))]
    summaries = {
        (item["dataset_id"], item["seed"]): item for item in train_manifest["summaries"]
    }
    if len(config["training"]["seeds"]) != 1:
        raise ValueError("This evaluation script expects the configured single seed")
    seed = config["training"]["seeds"][0]
    for condition in config["data"]["datasets"]:
        summary = summaries[(condition, seed)]
        export = Path(summary["export_path"])
        weights = export / "model.safetensors"
        if sha256(weights) != summary["export_weights_sha256"]:
            raise ValueError(f"Fine-tuned export changed: {condition}")
        result.append(
            (
                condition,
                EncoderSpec(
                    **base,
                    local_path=str(export),
                    artifact_sha256=summary["export_weights_sha256"],
                ),
            )
        )
    return result


def _figures(
    results: pd.DataFrame,
    per_query: pd.DataFrame,
    pair_scores: pd.DataFrame,
    config: dict,
):
    folder = ROOT / "reports/figures"
    folder.mkdir(parents=True, exist_ok=True)
    logs = ROOT / config["output"]["logs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    seed = config["training"]["seeds"][0]
    for ax, name in zip(axes, config["data"]["datasets"]):
        frame = pd.read_csv(logs / f"{name}_seed{seed}.csv")
        ax.plot(frame.step, frame.train_loss, label="train", alpha=0.8)
        val = frame.dropna(subset=["validation_loss"])
        ax.plot(val.step, val.validation_loss, "o-", label="internal validation")
        ax.set_title(name)
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Local InfoNCE loss")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(folder / "51_finetuning_loss.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    results.pivot(index="model_id", columns="dataset_id", values="mrr@10").plot.bar(
        ax=ax
    )
    ax.set_ylabel("MRR@10")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "52_finetuning_quality.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, dataset in zip(axes, ["original_120", "supplemental_80", "holdout_80"]):
        sub = pair_scores[pair_scores.dataset_id == dataset]
        for name in ["frozen_e5", "A_random", "B_hard", "C_mixed"]:
            frame = sub[sub.model_id == name]
            ax.hist(frame.margin, bins=30, alpha=0.35, density=True, label=name)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(dataset)
        ax.set_xlabel("Positive − negative cosine")
    axes[0].set_ylabel("Density")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "53_finetuning_margins.png", dpi=150)
    plt.close(fig)
    by = (
        per_query.groupby(["dataset_id", "task_kind", "model_id"])["mrr@10"]
        .mean()
        .reset_index()
    )
    for dataset, filename in [
        ("original_120", "54_original_by_template.png"),
        ("supplemental_80", "55_supplemental_by_template.png"),
        ("holdout_80", "56_holdout_by_template.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4))
        by[by.dataset_id == dataset].pivot(
            index="task_kind", columns="model_id", values="mrr@10"
        ).plot.bar(ax=ax)
        ax.set_ylabel("MRR@10")
        ax.set_xlabel("Template")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=150)
        plt.close(fig)


def _report(
    results: pd.DataFrame,
    by_template: pd.DataFrame,
    pairs: pd.DataFrame,
    bootstrap: pd.DataFrame,
    train_manifest: dict,
    selected: str,
    config: dict,
    predictions: list[dict],
    datasets: dict,
):
    columns = [
        "dataset_id",
        "model_id",
        "hit@1",
        "recall@5",
        "recall@10",
        "recall@100",
        "mrr@10",
        "ndcg@10",
        "mean_margin",
        "positive_above_negative_rate",
        "latency_p95_ms",
    ]
    table = results[columns].copy()
    for column in columns[2:]:
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    dev = results[results.dataset_id.isin(["original_120", "supplemental_80"])]
    avg = dev.groupby("model_id")["mrr@10"].mean().to_dict()
    holdout = results[results.dataset_id == "holdout_80"].set_index("model_id")
    train_seconds = {
        item["dataset_id"]: item["training_seconds_total_logged"]
        for item in train_manifest["summaries"]
    }
    lines = [
        "# Этап 7: дообучение multilingual E5-small",
        "",
        "## Протокол",
        "",
        "A/B/C обучены независимо от одинаковых закреплённых весов. Каждый запуск использует 896 train-групп, 104 группы внутренней валидации, один положительный и два программно проверенных отрицательных документа на запрос. Общие параметры: AdamW, 2e-5, temperature 0.05, effective batch 16, 1 эпоха и 56 обновлений. Другие документы батча не включаются в знаменатель InfoNCE. Чекпоинты выбраны только по внутренней validation loss на шагах 28/56. Выполнен один seed из-за ограниченного вычислительного бюджета.",
        "",
        f"Фактическое время обновлений и внутренней валидации по логам: A {train_seconds['A_random']:.1f} с, B {train_seconds['B_hard']:.1f} с, C {train_seconds['C_mixed']:.1f} с. Validation loss между A/B/C напрямую не сравнивается, поскольку отрицательные примеры различаются.",
        "",
        "Официальный MathNet-Retrieve не использовался. Holdout из 80 групп не участвовал в выборе гиперпараметров и чекпоинтов. Выбор энкодера для следующего этапа заранее определён как максимум среднего MRR@10 двух прежних dev-наборов; holdout показан после выбора.",
        "",
        "## Результаты",
        "",
        table.to_markdown(index=False),
        "",
        "![Training loss](figures/51_finetuning_loss.png)",
        "",
        "![MRR comparison](figures/52_finetuning_quality.png)",
        "",
        "![Margins](figures/53_finetuning_margins.png)",
        "",
        "## Исследовательские вопросы",
        "",
    ]
    frozen = avg["frozen_e5"]
    for name in ["A_random", "B_hard", "C_mixed"]:
        delta = avg[name] - frozen
        lines.append(
            f"- {name} против frozen: средний MRR@10 двух dev {avg[name]:.3f} против {frozen:.3f} (разница {delta:+.3f})."
        )
    lines += [
        f"- B против A: разница среднего dev MRR@10 {avg['B_hard'] - avg['A_random']:+.3f}. Смешанный C относительно B: {avg['C_mixed'] - avg['B_hard']:+.3f}."
    ]
    for dataset in ["original_120", "supplemental_80", "holdout_80"]:
        sub = results[results.dataset_id == dataset].set_index("model_id")
        lines.append(
            f"- {dataset}: overlap распределений cosine positive/negative frozen {sub.loc['frozen_e5', 'cosine_overlap']:.3f}, A {sub.loc['A_random', 'cosine_overlap']:.3f}, B {sub.loc['B_hard', 'cosine_overlap']:.3f}, C {sub.loc['C_mixed', 'cosine_overlap']:.3f} (меньше — лучшее разделение на данном наборе)."
        )
    lines += [
        f"- Выбранный по двум dev энкодер: **{selected}**. На новом holdout его MRR@10 {holdout.loc[selected, 'mrr@10']:.3f} против frozen {holdout.loc['frozen_e5', 'mrr@10']:.3f}. Это проверка двух новых бивариатных шаблонов, а не переноса на олимпиадную математику.",
        "",
        "## Неопределённость сравнения",
        "",
        "Парный bootstrap по ID запросов, 10 000 повторов и 95% интервалы для разницы MRR@10:",
        "",
        bootstrap.round(3).to_markdown(index=False),
        "",
        "Интервалы отражают только вариацию запросов в данных наборах; один seed обучения и малое число шаблонов остаются отдельными источниками неопределённости.",
        "",
        "## По шаблонам",
        "",
    ]
    for dataset, figure in [
        ("original_120", "54_original_by_template.png"),
        ("supplemental_80", "55_supplemental_by_template.png"),
        ("holdout_80", "56_holdout_by_template.png"),
    ]:
        lines += [
            f"### {dataset}",
            "",
            by_template[by_template.dataset_id == dataset]
            .pivot(index="task_kind", columns="model_id", values="mrr@10")
            .round(3)
            .to_markdown(),
            "",
            f"![Template MRR](figures/{figure})",
            "",
        ]
    predictions_by_key = {
        (x["dataset_id"], x["model_id"], x["query_id"]): x for x in predictions
    }
    per_query = pd.read_csv(ROOT / "reports/finetuning_per_query.csv")
    for dataset in ["original_120", "supplemental_80", "holdout_80"]:
        sub = per_query[per_query.dataset_id == dataset]
        frozen_rows = sub[sub.model_id == "frozen_e5"].set_index("query_id")
        selected_rows = sub[sub.model_id == selected].set_index("query_id")
        candidates = [
            qid
            for qid in frozen_rows.index
            if selected_rows.loc[qid, "first_relevant_rank"]
            < frozen_rows.loc[qid, "first_relevant_rank"]
            if pd.notna(selected_rows.loc[qid, "first_relevant_rank"])
            and pd.notna(frozen_rows.loc[qid, "first_relevant_rank"])
        ]
        if not candidates:
            candidates = [
                qid
                for qid in frozen_rows.index
                if selected_rows.loc[qid, "hit@1"] != frozen_rows.loc[qid, "hit@1"]
            ]
        if candidates:
            qid = candidates[0]
            query = next(
                x for x in datasets[dataset]["queries"] if x["query_id"] == qid
            )
            old_hit = predictions_by_key[(dataset, "frozen_e5", qid)]["hits"][0][
                "doc_id"
            ]
            new_hit = predictions_by_key[(dataset, selected, qid)]["hits"][0]["doc_id"]
            lines += [
                f"Пример {dataset}: запрос `{query['text']}`. Frozen top-1: `{datasets[dataset]['texts'][old_hit]}`; {selected} top-1: `{datasets[dataset]['texts'][new_hit]}`. Gold: `{datasets[dataset]['texts'][next(iter(datasets[dataset]['qrels'][qid]))]}`.",
                "",
            ]
    original_by = by_template[by_template.dataset_id == "original_120"]
    supplemental_by = by_template[by_template.dataset_id == "supplemental_80"]
    holdout_by = by_template[by_template.dataset_id == "holdout_80"]
    zero_original = original_by[
        (original_by.model_id == selected) & (original_by["mrr@10"] == 0)
    ].task_kind.tolist()
    zero_supplemental = supplemental_by[
        (supplemental_by.model_id == selected) & (supplemental_by["mrr@10"] == 0)
    ].task_kind.tolist()
    zero_holdout = holdout_by[
        (holdout_by.model_id == selected) & (holdout_by["mrr@10"] == 0)
    ].task_kind.tolist()
    audit = json.loads(
        (ROOT / "reports/training_data_audit.json").read_text(encoding="utf-8")
    )
    structural = audit["templates"]["max_structural_overlap_by_template"]["holdout"]
    structural_text = "; ".join(
        f"{name}: {detail['train_template']} ({detail['structural_similarity']:.3f})"
        for name, detail in structural.items()
    )
    dev_b_vs_a = bootstrap[
        (bootstrap.dataset_id.isin(["original_120", "supplemental_80"]))
        & (bootstrap["first"] == "B_hard")
        & (bootstrap["second"] == "A_random")
    ]
    dev_c_vs_b = bootstrap[
        (bootstrap.dataset_id.isin(["original_120", "supplemental_80"]))
        & (bootstrap["first"] == "C_mixed")
        & (bootstrap["second"] == "B_hard")
    ]
    lines += [
        "## Ограничения и признаки переобучения",
        "",
        f"Для выбранного {selected} MRR@10 остаётся нулевым на шаблонах original: {', '.join(zero_original) or 'нет'}; supplemental: {', '.join(zero_supplemental) or 'нет'}; holdout: {', '.join(zero_holdout) or 'нет'}. Это показывает, что улучшение сосредоточено неравномерно.",
        "",
        f"На holdout B_hard достиг MRR@10 {holdout.loc['B_hard', 'mrr@10']:.3f}, а выбранный по dev {selected} — {holdout.loc[selected, 'mrr@10']:.3f}. Результат holdout не меняет заранее зафиксированный выбор.",
        "",
        f"На двух прежних dev 95% интервалы разницы B−A {'включают' if (dev_b_vs_a.ci95_low <= 0).any() else 'не включают'} ноль; интервалы C−B {'выше нуля' if (dev_c_vs_b.ci95_low > 0).all() else 'не дают однозначного результата'}. Это относится к вариации запросов, при одном seed обучения.",
        "",
        f"Ближайшие структурные train-шаблоны для holdout: {structural_text}. Новые названия и непересекающиеся исходные группы не устраняют это сходство операций.",
        "",
        "Распределения cosine не разделились равномерно: высокий MRR и положительный margin могут расходиться, потому что retrieval учитывает конкуренцию со всем корпусом, а margin — только известные отрицательные документы своей группы.",
        "",
        "Один seed и одна эпоха не дают надёжной оценки дисперсии. Внутренняя validation использует те же восемь генераторных классов, что и train; holdout содержит два новых шаблона, но все они принадлежат близкому классу бивариатной алгебры. Улучшение на знакомых шаблонах при отсутствии улучшения на прежних dev или holdout следует трактовать как признак узкой адаптации. Непроверенные олимпиадные пары не использовались ни для обучения, ни для оценки.",
        "",
        "Индексы в таблице измеряют только сохранённые векторы, без весов энкодера; веса находятся в `data/checkpoints/stage7/` и исключены из Git. Время первого построения индекса включает загрузку модели, последующих — нет. Все логи, SHA и ревизии находятся в `reports/finetuning_manifest.json` и `reports/training_runs/`.",
        "",
    ]
    (ROOT / "reports/training_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    config_path = ROOT / "configs/training.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train_manifest_path = ROOT / "reports/finetuning_train_manifest.json"
    if not train_manifest_path.exists():
        raise ValueError("Train all A/B/C models before holdout evaluation")
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    if (
        train_manifest["config_sha256"] != sha256(config_path)
        or len(train_manifest["summaries"]) != 3
    ):
        raise ValueError("Training configuration or model set is not finalized")
    stage6_manifest = ROOT / config["data"]["folder"] / "manifest.json"
    if train_manifest["data_manifest_sha256"] != sha256(stage6_manifest):
        raise ValueError("Training data changed")
    for item in train_manifest["summaries"]:
        if item["total_updates"] != 56 or item["best_step"] not in {28, 56}:
            raise ValueError("Incomplete or invalid checkpoint selection")
    datasets = {
        "original_120": _existing(ROOT / "data/processed/baseline_dev"),
        "supplemental_80": _existing(ROOT / "data/processed/dense_dev"),
        "holdout_80": _holdout(ROOT / config["data"]["folder"]),
    }
    models = _models(config, train_manifest)
    summaries, per_query, predictions, pair_rows = [], [], [], []
    for model_id, spec in models:
        model = DenseRetriever(
            spec,
            ROOT / "data/model_cache/hub",
            ROOT / config["output"]["embedding_cache"],
            backend="auto",
        )
        for dataset_id, data in datasets.items():
            print(f"Evaluating {model_id}/{dataset_id}", flush=True)
            summary, details, hits = evaluate_model(
                model,
                data["documents"],
                data["queries"],
                data["qrels"],
                ROOT / "data/indices" / f"stage7_{model_id}_{dataset_id}.npz",
                warmup=config["evaluation"]["warmup_queries"],
                top_k=config["evaluation"]["top_k"],
            )
            pairs = _pair_scores(model, dataset_id, data, model_id)
            pair_rows.extend(pairs)
            frame = pd.DataFrame(pairs)
            summary.update(
                dataset_id=dataset_id,
                model_id=model_id,
                mean_margin=float(frame.margin.mean()),
                positive_above_negative_rate=float(
                    frame.positive_above_negative.mean()
                ),
                cosine_overlap=_overlap(frame),
                model_weights_sha256=spec.artifact_sha256
                or train_manifest["initial_weights_sha256"],
            )
            summaries.append(summary)
            per_query.extend(
                {**row, "dataset_id": dataset_id, "model_id": model_id}
                for row in details
            )
            predictions.extend(
                {**row, "dataset_id": dataset_id, "model_id": model_id} for row in hits
            )
        del model
        gc.collect()
        if torch.xpu.is_available():
            torch.xpu.empty_cache()
    results = pd.DataFrame(summaries)
    per_query_frame = pd.DataFrame(per_query)
    pairs_frame = pd.DataFrame(pair_rows)
    by_template = (
        per_query_frame.groupby(["dataset_id", "task_kind", "model_id"])
        .agg(
            queries=("query_id", "count"),
            hit_at_1=("hit@1", "mean"),
            recall_at_10=("recall@10", "mean"),
            mrr_at_10=("mrr@10", "mean"),
            ndcg_at_10=("ndcg@10", "mean"),
        )
        .reset_index()
    )
    by_template = by_template.rename(
        columns={
            "hit_at_1": "hit@1",
            "recall_at_10": "recall@10",
            "mrr_at_10": "mrr@10",
            "ndcg_at_10": "ndcg@10",
        }
    )
    margin_by_template = (
        pairs_frame.groupby(["dataset_id", "task_kind", "model_id"])
        .agg(
            mean_margin=("margin", "mean"),
            positive_above_negative_rate=("positive_above_negative", "mean"),
        )
        .reset_index()
    )
    by_template = by_template.merge(
        margin_by_template, on=["dataset_id", "task_kind", "model_id"]
    )
    results.to_csv(ROOT / "reports/finetuning_results.csv", index=False)
    per_query_frame.to_csv(ROOT / "reports/finetuning_per_query.csv", index=False)
    pairs_frame.to_csv(ROOT / "reports/finetuning_pair_scores.csv", index=False)
    by_template.to_csv(ROOT / "reports/finetuning_by_template.csv", index=False)
    bootstrap = _bootstrap(per_query_frame)
    bootstrap.to_csv(ROOT / "reports/finetuning_bootstrap.csv", index=False)
    with (ROOT / "reports/finetuning_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    dev = results[results.dataset_id.isin(["original_120", "supplemental_80"])]
    scores = dev.groupby("model_id")["mrr@10"].mean()
    selected = scores.sort_values(ascending=False).index[0]
    (ROOT / "reports/selected_encoder.json").write_text(
        json.dumps(
            {
                "model_id": selected,
                "selection_metric": config["evaluation"]["selection_metric"],
                "scores": scores.to_dict(),
                "holdout_used_for_selection": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _figures(results, per_query_frame, pairs_frame, config)
    _report(
        results,
        by_template,
        pairs_frame,
        bootstrap,
        train_manifest,
        selected,
        config,
        predictions,
        datasets,
    )
    output_files = [
        "finetuning_results.csv",
        "finetuning_per_query.csv",
        "finetuning_pair_scores.csv",
        "finetuning_bootstrap.csv",
        "finetuning_by_template.csv",
        "finetuning_predictions.jsonl",
        "selected_encoder.json",
        "training_report.md",
        "figures/51_finetuning_loss.png",
        "figures/52_finetuning_quality.png",
        "figures/53_finetuning_margins.png",
        "figures/54_original_by_template.png",
        "figures/55_supplemental_by_template.png",
        "figures/56_holdout_by_template.png",
    ]
    manifest = {
        "config_sha256": sha256(config_path),
        "train_manifest_sha256": sha256(train_manifest_path),
        "stage6_manifest_sha256": sha256(stage6_manifest),
        "training_data_audit_sha256": sha256(ROOT / "reports/training_data_audit.json"),
        "smoke_sha256": sha256(ROOT / "reports/smoke_training.json"),
        "dev_manifests": {
            name: sha256(ROOT / "data/processed" / folder / "manifest.json")
            for name, folder in [
                ("original_120", "baseline_dev"),
                ("supplemental_80", "dense_dev"),
            ]
        },
        "selected_encoder": selected,
        "models": [
            {
                "model_id": name,
                "local_path": spec.local_path,
                "weights_sha256": spec.artifact_sha256
                or train_manifest["initial_weights_sha256"],
            }
            for name, spec in models
        ],
        "outputs": {name: sha256(ROOT / "reports" / name) for name in output_files},
        "code_sha256": {
            "scripts/evaluate_encoder.py": sha256(Path(__file__)),
            "src/models/encoder.py": sha256(ROOT / "src/models/encoder.py"),
            "src/retrieval/dense.py": sha256(ROOT / "src/retrieval/dense.py"),
        },
    }
    (ROOT / "reports/finetuning_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        results[
            ["dataset_id", "model_id", "hit@1", "recall@10", "mrr@10", "mean_margin"]
        ].to_string(index=False)
    )
    print("Selected by two dev sets:", selected)


if __name__ == "__main__":
    main()
