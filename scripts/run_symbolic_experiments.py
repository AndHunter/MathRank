"""Stage 5: independent controlled dev comparison and parser coverage."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.evaluation.benchmark import evaluate_model, load_verified_dev
from src.evaluation.metrics import macro_average, query_metrics
from src.features.equivalence import Verdict, canonical_signature, check_equivalence
from src.features.robustness import ROBUSTNESS_CASES
from src.preprocessing.math_parser import parse_formula, parse_problem
from src.preprocessing.text import formulas
from src.retrieval.base import SearchHit
from src.retrieval.bm25 import MathAwareBM25Retriever
from src.retrieval.symbolic import AstSimilarityRetriever, SymbolicRetriever
from src.retrieval.tfidf import TfidfWordRetriever


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_reused_dense(
    config: dict, datasets: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    manifest = json.loads((ROOT / config["dense_manifest"]).read_text(encoding="utf-8"))
    for key, name in [
        ("results_sha256", "dense_results.csv"),
        ("per_query_sha256", "dense_per_query.csv"),
        ("predictions_sha256", "dense_predictions.jsonl"),
    ]:
        if sha(ROOT / "reports" / name) != manifest[key]:
            raise ValueError(f"Stage 4 artifact changed: {name}")
    for dataset_id, key in [
        ("original_120", "original_dev_manifest_sha256"),
        ("supplemental_80", "supplemental_dev_manifest_sha256"),
    ]:
        if sha(datasets[dataset_id]["path"] / "manifest.json") != manifest[key]:
            raise ValueError(f"Stage 4 input changed: {dataset_id}")
    results = pd.read_csv(ROOT / "reports/dense_results.csv")
    details = pd.read_csv(ROOT / "reports/dense_per_query.csv")
    selected = {"e5_raw", "qwen3_raw"}
    results = results[results.model_id.isin(selected)].copy()
    details = details[details.model_id.isin(selected)].copy()
    predictions = {}
    with (ROOT / "reports/dense_predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["model_id"] in selected:
                predictions[(row["dataset_id"], row["model_id"], row["query_id"])] = row
    for dataset_id, data in datasets.items():
        doc_ids = {d.doc_id for d in data["documents"]}
        for model_id in selected:
            subset = details[
                (details.dataset_id == dataset_id) & (details.model_id == model_id)
            ]
            if set(subset.query_id) != {q["query_id"] for q in data["queries"]}:
                raise ValueError("Missing stage 4 per-query result")
            measured = []
            for query in data["queries"]:
                record = predictions[(dataset_id, model_id, query["query_id"])]
                hits = record["hits"]
                if len(hits) != min(100, len(doc_ids)) or len(
                    {h["doc_id"] for h in hits}
                ) != len(hits):
                    raise ValueError("Invalid stage 4 top-K")
                if any(
                    h["doc_id"] not in doc_ids
                    or h["rank"] != i + 1
                    or not np.isfinite(h["score"])
                    for i, h in enumerate(hits)
                ):
                    raise ValueError("Invalid stage 4 hit")
                metrics = query_metrics(
                    [SearchHit(**h) for h in hits], data["qrels"][query["query_id"]]
                )
                measured.append(metrics)
            reference = results[
                (results.dataset_id == dataset_id) & (results.model_id == model_id)
            ].iloc[0]
            average = macro_average(measured)
            for key in [
                "hit@1",
                "recall@5",
                "recall@10",
                "recall@100",
                "mrr@10",
                "ndcg@10",
            ]:
                if abs(average[key] - reference[key]) > 1e-10:
                    raise ValueError(
                        f"Stage 4 metric mismatch: {dataset_id}/{model_id}/{key}"
                    )
    return results, details, predictions


def _roles(data: dict) -> dict[str, dict[str, str]]:
    docs = pq.read_table(data["path"] / "corpus.parquet").to_pylist()
    query_rows = data["queries"]
    by_family = defaultdict(dict)
    for row in docs:
        by_family[row["family_id"]][row["role"]] = row["doc_id"]
    return {row["query_id"]: by_family[row["family_id"]] for row in query_rows}


def _pair_diagnostics(
    dataset_id: str, model_id: str, data: dict, predictions: dict, model=None
) -> list[dict]:
    roles = _roles(data)
    output = []
    for query in data["queries"]:
        qid = query["query_id"]
        hits = (
            model.search(query["text"], len(data["documents"]))
            if model is not None
            else [
                SearchHit(**x) for x in predictions[(dataset_id, model_id, qid)]["hits"]
            ]
        )
        scores = {hit.doc_id: hit.score for hit in hits}
        pos = scores.get(roles[qid]["positive"])
        hard = scores.get(roles[qid]["hard_negative"])
        output.append(
            {
                "dataset_id": dataset_id,
                "model_id": model_id,
                "query_id": qid,
                "task_kind": query["task_kind"],
                "positive_score": pos,
                "hard_negative_score": hard,
                "both_observed": pos is not None and hard is not None,
                "positive_above_hard": pos > hard
                if pos is not None and hard is not None
                else None,
            }
        )
    return output


def _equivalence_diagnostics(datasets: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs, coverage = [], []
    for dataset_id, data in datasets.items():
        doc_rows = {
            row["doc_id"]: row
            for row in pq.read_table(data["path"] / "corpus.parquet").to_pylist()
        }
        roles = _roles(data)
        for query in data["queries"]:
            problem = parse_problem(query["text"])
            coverage.append(
                {
                    "dataset_id": dataset_id,
                    "kind": "query",
                    "status": problem.status,
                    "canonical": canonical_signature(problem) is not None,
                }
            )
            for role in ["positive", "hard_negative", "random_negative"]:
                row = doc_rows[roles[query["query_id"]][role]]
                other = parse_problem(row["text"])
                coverage.append(
                    {
                        "dataset_id": dataset_id,
                        "kind": "document",
                        "status": other.status,
                        "canonical": canonical_signature(other) is not None,
                    }
                )
                result = check_equivalence(problem, other)
                pairs.append(
                    {
                        "dataset_id": dataset_id,
                        "query_id": query["query_id"],
                        "task_kind": query["task_kind"],
                        "role": role,
                        "verdict": result.verdict.value,
                        "reason": result.reason,
                        "query_text": query["text"],
                        "document_text": row["text"],
                    }
                )
    return pd.DataFrame(pairs), pd.DataFrame(coverage)


def _real_coverage(path: Path) -> tuple[pd.DataFrame, dict]:
    rows = pq.read_table(path, columns=["id", "clean_text"]).to_pylist()
    output = []
    for row in rows:
        parsed = parse_problem(row["clean_text"])
        extracted = formulas(row["clean_text"])
        formula_total = len(extracted)
        formula_parsed = sum(
            parse_formula(item["latex"]).status == "parsed" for item in extracted
        )
        output.append(
            {
                "id": row["id"],
                "problem_status": parsed.status,
                "reason": parsed.reason,
                "formula_count": formula_total,
                "formula_parsed": formula_parsed,
                "canonical": canonical_signature(parsed) is not None,
            }
        )
    frame = pd.DataFrame(output)
    stats = {
        "problems": len(frame),
        "problem_parse_rate": float((frame.problem_status == "parsed").mean()),
        "canonical_rate": float(frame.canonical.mean()),
        "formulas": int(frame.formula_count.sum()),
        "formula_parse_rate": float(
            frame.formula_parsed.sum() / frame.formula_count.sum()
        )
        if frame.formula_count.sum()
        else 0,
        "reasons": frame.reason.value_counts().head(10).to_dict(),
    }
    return frame, stats


def _real_coverage_report(frame: pd.DataFrame, stats: dict):
    counts = frame.reason.replace("", "at_least_one_formula_parsed").value_counts()
    lines = [
        "# Покрытие парсера на независимом MathNet dev",
        "",
        f"Пул: {stats['problems']} реальная задача после исключения пересечений этапа 2. Официальный MathNet-Retrieve не использовался.",
        "",
        f"Хотя бы одна формула разобрана в {int((frame.problem_status == 'parsed').sum())}/{len(frame)} текстов ({stats['problem_parse_rate']:.1%}). Выбранная формула канонизируется в {int(frame.canonical.sum())}/{len(frame)} текстов ({stats['canonical_rate']:.1%}). Отдельно разобрано {int(frame.formula_parsed.sum())}/{stats['formulas']} выделенных формул ({stats['formula_parse_rate']:.1%}).",
        "",
        "## Причины по текстам",
        "",
        counts.rename_axis("reason").reset_index(name="count").to_markdown(index=False),
        "",
        "## Интерпретация",
        "",
        "Статус `parsed` означает успешный разбор хотя бы одной формулы. Он не подтверждает, что выбрана центральная формула задачи, что ограничения из прозы учтены или что задача математически понята. Формула с неподдерживаемой LaTeX-командой, длинным вводом или вне лимита операций остаётся `unsupported`. При более чем 16 формулах весь текст помечается `formula_count_limit`.",
        "",
        "Автоматические qrels для этих задач не подтверждены экспертом. Retrieval-метрики по этому пулу не вычислялись. Построчная таблица находится в `real_mathnet_parser_coverage.csv`.",
        "",
    ]
    (ROOT / "reports/real_mathnet_parser_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def _manual_review(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    additions = [
        "query_parse_status",
        "positive_parse_status",
        "hard_negative_parse_status",
        "symbolic_positive_verdict",
        "symbolic_hard_verdict",
        "symbolic_review_note",
    ]
    for field in additions:
        if field not in fields:
            fields.append(field)
    counts = Counter()
    for row in rows:
        query = parse_problem(row["query_text"])
        positive = parse_problem(row["positive_text"])
        hard = parse_problem(row["hard_negative_text"])
        p = check_equivalence(query, positive)
        h = check_equivalence(query, hard)
        row.update(
            query_parse_status=query.status,
            positive_parse_status=positive.status,
            hard_negative_parse_status=hard.status,
            symbolic_positive_verdict=p.verdict.value,
            symbolic_hard_verdict=h.verdict.value,
            symbolic_review_note="Parser verdict is diagnostic only; expert review remains required",
        )
        counts[(p.verdict.value, h.verdict.value)] += 1
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "rows": len(rows),
        "pending": sum(row["review_status"] == "pending" for row in rows),
        "verdict_pairs": {str(key): value for key, value in counts.items()},
    }


def _figures(
    results: pd.DataFrame,
    pairs: pd.DataFrame,
    real: pd.DataFrame,
    diagnostics: pd.DataFrame,
):
    folder = ROOT / "reports/figures"
    folder.mkdir(parents=True, exist_ok=True)
    names = [
        "tfidf_word_1",
        "math_bm25_raw",
        "e5_raw",
        "qwen3_raw",
        "ast_similarity",
        "symbolic_retrieval",
    ]
    for metric, file, title in [
        ("recall@10", "31_symbolic_quality.png", "Recall@10"),
        ("latency_p50_ms", "32_symbolic_latency.png", "P50 latency, ms"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        x = np.arange(len(names))
        width = 0.38
        for offset, dataset in [(-0.5, "original_120"), (0.5, "supplemental_80")]:
            values = [
                float(
                    results[
                        (results.model_id == name) & (results.dataset_id == dataset)
                    ][metric].iloc[0]
                )
                for name in names
            ]
            ax.bar(x + offset * width, values, width, label=dataset)
        ax.set_xticks(x, names, rotation=25, ha="right")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(folder / file, dpi=150)
        plt.close(fig)
    by = (
        pairs.groupby(["task_kind", "role", "verdict"])
        .size()
        .unstack([1, 2], fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    by.plot(kind="bar", stacked=True, ax=ax)
    ax.set_ylabel("Pairs")
    ax.set_xlabel("Controlled template")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "33_symbolic_verdicts.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = real.reason.replace("", "parsed").value_counts().head(10)
    counts.sort_values().plot.barh(ax=ax)
    ax.set_xlabel("MathNet dev problems")
    fig.tight_layout()
    fig.savefig(folder / "34_parser_coverage.png", dpi=150)
    plt.close(fig)
    subset = diagnostics[diagnostics.both_observed]
    by = subset.groupby(["model_id", "dataset_id"]).positive_above_hard.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4))
    by.reindex(names).plot.bar(ax=ax)
    ax.set_ylabel("Positive score > hard negative score (observed pairs)")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(folder / "35_pair_margin.png", dpi=150)
    plt.close(fig)


def _report(
    results: pd.DataFrame,
    per_query: pd.DataFrame,
    pairs: pd.DataFrame,
    coverage: pd.DataFrame,
    real_stats: dict,
    manual_stats: dict,
    robustness: pd.DataFrame,
    diagnostics: pd.DataFrame,
):
    path = ROOT / "reports/symbolic_report.md"
    columns = [
        "dataset_id",
        "model_id",
        "hit@1",
        "recall@5",
        "recall@10",
        "recall@100",
        "mrr@10",
        "ndcg@10",
        "latency_p50_ms",
        "latency_p95_ms",
        "build_seconds",
        "index_bytes",
    ]
    table = results[columns].copy()
    for col in columns[2:-1]:
        table[col] = table[col].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
    lines = [
        "# Этап 5: математическая структура и символический поиск",
        "",
        "## Протокол",
        "",
        "Оценка выполнена только на двух независимых контролируемых dev-наборах: 120/360 и 80/240 запросов/документов. В каждой задаче один проверенный положительный документ. Официальный MathNet-Retrieve не использовался. E5 и Qwen3 взяты из неизменённых артефактов этапа 4 после проверки SHA-256 входов, выдач и пересчёта метрик; время для них измерено в том прогоне. Четыре остальных метода запущены заново на тех же входах.",
        "",
        "## Результаты",
        "",
        table.to_markdown(index=False),
        "",
        "![Recall@10](figures/31_symbolic_quality.png)",
        "",
        "![Latency](figures/32_symbolic_latency.png)",
        "",
        "Symbolic Retrieval использует доказуемую сигнатуру только для ограниченных классов. AST Similarity учитывает форму дерева без доказательства. Синтетические задачи и один релевантный документ на запрос ограничивают переносимость результатов.",
        "",
        "## Покрытие и проверка эквивалентности",
        "",
    ]
    for dataset in ["original_120", "supplemental_80"]:
        cov = coverage[coverage.dataset_id == dataset]
        subset = pairs[pairs.dataset_id == dataset]
        positives = subset[subset.role == "positive"]
        negatives = subset[subset.role != "positive"]
        false_pos = int((negatives.verdict == Verdict.EQUIVALENT.value).sum())
        provable = int((subset.verdict != Verdict.UNKNOWN.value).sum())
        lines += [
            f"- {dataset}: хотя бы одна формула разобрана в {int((cov.status == 'parsed').sum())}/{len(cov)} текстов; проверяемые пары {provable}/{len(subset)}; Unknown {len(subset) - provable}; false positives {false_pos}/{len(negatives)} контролируемых отрицательных пар; положительные Equivalent {int((positives.verdict == Verdict.EQUIVALENT.value).sum())}/{len(positives)}."
        ]
    lines += [
        "",
        f"На реальном независимом MathNet dev: хотя бы одна формула разобрана в {real_stats['problem_parse_rate']:.1%} из {real_stats['problems']} задач; выбранная формула канонизируется в {real_stats['canonical_rate']:.1%}; разобрано {real_stats['formula_parse_rate']:.1%} из {real_stats['formulas']} выделенных формул. Это покрытие отдельных формул, а не семантическое понимание всего олимпиадного условия. Подробности: [отдельный отчёт](real_mathnet_parser_report.md).",
        "",
        "![Parser coverage](figures/34_parser_coverage.png)",
        "",
        "## Положительные и сложные отрицательные пары",
        "",
    ]
    for (dataset, model), group in diagnostics.groupby(["dataset_id", "model_id"]):
        observed = group[group.both_observed]
        rate = (
            float(observed.positive_above_hard.mean())
            if len(observed)
            else float("nan")
        )
        lines.append(
            f"- {dataset}, {model}: {rate:.1%} ({len(observed)}/{len(group)} пар с обоими score; для E5/Qwen3 сохранён только top-100, поэтому доля условная)."
        )
    lines += [
        "",
        "![Pair margin](figures/35_pair_margin.png)",
        "",
        "## Устойчивость и ошибки",
        "",
        f"Проверено {len(robustness)} заранее заданных преобразований; совпадение с ожидаемыми метками: {int(robustness.correct.sum())}/{len(robustness)}. Проверки включают переименование переменной, коммутативность, раскрытие и факторизацию, эквивалентные уравнения, смену знака неравенства, изменение коэффициента, границ и ОДЗ. Метка Unknown означает, что класс вне поддерживаемой грамматики.",
        "",
        "![Verdicts by template](figures/33_symbolic_verdicts.png)",
        "",
    ]
    for dataset in ["original_120", "supplemental_80"]:
        sub = per_query[per_query.dataset_id == dataset]
        lines.append(f"### {dataset}: Recall@10 по шаблонам")
        lines.append("")
        pivot = sub.pivot_table(
            index="task_kind", columns="model_id", values="recall@10", aggfunc="mean"
        )
        lines.append(pivot.round(3).to_markdown())
        lines.append("")
    for dataset in ["original_120", "supplemental_80"]:
        sub = per_query[
            (per_query.dataset_id == dataset) & (per_query.model_id == "ast_similarity")
        ]
        bad = sub[sub["hit@1"] == 0]
        good = per_query[
            (per_query.dataset_id == dataset)
            & (per_query.model_id == "symbolic_retrieval")
        ]
        rescued = bad[bad.query_id.isin(good[good["hit@1"] == 1].query_id)]
        if not rescued.empty:
            qid = rescued.iloc[0].query_id
            sample = pairs[(pairs.dataset_id == dataset) & (pairs.query_id == qid)]
            pos = sample[sample.role == "positive"].iloc[0]
            hard = sample[sample.role == "hard_negative"].iloc[0]
            lines += [
                f"Пример {dataset}: AST пропустил положительный документ в top-1, Symbolic Retrieval нашёл. Запрос: `{pos.query_text}`; эквивалент: `{pos.document_text}`; hard negative: `{hard.document_text}`. Вердикты: {pos.verdict} / {hard.verdict}.",
                "",
            ]
    lines += [
        "## Поддержка и ограничения",
        "",
        "Парсер допускает целые и десятичные рациональные числа, одиночные переменные, +, −, ×, ÷, целые степени до 8, скобки, `\\frac`, `\\sin`, `\\cos`, `\\sqrt`, модуль, сравнения и цепочки сравнений. Разбор ограничен длиной, числом токенов, глубиной, операциями и числом формул; произвольный код и SymPy string parser не исполняются. Неизвестные команды, текст внутри формул и общие олимпиадные условия возвращают unsupported/Unknown.",
        "",
        "Доказательство реализовано только для малых полиномов, рациональных функций с явной ОДЗ, простых одномерных равенств/неравенств, двух линейных уравнений и тождеств, которые SymPy сводит к константе. Нормализация имён сохраняет соответствие переменных, числа, знаки и ограничения. Неэквивалентность не выводится из простого отказа доказателя.",
        "",
        f"Очередь ручной проверки содержит {manual_stats['rows']} олимпиадных пар, из них {manual_stats['pending']} ожидают проверки. Скрипт не меняет статус рецензирования. Диагностические колонки парсера не являются экспертной разметкой. Retrieval-метрики по ним не считались.",
        "",
        "## Воспроизведение",
        "",
        "`python scripts/run_symbolic_experiments.py`; затем `python -m pytest -q`. Входы и выходы зафиксированы в `reports/symbolic_manifest.json`; строки запросов и выдачи находятся в `reports/symbolic_per_query.csv` и `reports/symbolic_predictions.jsonl`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    config_path = ROOT / "configs/symbolic.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    np.random.seed(config["seed"])
    datasets = {}
    for item in config["datasets"]:
        path = ROOT / item["path"]
        documents, queries, qrels = load_verified_dev(path)
        datasets[item["id"]] = {
            "path": path,
            "documents": documents,
            "queries": queries,
            "qrels": qrels,
        }
    old_results, old_details, old_predictions = _validate_reused_dense(config, datasets)
    results, details, predictions, diagnostics = [], [], [], []
    factories = {
        "tfidf_word_1": lambda: TfidfWordRetriever((1, 1)),
        "math_bm25_raw": lambda: MathAwareBM25Retriever(normalize_notation=False),
        "ast_similarity": lambda: AstSimilarityRetriever(config["candidate_limit"]),
        "symbolic_retrieval": lambda: SymbolicRetriever(config["candidate_limit"]),
    }
    for dataset_id, data in datasets.items():
        for model_id, factory in factories.items():
            print(f"Running {dataset_id}/{model_id}", flush=True)
            model = factory()
            summary, per_query, predicted = evaluate_model(
                model,
                data["documents"],
                data["queries"],
                data["qrels"],
                ROOT / "data/indices" / f"stage5_{dataset_id}_{model_id}.joblib",
                warmup=config["warmup_queries"],
                top_k=config["top_k"],
            )
            results.append(
                {
                    **summary,
                    "dataset_id": dataset_id,
                    "model_id": model_id,
                    "provenance": "stage5_rerun",
                }
            )
            details.extend(
                {**row, "dataset_id": dataset_id, "model_id": model_id}
                for row in per_query
            )
            predictions.extend(
                {**row, "dataset_id": dataset_id, "model_id": model_id}
                for row in predicted
            )
            diagnostics.extend(_pair_diagnostics(dataset_id, model_id, data, {}, model))
        for model_id in ["e5_raw", "qwen3_raw"]:
            row = (
                old_results[
                    (old_results.dataset_id == dataset_id)
                    & (old_results.model_id == model_id)
                ]
                .iloc[0]
                .to_dict()
            )
            results.append({**row, "provenance": "stage4_sha_verified"})
            details.extend(
                old_details[
                    (old_details.dataset_id == dataset_id)
                    & (old_details.model_id == model_id)
                ].to_dict("records")
            )
            for query in data["queries"]:
                predictions.append(
                    old_predictions[(dataset_id, model_id, query["query_id"])]
                )
            diagnostics.extend(
                _pair_diagnostics(dataset_id, model_id, data, old_predictions)
            )
    results_frame, detail_frame = pd.DataFrame(results), pd.DataFrame(details)
    diagnostic_frame = pd.DataFrame(diagnostics)
    results_frame.to_csv(ROOT / "reports/symbolic_results.csv", index=False)
    detail_frame.to_csv(ROOT / "reports/symbolic_per_query.csv", index=False)
    diagnostic_frame.to_csv(ROOT / "reports/symbolic_pair_diagnostics.csv", index=False)
    with (ROOT / "reports/symbolic_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    pairs, coverage = _equivalence_diagnostics(datasets)
    pairs.to_csv(ROOT / "reports/symbolic_equivalence_pairs.csv", index=False)
    coverage.to_csv(ROOT / "reports/symbolic_parse_coverage.csv", index=False)
    real, real_stats = _real_coverage(ROOT / config["real_dev"])
    real.to_csv(ROOT / "reports/real_mathnet_parser_coverage.csv", index=False)
    _real_coverage_report(real, real_stats)
    robustness = []
    for kind, a, b, expected, proof in ROBUSTNESS_CASES:
        actual = check_equivalence(parse_problem(a), parse_problem(b)).verdict
        robustness.append(
            {
                "transformation": kind,
                "left": a,
                "right": b,
                "expected": expected.value,
                "actual": actual.value,
                "correct": expected == actual,
                "justification": proof,
            }
        )
    robustness_frame = pd.DataFrame(robustness)
    robustness_frame.to_csv(ROOT / "reports/symbolic_robustness.csv", index=False)
    manual = _manual_review(ROOT / config["manual_review"])
    _figures(results_frame, pairs, real, diagnostic_frame)
    _report(
        results_frame,
        detail_frame,
        pairs,
        coverage,
        real_stats,
        manual,
        robustness_frame,
        diagnostic_frame,
    )
    output_files = [
        "symbolic_results.csv",
        "symbolic_per_query.csv",
        "symbolic_predictions.jsonl",
        "symbolic_pair_diagnostics.csv",
        "symbolic_equivalence_pairs.csv",
        "symbolic_parse_coverage.csv",
        "real_mathnet_parser_coverage.csv",
        "real_mathnet_parser_report.md",
        "symbolic_robustness.csv",
        "symbolic_report.md",
        "figures/31_symbolic_quality.png",
        "figures/32_symbolic_latency.png",
        "figures/33_symbolic_verdicts.png",
        "figures/34_parser_coverage.png",
        "figures/35_pair_margin.png",
    ]
    manifest = {
        "config_sha256": sha(config_path),
        "dense_manifest_sha256": sha(ROOT / config["dense_manifest"]),
        "dataset_manifests": {
            key: sha(value["path"] / "manifest.json") for key, value in datasets.items()
        },
        "code_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "src/preprocessing/math_parser.py",
                ROOT / "src/features/math_ast.py",
                ROOT / "src/features/equivalence.py",
                ROOT / "src/features/symbolic.py",
                ROOT / "src/features/robustness.py",
                ROOT / "src/retrieval/symbolic.py",
                ROOT / "scripts/build_symbolic_notebook.py",
                Path(__file__),
            ]
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "sympy",
                "numpy",
                "pandas",
                "scikit-learn",
                "pyarrow",
                "matplotlib",
            ]
        },
        "outputs": {name: sha(ROOT / "reports" / name) for name in output_files},
        "manual_review_sha256": sha(ROOT / config["manual_review"]),
        "real_coverage": real_stats,
        "manual_review": manual,
    }
    (ROOT / "reports/symbolic_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        results_frame[
            ["dataset_id", "model_id", "hit@1", "recall@10", "recall@100", "mrr@10"]
        ].to_string(index=False)
    )
    print("Real MathNet parser coverage:", real_stats)


if __name__ == "__main__":
    main()
