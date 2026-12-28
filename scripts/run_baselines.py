"""Run preregistered classical baselines on verified synthetic dev only."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.benchmark import evaluate_model, load_verified_dev  # noqa: E402
from src.preprocessing.verified_dev import build_verified_dev, sha256  # noqa: E402
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever  # noqa: E402
from src.retrieval.tfidf import TfidfCharRetriever, TfidfWordRetriever  # noqa: E402

CONFIG = ROOT / "configs/baselines.yaml"
DEV = ROOT / "data/processed/baseline_dev"
RUNS = ROOT / "reports/baseline_runs"
INDICES = ROOT / "data/indices"
FIGURES = ROOT / "reports/figures"
REPORTS = ROOT / "reports"


def build_model(config: dict):
    family = config["family"]
    if family == "tfidf_word":
        return TfidfWordRetriever(tuple(config["ngram_range"]))
    if family == "tfidf_char":
        return TfidfCharRetriever(tuple(config["ngram_range"]))
    if family == "bm25":
        return BM25Retriever(config["k1"], config["b"])
    if family == "math_bm25":
        return MathAwareBM25Retriever(
            config["k1"],
            config["b"],
            config["normalize_notation"],
            config["canonicalize_variables"],
        )
    raise ValueError(f"Unknown family: {family}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_stage2() -> str:
    path = ROOT / "data/processed/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        target = ROOT / "data/processed" / entry["path"]
        if target.stat().st_size != entry["size"] or sha256(target) != entry["sha256"]:
            raise ValueError(f"Stage-2 artifact failed integrity check: {target}")
    return sha256(path)


def run_one(experiment: dict, config: dict) -> None:
    documents, queries, qrels = load_verified_dev(DEV)
    model = build_model(experiment)
    RUNS.mkdir(parents=True, exist_ok=True)
    INDICES.mkdir(parents=True, exist_ok=True)
    model_id = experiment["id"]
    summary, per_query, predictions = evaluate_model(
        model,
        documents,
        queries,
        qrels,
        INDICES / f"{model_id}.joblib",
        warmup=config["warmup_queries"],
        top_k=config["top_k"],
    )
    summary.update(
        {
            "model_id": model_id,
            "family": experiment["family"],
            "parameters": json.dumps(
                {k: v for k, v in experiment.items() if k not in {"id", "family"}},
                sort_keys=True,
            ),
        }
    )
    (RUNS / f"{model_id}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(
        RUNS / f"{model_id}_per_query.csv",
        [dict(model_id=model_id, **row) for row in per_query],
    )
    with (RUNS / f"{model_id}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps({"model_id": model_id, **row}) + "\n")
    # Check serialization roundtrip on one query.
    restored = type(model).load(INDICES / f"{model_id}.joblib")
    if restored.search(queries[0]["text"], 10) != model.search(queries[0]["text"], 10):
        raise RuntimeError(f"Serialization changed results for {model_id}")
    print(
        f"{model_id}: hit@1={summary['hit@1']:.3f}, recall@10={summary['recall@10']:.3f}",
        flush=True,
    )


def plot_results(rows: list[dict], per_query: list[dict]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = [row["model_id"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, metric in zip(axes, ("hit@1", "recall@10")):
        ax.barh(
            names[::-1], [float(row[metric]) for row in rows][::-1], color="#277da1"
        )
        ax.set_xlim(0, 1)
        ax.set_title(metric + " on verified dev")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "11_baseline_quality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    primary = {"tfidf_word_1", "tfidf_char_35", "bm25_default", "math_bm25_raw"}
    for row in rows:
        if row["model_id"] not in primary:
            continue
        axes[0].scatter(float(row["latency_p95_ms"]), float(row["recall@10"]), s=65)
        axes[0].annotate(
            row["model_id"],
            (float(row["latency_p95_ms"]), float(row["recall@10"])),
            fontsize=8,
            xytext=(5, 6),
            textcoords="offset points",
        )
    for row in rows:
        axes[1].bar(row["model_id"], float(row["index_bytes"]) / 2**20)
    axes[0].set_xlabel("P95 query latency (ms)")
    axes[0].set_ylabel("Recall@10")
    axes[0].set_title("Quality and speed: four baseline methods")
    axes[1].tick_params(axis="x", rotation=65, labelsize=7)
    axes[1].set_ylabel("Serialized index (MiB)")
    axes[1].set_title("Index size")
    fig.tight_layout()
    fig.savefig(FIGURES / "12_baseline_cost.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    task_kinds = sorted({row["task_kind"] for row in per_query})
    values = np.array(
        [
            [
                np.mean(
                    [
                        float(row["hit@1"])
                        for row in per_query
                        if row["model_id"] == name and row["task_kind"] == kind
                    ]
                )
                for kind in task_kinds
            ]
            for name in names
        ]
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(task_kinds)), task_kinds, rotation=25, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(task_kinds)):
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if values[i, j] > 0.65 else "black",
            )
    ax.set_title("Hit@1 by symbolic task kind")
    fig.colorbar(image, ax=ax, label="Hit@1")
    fig.tight_layout()
    fig.savefig(FIGURES / "13_baseline_by_task.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_report(
    rows: list[dict], per_query: list[dict], predictions: list[dict]
) -> None:
    queries = {
        row["query_id"]: row
        for row in pq.read_table(DEV / "queries.parquet").to_pylist()
    }
    corpus = {
        row["doc_id"]: row for row in pq.read_table(DEV / "corpus.parquet").to_pylist()
    }
    gold = {
        row["query_id"]: row["doc_id"]
        for row in pq.read_table(DEV / "qrels.parquet").to_pylist()
    }
    best = max(rows, key=lambda row: float(row["recall@10"]))
    by_id = {row["model_id"]: row for row in rows}
    lines = [
        "# Classical IR baselines: verified development benchmark",
        "",
        "Это фактический запуск на **120** программно проверенных синтетических запросах "
        "из 120 отдельных семейств и общем корпусе **360** документов. Четыре типа задач: "
        "раскрытие скобок, линейные уравнения, сокращение дроби с областью определения, "
        "линейные неравенства. Для каждого запроса SymPy подтверждает ровно один "
        "эквивалент во всём корпусе. Олимпиадные `manual_pending` qrels и официальный "
        "MathNet-Retrieve не использовались.",
        "",
        "## Результаты",
        "",
        "| Конфигурация | Hit@1 | Recall@5 | Recall@10 | Recall@100 | MRR@10 | NDCG@10 | P50/P95, ms | Индекс, MiB | Build, s | Peak RSS, MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model_id']} | {float(row['hit@1']):.3f} | "
            f"{float(row['recall@5']):.3f} | {float(row['recall@10']):.3f} | "
            f"{float(row['recall@100']):.3f} | {float(row['mrr@10']):.3f} | "
            f"{float(row['ndcg@10']):.3f} | {float(row['latency_p50_ms']):.2f}/"
            f"{float(row['latency_p95_ms']):.2f} | "
            f"{float(row['index_bytes']) / 2**20:.2f} | "
            f"{float(row['build_seconds']):.2f} | "
            f"{float(row['observed_peak_rss_mb']):.1f} |"
        )
    lines += [
        "",
        "Hit@K и Recall@K численно равны здесь, потому что на запрос одна "
        "положительная связь. Размер индекса — сериализованный файл. RSS — наблюдаемый "
        "пик отдельного процесса, включая загрузку Python и dev-данных; P50/P95 — "
        "после пяти прогревочных запросов, один запрос за раз, top-100. Нулевые score "
        "включены для полного top-K; ничьи разрешаются по непрозрачному ID. Совпадения "
        "на нулевом score зависят от этого порядка и требуют осторожной интерпретации. Абсолютные "
        "задержки зависят от машины и ОС.",
        "",
        "![Качество](figures/11_baseline_quality.png)",
        "",
        "![Скорость и индекс](figures/12_baseline_cost.png)",
        "",
        "![Качество по типам задач](figures/13_baseline_by_task.png)",
        "",
        "## Предзаданные сравнения",
        "",
        f"На этом dev-наборе наибольший Recall@10 у **{best['model_id']}** "
        f"({float(best['recall@10']):.3f}). Word 1/1–2, char 3–5/2–6, два "
        "изолированных изменения параметров BM25 и три режима математической "
        "токенизации заданы в `configs/baselines.yaml` до запуска. Эти десять "
        "конфигураций не образуют масштабного подбора. Отдельные строки и полный "
        "top-100 находятся в `reports/baseline_per_query.csv` и "
        "`reports/baseline_predictions.jsonl`.",
        "",
        f"На dev разница Recall@10 между математическим BM25 без нормализации и "
        f"обычным BM25: **{float(by_id['math_bm25_raw']['recall@10']) - float(by_id['bm25_default']['recall@10']):+.3f}**. "
        f"Дополнительная нормализация обозначений меняет Recall@10 на "
        f"**{float(by_id['math_bm25_notation']['recall@10']) - float(by_id['math_bm25_raw']['recall@10']):+.3f}**, "
        f"канонизация переменных — ещё на "
        f"**{float(by_id['math_bm25_variables']['recall@10']) - float(by_id['math_bm25_notation']['recall@10']):+.3f}**. "
        "Это не оценка статистической значимости; изменения параметров BM25 и диапазонов "
        "n-грамм видны по строкам таблицы.",
        "",
        "## Реальные ошибки и успехи",
        "",
        "Ниже — первые запросы каждого типа из сохранённой выдачи `math_bm25_variables`. "
        "Роль документа присоединена только после поиска.",
        "",
    ]
    for kind in (
        "expansion",
        "linear_equation",
        "rational_domain",
        "linear_inequality",
    ):
        prediction = next(
            p
            for p in predictions
            if p["model_id"] == "math_bm25_variables"
            and queries[p["query_id"]]["task_kind"] == kind
        )
        qid = prediction["query_id"]
        hits = prediction["hits"]
        top = corpus[hits[0]["doc_id"]] if hits else None
        gold_rank = next(
            (hit["rank"] for hit in hits if hit["doc_id"] == gold[qid]), None
        )
        lines += [
            f"### {kind}: gold rank {gold_rank if gold_rank else '>100 / не выдан'}",
            "",
            f"Запрос: {queries[qid]['text']}",
            "",
            f"Первый результат: {top['text'] if top else 'нет кандидатов'} "
            f"(`{top['role'] if top else 'none'}`)",
            "",
            f"Проверенный положительный документ: {corpus[gold[qid]]['text']}",
            "",
        ]
    lines += [
        "Смена переменной и формулировки в положительных примерах снижает "
        "поверхностное совпадение; близкие отрицательные меняют коэффициент, знак "
        "отношения или область определения. Распределение ошибок по типам задач "
        "видно на тепловой карте. Это контролируемые алгебраические случаи, а не "
        "олимпиадные задачи.",
        "",
        "## H1 и ограничения",
        "",
        "По этому запуску **нельзя подтвердить H1**: её критерий требует независимой "
        "оценки на официальном `hard` после фиксации конфигураций и сравнения "
        "математической нормализации с контролем при доверительном интервале. "
        "Здесь лишь 120 искусственных запросов четырёх шаблонов; сравнение полезно "
        "для проверки реализации и выявления ошибок токенизации. Официальный тест "
        "не открывался в этом эксперименте. Следующий этап может использовать эти "
        "конфигурации как заранее заданные baseline, но вывод об обобщении на "
        "олимпиадные задачи пока невозможен.",
        "",
    ]
    (REPORTS / "baseline_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", help="Internal single-model subprocess mode")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    experiments = config["experiments"]
    if len({item["id"] for item in experiments}) != len(experiments):
        raise ValueError("Duplicate experiment IDs")
    if args.one:
        experiment = next(
            (item for item in experiments if item["id"] == args.one), None
        )
        if experiment is None:
            raise ValueError(f"Unknown experiment: {args.one}")
        run_one(experiment, config)
        return
    stage2_manifest_hash = verify_stage2()
    build_verified_dev(DEV, config["seed"], config["verified_dev_per_kind"])
    load_verified_dev(DEV)
    RUNS.mkdir(parents=True, exist_ok=True)
    for experiment in experiments:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", experiment["id"]],
            cwd=ROOT,
            check=True,
        )
    rows = [
        json.loads((RUNS / f"{item['id']}.json").read_text(encoding="utf-8"))
        for item in experiments
    ]
    per_query = []
    predictions = []
    for item in experiments:
        with (RUNS / f"{item['id']}_per_query.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            per_query.extend(csv.DictReader(stream))
        with (RUNS / f"{item['id']}_predictions.jsonl").open(
            encoding="utf-8"
        ) as stream:
            predictions.extend(json.loads(line) for line in stream)
    write_csv(REPORTS / "baseline_results.csv", rows)
    write_csv(REPORTS / "baseline_per_query.csv", per_query)
    with (REPORTS / "baseline_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row) + "\n")
    plot_results(rows, per_query)
    write_report(rows, per_query, predictions)
    manifest = {
        "config_sha256": sha256(CONFIG),
        "stage2_manifest_sha256": stage2_manifest_hash,
        "verified_dev_manifest_sha256": sha256(DEV / "manifest.json"),
        "seed": config["seed"],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "package_versions": {
            name: version(name)
            for name in ("numpy", "scipy", "scikit-learn", "psutil", "sympy", "pyarrow")
        },
        "code_sha256": {
            name: sha256(ROOT / name)
            for name in (
                "scripts/run_baselines.py",
                "src/preprocessing/verified_dev.py",
                "src/preprocessing/math_tokenizer.py",
                "src/retrieval/base.py",
                "src/retrieval/tfidf.py",
                "src/retrieval/bm25.py",
                "src/evaluation/metrics.py",
                "src/evaluation/benchmark.py",
            )
        },
        "experiments": [item["id"] for item in experiments],
        "index_sha256": {
            item["id"]: sha256(INDICES / f"{item['id']}.joblib") for item in experiments
        },
        "results_sha256": sha256(REPORTS / "baseline_results.csv"),
        "per_query_sha256": sha256(REPORTS / "baseline_per_query.csv"),
        "predictions_sha256": sha256(REPORTS / "baseline_predictions.jsonl"),
    }
    (REPORTS / "baseline_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote reports/baseline_results.csv and baseline_report.md", flush=True)


if __name__ == "__main__":
    main()
