"""Create figures and a traceable report from saved stage-4 predictions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def build() -> None:
    results = pd.read_csv(REPORTS / "dense_results.csv")
    per = pd.read_csv(REPORTS / "dense_per_query.csv")
    manifest = json.loads((REPORTS / "dense_manifest.json").read_text(encoding="utf-8"))
    models = list(dict.fromkeys(results.model_id))
    datasets = ["original_120", "supplemental_80"]
    colors = [
        "#577590"
        if name in {"tfidf_word_1", "bm25_default", "math_bm25_raw"}
        else "#f3722c"
        for name in models
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True)
    for ax, dataset in zip(axes, datasets):
        values = results[results.dataset_id == dataset].set_index("model_id")
        scores = [
            float(values.loc[name, "recall@10"]) if name in values.index else np.nan
            for name in models
        ]
        ax.barh(models[::-1], scores[::-1], color=colors[::-1])
        ax.set_title(f"Recall@10 — {dataset}")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "21_dense_quality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    original = results[results.dataset_id == "original_120"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for _, row in original.iterrows():
        axes[0].scatter(
            row.latency_p95_ms,
            row["recall@10"],
            s=85,
            label=row.model_id,
            color=("#577590" if row.family == "classical" else "#f3722c"),
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("P95 latency per query (ms, log scale)")
    axes[0].set_ylabel("Recall@10")
    axes[0].set_title("Quality and end-to-end query time")
    axes[0].legend(fontsize=8, loc="best")
    dense = original[original.family == "dense"]
    x = np.arange(len(dense))
    axes[1].bar(
        x - 0.18,
        dense.encode_p95_ms,
        width=0.36,
        label="query encoding",
        color="#f3722c",
    )
    axes[1].bar(
        x + 0.18,
        dense.vector_search_p95_ms,
        width=0.36,
        label="FAISS search",
        color="#277da1",
    )
    axes[1].set_xticks(x, dense.model_id, rotation=25, ha="right")
    axes[1].set_ylabel("P95 (ms)")
    axes[1].set_title("Dense query time components")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "22_dense_latency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    raw_ids = [name for name in ("e5_raw", "bge_m3_raw", "qwen3_raw") if name in models]
    fig, axes = plt.subplots(
        1, len(raw_ids), figsize=(5 * len(raw_ids), 4), squeeze=False
    )
    for ax, name in zip(axes[0], raw_ids):
        subset = per[(per.model_id == name) & (per.dataset_id == "original_120")]
        values = [
            subset.cosine_positive.dropna().to_numpy(),
            subset.cosine_hard_negative.dropna().to_numpy(),
            subset.cosine_random_negative.dropna().to_numpy(),
        ]
        lower = min(float(np.min(x)) for x in values) - 0.02
        upper = max(float(np.max(x)) for x in values) + 0.02
        bins = np.linspace(lower, upper, 22)
        for data, label, color in zip(
            values,
            ("positive", "hard negative", "random"),
            ("#43aa8b", "#f94144", "#577590"),
        ):
            ax.hist(data, bins=bins, alpha=0.5, label=label, color=color)
        ax.set_title(name)
        ax.set_xlabel("Cosine similarity")
        ax.set_ylabel("Pairs")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "23_dense_cosine.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), layout="constrained")
    for ax, dataset in zip(axes, datasets):
        matrix = per[per.dataset_id == dataset].pivot_table(
            index="model_id", columns="task_kind", values="recall@10", aggfunc="mean"
        )
        matrix = matrix.reindex([name for name in models if name in matrix.index])
        image = ax.imshow(
            matrix.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto"
        )
        ax.set_xticks(
            range(len(matrix.columns)), matrix.columns, rotation=35, ha="right"
        )
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        ax.set_title(dataset)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{matrix.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix.iloc[i, j] > 0.65 else "black",
                )
    fig.colorbar(image, ax=axes, label="Recall@10", shrink=0.7, fraction=0.03, pad=0.02)
    fig.savefig(FIGURES / "24_dense_by_task.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    subset = per[per.dataset_id == "original_120"].copy()
    subset["length_bin"] = pd.qcut(subset.query_chars, q=4, duplicates="drop")
    for name in ["math_bm25_raw", *raw_ids]:
        values = (
            subset[subset.model_id == name]
            .groupby("length_bin", observed=True)["recall@10"]
            .mean()
        )
        ax.plot(range(len(values)), values, marker="o", label=name)
    bins = (
        subset[subset.model_id == "math_bm25_raw"]
        .groupby("length_bin", observed=True)
        .size()
        .index
    )
    ax.set_xticks(range(len(bins)), [str(x) for x in bins], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall@10")
    ax.set_xlabel("Query length in characters")
    ax.set_title("Length sensitivity on the original controlled set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "25_dense_length.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Dense Retrieval: frozen encoders on independent verified dev",
        "",
        "Сравнение выполнено на двух **раздельных** контролируемых наборах: исходный "
        "benchmark этапа 3 (120 запросов, 360 документов, 4 шаблона) и "
        "дополнительный набор (80 запросов, 240 документов, ещё 4 шаблона). "
        "Для каждого запроса положительный документ и hard negative проверены SymPy. "
        "Это синтетические семейства, а не экспертные олимпиадные qrels. Во всех "
        "экспериментах использованы одинаковые запросы и корпус внутри соответствующего набора. "
        "Официальный MathNet-Retrieve не использовался.",
        "",
        "## Модели и протокол",
        "",
        "Модели загружены локально по полным commit SHA из `configs/dense.yaml` и работают "
        "без дообучения. [E5-small](https://huggingface.co/intfloat/multilingual-e5-small) "
        "использует префиксы `query:`/`passage:`, mean pooling, 512 токенов. "
        "[BGE-M3](https://huggingface.co/BAAI/bge-m3) не требует query instruction, "
        "использует CLS pooling; лимит 8192 токенов. "
        "[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) "
        "использует английскую задачу-инструкцию для запроса, left padding и "
        "last-token pooling; лимит 8192 токенов. Все векторы L2-нормализованы; "
        "точный поиск — FAISS `IndexFlatIP`. Параметры токенизации: динамический padding, "
        "truncation до указанного лимита; фактические условия существенно короче. "
        "Inference выполнялся в `torch.inference_mode()` на локальном Intel Arc A380 (XPU).",
        "",
        "На этой XPU Qwen3 с пакетами разной длины выдавал нечисловые векторы "
        "при стандартном attention (в том числе в `float32`); для итогового "
        "запуска установлен `float32` и `eager attention`. Кеши нечисловых "
        "векторов не используются. Это техническая особенность данного окружения, "
        "а не оценка модели в другом режиме.",
        "",
        "## Результаты",
        "",
        "| Набор | Модель | Hit@1 | R@5 | R@10 | R@100 | MRR@10 | NDCG@10 | P50/P95, ms | Индекс, MiB | Build, s | Peak RAM/VRAM, MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        vram = "—" if pd.isna(row.peak_vram_mb) else f"{row.peak_vram_mb:.0f}"
        lines.append(
            f"| {row.dataset_id} | {row.model_id} | {row['hit@1']:.3f} | "
            f"{row['recall@5']:.3f} | {row['recall@10']:.3f} | "
            f"{row['recall@100']:.3f} | {row['mrr@10']:.3f} | "
            f"{row['ndcg@10']:.3f} | {row.latency_p50_ms:.1f}/{row.latency_p95_ms:.1f} | "
            f"{row.index_bytes / 2**20:.2f} | {row.build_seconds:.1f} | "
            f"{row.peak_ram_mb:.0f}/{vram} |"
        )
    lines += [
        "",
        "Build включает загрузку весов и создание/загрузку embedding-кеша; "
        "в `dense_results.csv` эти фазы разделены на `model_load_seconds`, "
        "`document_encode_seconds` и `index_build_seconds`. `cache_hit` указывает "
        "повторное использование корпуса. RAM — наблюдаемый пик процесса, VRAM — "
        "пиковая память, выделенная PyTorch; RAM dense измеряется с шагом 50 мс, "
        "а RAM классических методов включает импортированный в общем процессе PyTorch. "
        "Индексы не включают веса энкодера. "
        "Абсолютное время зависит от устройства и кеша. Нулевые и отрицательные "
        "scores входят в полный top-100, равные scores упорядочены по непрозрачному ID. "
        "На этих наборах Hit@K и Recall@K численно равны из-за одного gold на запрос.",
        "",
        f"Проверка точного поиска: число несовпадений полного top-100 между FAISS "
        f"и NumPy по всем dense-запросам — "
        f"{int(results.faiss_numpy_rank_mismatches.fillna(0).sum())}.",
        "",
        "![Качество](figures/21_dense_quality.png)",
        "",
        "![Время](figures/22_dense_latency.png)",
        "",
        "## Pairwise similarity и ошибки",
        "",
        "![Распределения cosine](figures/23_dense_cosine.png)",
        "",
        "| Набор | Модель | Доля near misses с cosine ≥ positive | Медиана positive − near miss |",
        "|---|---|---:|---:|",
    ]
    for dataset in datasets:
        for name in raw_ids:
            data = per[(per.model_id == name) & (per.dataset_id == dataset)]
            gap = data.cosine_positive - data.cosine_hard_negative
            lines.append(
                f"| {dataset} | {name} | {(gap <= 0).mean():.3f} | {gap.median():+.3f} |"
            )
    lines += [
        "",
        "Доля случаев, когда hard negative занял top-1 на исходном наборе: "
        + "; ".join(
            f"{name} — {(per[(per.model_id == name) & (per.dataset_id == 'original_120')].top1_role == 'hard_negative').mean():.3f}"
            for name in raw_ids
        )
        + ".",
    ]
    lines += [
        "",
        "`cosine` вычислен для положительного, hard negative и случайного документа "
        "того же контролируемого семейства. Эта доля измеряет различение эквивалента "
        "и лексически близкого near miss без полного ранжирования корпуса.",
        "",
        "![По шаблонам](figures/24_dense_by_task.png)",
        "",
        "![По длине](figures/25_dense_length.png)",
        "",
        "Изменение переменных проверяется во всех положительных парах, особенно в "
        "линейных уравнениях и системах. Изменение знаков и операций проверяется "
        "в неравенствах, интервалах, дробях и тригонометрических выражениях. "
        "Разбиение по длине не отделяет длину от типа шаблона и не является "
        "причинным экспериментом.",
        "",
    ]
    for dataset in datasets:
        local = per[per.dataset_id == dataset]
        bm = local[local.model_id == "math_bm25_raw"].set_index("query_id")
        for name in raw_ids:
            dense_rows = local[local.model_id == name].set_index("query_id")
            if dense_rows.empty:
                continue
            shared = dense_rows.index.intersection(bm.index)
            wins = int(
                (
                    dense_rows.loc[shared, "recall@10"] > bm.loc[shared, "recall@10"]
                ).sum()
            )
            losses = int(
                (
                    dense_rows.loc[shared, "recall@10"] < bm.loc[shared, "recall@10"]
                ).sum()
            )
            lines.append(
                f"{dataset}, {name} против math BM25 по отдельным запросам: "
                f"{wins} выигрышей, {losses} проигрышей по Recall@10."
            )
    lines += ["", "### Примеры превосходства одной модели над другой", ""]
    for dataset in datasets:
        local = per[per.dataset_id == dataset]
        bm = local[local.model_id == "math_bm25_raw"].set_index("query_id")
        folder = ROOT / (
            "data/processed/baseline_dev"
            if dataset == "original_120"
            else "data/processed/dense_dev"
        )
        query_text = {
            row["query_id"]: row["text"]
            for row in pq.read_table(folder / "queries.parquet").to_pylist()
        }
        doc_text = {
            row["doc_id"]: row["text"]
            for row in pq.read_table(folder / "corpus.parquet").to_pylist()
        }
        for label, relation in (
            ("Dense лучше math BM25", 1),
            ("Math BM25 лучше Dense", -1),
        ):
            found = None
            for compare_name in ("qwen3_raw", "bge_m3_raw", "e5_raw"):
                if compare_name not in models:
                    continue
                dense_rows = local[local.model_id == compare_name].set_index("query_id")
                delta = dense_rows["recall@10"] - bm["recall@10"]
                matches = delta[delta * relation > 0]
                if not matches.empty:
                    found = (compare_name, dense_rows, matches.index[0])
                    break
            if found is None:
                continue
            compare_name, dense_rows, qid = found
            dense_row, bm_row = dense_rows.loc[qid], bm.loc[qid]
            dense_rank = (
                ">100"
                if pd.isna(dense_row.first_relevant_rank)
                else str(int(dense_row.first_relevant_rank))
            )
            bm_rank = (
                ">100"
                if pd.isna(bm_row.first_relevant_rank)
                else str(int(bm_row.first_relevant_rank))
            )
            lines += [
                f"**{dataset}: {label} на {qid}**",
                "",
                f"Запрос: {query_text[qid]}",
                "",
                f"{compare_name}: top-1 {doc_text[dense_row.top1_doc_id]} "
                f"(gold rank {dense_rank}).",
                "",
                f"math BM25: top-1 {doc_text[bm_row.top1_doc_id]} "
                f"(gold rank {bm_rank}).",
                "",
            ]
    lines += ["### Проверяемые примеры выдачи", ""]
    chosen = "qwen3_raw" if "qwen3_raw" in models else raw_ids[0]
    for dataset in datasets:
        folder = ROOT / (
            "data/processed/baseline_dev"
            if dataset == "original_120"
            else "data/processed/dense_dev"
        )
        queries = {
            row["query_id"]: row
            for row in pq.read_table(folder / "queries.parquet").to_pylist()
        }
        docs = {
            row["doc_id"]: row
            for row in pq.read_table(folder / "corpus.parquet").to_pylist()
        }
        gold = {
            row["query_id"]: row["doc_id"]
            for row in pq.read_table(folder / "qrels.parquet").to_pylist()
        }
        local = per[(per.dataset_id == dataset) & (per.model_id == chosen)]
        for role in ("positive", "hard_negative"):
            sample = local[local.top1_role == role].head(1)
            if sample.empty:
                continue
            item = sample.iloc[0]
            query = queries[item.query_id]
            lines += [
                f"**{dataset}, {chosen}, top-1 = {role}**",
                "",
                f"Запрос: {query['text']}",
                "",
                f"Top-1: {docs[item.top1_doc_id]['text']}",
                "",
                f"Gold: {docs[gold[item.query_id]]['text']}",
                "",
            ]
    lines += [
        "## Неполная разметка расширенного корпуса",
        "",
        "Файл `data/processed/dense_dev/expanded_corpus_unjudged.parquet` содержит "
        "600 контролируемых документов двух наборов и 200 задач из очищенного "
        "независимого MathNet dev-пула. Последние помечены `unjudged`: среди них "
        "могут быть дополнительные эквиваленты. Для корпуса 800 документов метрики "
        "не рассчитывались; он подготовлен для будущей ручной проверки. "
        "Олимпиадные пары `manual_pending` этапа 2 остаются в очереди ручной проверки.",
        "",
        "## Выбор кандидата и ограничения",
        "",
    ]
    raw = original.set_index("model_id")
    candidate = (
        "e5_raw" if "e5_raw" in raw.index else raw[raw.family == "dense"].index[0]
    )
    qwen = raw.loc["qwen3_raw"] if "qwen3_raw" in raw.index else None
    lines += [
        f"Кандидат для будущего дообучения на доступной Arc A380 — **{candidate}**: "
        f"Recall@10={raw.loc[candidate, 'recall@10']:.3f}, "
        f"P95={raw.loc[candidate, 'latency_p95_ms']:.1f} мс и "
        f"пик выделенной VRAM={raw.loc[candidate, 'peak_vram_mb']:.0f} MiB. "
        + (
            f"Qwen3 имеет более высокий Recall@10 "
            f"({qwen['recall@10']:.3f}) и Recall@100 ({qwen['recall@100']:.3f}), "
            f"но P95={qwen['latency_p95_ms']:.1f} мс и "
            f"VRAM={qwen['peak_vram_mb']:.0f} MiB. "
            if qwen is not None
            else ""
        )
        + "Выбор E5 основан на стоимости будущих экспериментов и его сравнительно "
        "лучшем результате на дополнительных шаблонах; это не выбор лучшей "
        "замороженной модели по исходному Recall@10. "
        "Это рабочий выбор для следующего этапа, а не доказательство превосходства "
        "на реальных олимпиадных задачах. Синтетические наборы состоят из восьми "
        "шаблонов; измерения на реальном расширенном корпусе невозможны без "
        "дополнительной разметки. Официальный тест не использовался для выбора.",
        "",
    ]
    if manifest["failures"]:
        lines += [
            "Технически недоступные модели: " + ", ".join(manifest["failures"]),
            "",
        ]
    (REPORTS / "dense_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build()
