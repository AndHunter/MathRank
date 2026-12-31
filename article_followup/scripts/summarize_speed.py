"""Validate frozen control rankings and summarize repeated CPU timings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"
FIGURE = OUT / "speed_p50_p95.png"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    protocol = json.loads((OUT / "speed_protocol.json").read_text(encoding="utf-8"))
    timings = pd.read_parquet(OUT / "speed_per_query.parquet")
    expected = 9 * (3 * 1000 + 1)
    if len(timings) != expected or timings.method.nunique() != 9:
        raise ValueError(f"Incomplete raw timing table: {len(timings)} != {expected}")
    for (run, method), group in timings[timings.run_id != "cold"].groupby(
        ["run_id", "method"]
    ):
        if len(group) != 1000 or set(group.query_id) != set(
            protocol["timed_query_ids"]
        ):
            raise ValueError(f"Timing sample differs: {run}/{method}")
    summary = pd.read_csv(OUT / "speed_summary.csv")
    if len(summary) != 27:
        raise ValueError("Missing method repetitions")
    controls = json.loads(
        (OUT / "speed_control_rankings.json").read_text(encoding="utf-8")
    )
    query_ids = [
        json.loads(line)["_id"]
        for line in (ROOT / "data/raw/mathnet_retrieve/easy/queries.jsonl").open(
            encoding="utf-8"
        )
    ]
    position = {qid: i for i, qid in enumerate(query_ids)}
    if len(position) != 15000:
        raise ValueError("Official query IDs differ")
    qrels = {}
    frozen = json.loads(
        (ROOT / "reports/final_experiment_manifest.json").read_text(encoding="utf-8")
    )
    for tier in ("easy", "medium", "hard"):
        relative = f"data/raw/mathnet_retrieve/{tier}/qrels/test.jsonl"
        if sha(ROOT / relative) != frozen["raw_files_sha256"][relative]:
            raise ValueError(f"Pinned qrels checksum mismatch: {tier}")
        qrels[tier] = {
            row["query-id"]: row["corpus-id"]
            for line in (ROOT / relative).open(encoding="utf-8")
            if (row := json.loads(line))
        }
    reference = {}
    checks = []
    for item in controls:
        method, qid = item["method"], item["query_id"]
        chunk_start = (position[qid] // 200) * 200
        key = (method, chunk_start)
        if key not in reference:
            path = (
                ROOT
                / f"data/final_benchmark/official/rankings/{method}/chunk_{chunk_start:05d}.parquet"
            )
            reference[key] = pd.read_parquet(path).set_index("query_id")
        frozen = reference[key].loc[qid]
        actual = item["doc_ids"]
        original = list(frozen.doc_ids)
        checks.append(
            {
                "method": method,
                "query_id": qid,
                "exact_top100_id_match": actual == original,
                "top100_id_set_match": set(actual) == set(original),
                "first_different_rank": next(
                    (i for i, (a, b) in enumerate(zip(actual, original), 1) if a != b),
                    0,
                ),
                "top10_id_match": actual[:10] == original[:10],
                "score_max_abs_error_top10": float(
                    np.max(
                        np.abs(
                            np.asarray(item["scores"][:10])
                            - np.asarray(frozen.scores[:10])
                        )
                    )
                ),
                **{
                    f"{tier}_gold_rank_cpu": actual.index(qrels[tier][qid]) + 1
                    if qrels[tier][qid] in actual
                    else 0
                    for tier in qrels
                },
                **{
                    f"{tier}_gold_rank_frozen": original.index(qrels[tier][qid]) + 1
                    if qrels[tier][qid] in original
                    else 0
                    for tier in qrels
                },
            }
        )
    checks_frame = pd.DataFrame(checks)
    if (
        len(checks_frame) != 180
        or checks_frame.groupby("method").query_id.nunique().ne(20).any()
    ):
        raise ValueError("Control set is incomplete")
    checks_frame.to_csv(OUT / "speed_control_validation.csv", index=False)
    metric_checks = []
    for (method), group in checks_frame.groupby("method"):
        for tier in ("easy", "medium", "hard"):
            cpu_ranks = group[f"{tier}_gold_rank_cpu"]
            frozen_ranks = group[f"{tier}_gold_rank_frozen"]
            for k in (1, 5, 10, 100):
                cpu = float(cpu_ranks.between(1, k).mean())
                reference = float(frozen_ranks.between(1, k).mean())
                metric_checks.append(
                    {
                        "method": method,
                        "tier": tier,
                        "k": k,
                        "control_queries": 20,
                        "cpu_recall": cpu,
                        "frozen_recall": reference,
                        "difference": cpu - reference,
                    }
                )
    pd.DataFrame(metric_checks).to_csv(
        OUT / "speed_control_metric_comparison.csv", index=False
    )
    aggregate = (
        summary.groupby("method", sort=False)
        .agg(
            p50_median_ms=("p50_ms", "median"),
            p95_median_ms=("p95_ms", "median"),
            p95_min_ms=("p95_ms", "min"),
            p95_max_ms=("p95_ms", "max"),
            p99_median_ms=("p99_ms", "median"),
            throughput_median_qps=("throughput_qps", "median"),
            errors=("errors", "sum"),
            peak_ram_max_mb=("peak_ram_mb", "max"),
        )
        .reset_index()
    )
    aggregate.to_csv(OUT / "speed_aggregate.csv", index=False)
    x = np.arange(len(aggregate))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - 0.18, aggregate.p50_median_ms, 0.36, label="P50", color="#1b7785")
    ax.bar(x + 0.18, aggregate.p95_median_ms, 0.36, label="P95", color="#7b5d91")
    ax.errorbar(
        x + 0.18,
        aggregate.p95_median_ms,
        yerr=[
            aggregate.p95_median_ms - aggregate.p95_min_ms,
            aggregate.p95_max_ms - aggregate.p95_median_ms,
        ],
        fmt="none",
        ecolor="black",
        capsize=3,
        label="P95 min–max (3 runs)",
    )
    ax.set_xticks(x, aggregate.method, rotation=40, ha="right")
    ax.set_ylabel("Latency, ms")
    ax.set_title("CPU, one thread, same 1,000 queries; three runs")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=250)
    plt.close(fig)
    stats = timings[timings.run_id == "cold"].set_index("method").latency_ms.to_dict()
    table = (
        "| Метод | P50, мс | P95, мс | P95 по трём прогонам, мс | Последовательных запросов/с |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        + "".join(
            f"| `{row.method}` | {row.p50_median_ms:.2f} | {row.p95_median_ms:.2f} | "
            f"{row.p95_min_ms:.2f}–{row.p95_max_ms:.2f} | {row.throughput_median_qps:.2f} |\n"
            for row in aggregate.itertuples(index=False)
        )
    )
    changed = checks_frame[~checks_frame.exact_top100_id_match]
    changed_desc = "; ".join(
        f"{row.method}/{row.query_id}: первая перестановка на ранге {row.first_different_rank}"
        for row in changed.itertuples(index=False)
    )
    (OUT / "speed_report.md").write_text(
        "# Контролируемый CPU-замер\n\n"
        "Протокол, список query ID и порядок методов зафиксированы до запусков в `speed_protocol.json`; "
        "оборудование и версии — в `speed_hardware.json`. Все методы выполняли настоящий поиск на 117 088 "
        "документах, top-100, без HTTP и без чтения сохранённых выдач внутри измеряемого вызова. "
        "Загрузка моделей, индексов и подготовка признаков исключены из per-query latency; "
        "включены кодирование запроса, retrieval, fusion, извлечение признаков и reranking там, где они требуются. "
        "Время cold-after-preload измерено отдельно; после этого каждый метод прогрет 49 другими запросами. "
        "Три повтора используют одинаковые 1 000 запросов и случайный зафиксированный порядок методов. "
        "Взято 1 000 из 15 000 запросов из-за стоимости девяти последовательных CPU-режимов. "
        "OMP, BLAS, Torch, FAISS и инференс CatBoost ограничены одним потоком; "
        "внутреннее число потоков токенизатора отдельно не измерялось.\n\n"
        f"Ошибок в 27 000 тёплых вызовах: {int(aggregate.errors.sum())}. "
        f"Совпадение top-100 по ID на 20 контрольных запросах: "
        f"{int(checks_frame.exact_top100_id_match.sum())}/{len(checks_frame)}; "
        f"совпадение состава top-100: {int(checks_frame.top100_id_set_match.sum())}/{len(checks_frame)}; "
        f"top-10: {int(checks_frame.top10_id_match.sum())}/{len(checks_frame)}. "
        "Отдельные ранги опубликованных gold и максимальная разница top-10 score — в `speed_control_validation.csv`. "
        "Возможные несовпадения Dense связаны с новым CPU inference вместо исходного `auto`; "
        "они не исправляются подбором параметров. "
        f"Две перестановки: {changed_desc}.\n\n"
        + table
        + "\n`speed_summary.csv` даёт P50/P95/P99, последовательный throughput "
        "как 1 000 / сумме измеренных времен вызовов (без учёта записи таблицы) и ошибки каждого запуска; "
        "`speed_aggregate.csv` — медиану и диапазон P95 по трём запускам. "
        "`speed_per_query.parquet` хранит сырые времена, cold/warm статус и ошибки. "
        f"Cold latency по методам (мс): {json.dumps({k: round(v, 2) for k, v in stats.items()})}. "
        f"Предзагрузка моделей, индексов и признаков заняла {summary.setup_seconds_excluded.iloc[0]:.1f} с; "
        f"пик RAM процесса составил {aggregate.peak_ram_max_mb.max():.1f} МиБ. "
        "Пиковая RAM — общий peak working set процесса за весь протокол, поэтому он не приписывается "
        "отдельному методу; VRAM не применяется в CPU-профиле. "
        "Исходные P95 этапа 9 относятся к другому прогону с незафиксированным устройством инференса "
        "и не используются как парное сравнение с этими измерениями.\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "timed_rows": len(timings),
                "control_exact": int(checks_frame.exact_top100_id_match.sum()),
                "errors": int(aggregate.errors.sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
