"""Post-hoc audits of frozen MathRank v1.0.1 rankings.

No fitting, tuning or changes to release outputs. New RRF lists are recomputed
with the frozen RRF rule and the original source top-100. They are descriptive
analyses of a previously opened test, never a new independent evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_runner import opaque_id  # noqa: E402
from src.retrieval.base import SearchHit  # noqa: E402
from src.retrieval.fusion import fuse  # noqa: E402

OUT = ROOT / "article_followup"
CACHE = OUT / "cache"
FIGURES = OUT / "figures"
OFFICIAL = ROOT / "data/final_benchmark/official/rankings"
TIERS = ("easy", "medium", "hard")
K_VALUES = (1, 5, 10, 100)
SOURCES = ("math_bm25_notation", "e5_c", "e5_a", "symbolic")
READ_SYSTEMS = SOURCES + ("math_bm25_variables", "rrf_all", "full_hybrid")
COMBINATIONS = {
    "rrf_math_e5c": ("math_bm25_notation", "e5_c"),
    "rrf_math_e5a": ("math_bm25_notation", "e5_a"),
    "rrf_math_symbolic": ("math_bm25_notation", "symbolic"),
    "rrf_e5c_symbolic": ("e5_c", "symbolic"),
    "rrf_math_e5c_symbolic": ("math_bm25_notation", "e5_c", "symbolic"),
    "rrf_math_e5a_symbolic": ("math_bm25_notation", "e5_a", "symbolic"),
}
VARIANTS = (
    "math_bm25_notation_top100",
    "math_bm25_notation_top200",
    *COMBINATIONS,
    "original_rrf_all",
    "original_ranker_math",
)
SEED = 20261230


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_qrels() -> dict[str, dict[str, str]]:
    result = {}
    for tier in TIERS:
        with (ROOT / f"data/raw/mathnet_retrieve/{tier}/qrels/test.jsonl").open(
            encoding="utf-8"
        ) as f:
            rows = [json.loads(line) for line in f]
        result[tier] = {r["query-id"]: r["corpus-id"] for r in rows}
        if len(rows) != 15000 or len(result[tier]) != 15000:
            raise ValueError(f"Expected 15 000 unique {tier} qrels")
    return result


def frozen_sample() -> set[str]:
    plan = json.loads((OUT / "sampling_plan.json").read_text(encoding="utf-8"))
    path = OUT / "sample_ids.json"
    raw = path.read_bytes()
    normalized_lf = raw.replace(b"\r\n", b"\n")
    normalized_crlf = normalized_lf.replace(b"\n", b"\r\n")
    allowed_hashes = {
        hashlib.sha256(version).hexdigest()
        for version in (raw, normalized_lf, normalized_crlf)
    }
    if plan["sample_sha256"] not in allowed_hashes:
        raise ValueError("Random sample changed after freeze")
    sample = json.loads(path.read_text(encoding="utf-8"))
    if len(sample) != 100 or len(set(sample)) != 100:
        raise ValueError("Expected 100 unique sample IDs")
    return set(sample)


def rank_map(ids) -> dict[str, int]:
    return {str(doc_id): i for i, doc_id in enumerate(ids, 1)}


def metrics(ranks: np.ndarray) -> dict[str, float]:
    out = {f"recall@{k}": float(np.mean((ranks > 0) & (ranks <= k))) for k in K_VALUES}
    out["mrr@10"] = float(
        np.mean(np.where((ranks > 0) & (ranks <= 10), 1 / np.maximum(ranks, 1), 0))
    )
    out["ndcg@10"] = float(
        np.mean(
            np.where(
                (ranks > 0) & (ranks <= 10), 1 / np.log2(np.maximum(ranks, 1) + 1), 0
            )
        )
    )
    return out


def paired_binary_ci(
    first: np.ndarray, second: np.ndarray
) -> tuple[float, float, float]:
    # Multinomial resampling of the three paired outcomes is equivalent to
    # query-level bootstrap for the binary difference in Hit@10.
    a = (first > 0) & (first <= 10)
    b = (second > 0) & (second <= 10)
    gain = int(np.sum(a & ~b))
    loss = int(np.sum(~a & b))
    n = len(a)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, [gain / n, loss / n, 1 - (gain + loss) / n], size=2000)
    boot = (draws[:, 0] - draws[:, 1]) / n
    return (
        float((gain - loss) / n),
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    )


def source_frame(name: str, chunk: str) -> pd.DataFrame:
    path = OFFICIAL / name / chunk
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(
        path, columns=["query_id", "doc_ids", "scores", "latency_ms"]
    )


def symbolic_audit() -> None:
    frame = pd.read_csv(ROOT / "reports/symbolic_equivalence_pairs.csv")
    if len(frame) != 600:
        raise ValueError("Symbolic source has unexpected size")
    frame["true_label"] = np.where(
        frame.role == "positive", "Equivalent", "NotEquivalent"
    )
    frame["predicted"] = frame.verdict.replace(
        {
            "Non-equivalent": "NotEquivalent",
            "Equivalent": "Equivalent",
            "Unknown": "Unknown",
        }
    )
    rows = []
    for label in ("Equivalent", "NotEquivalent"):
        for prediction in ("Equivalent", "NotEquivalent", "Unknown"):
            count = int(
                ((frame.true_label == label) & (frame.predicted == prediction)).sum()
            )
            rows.append((label, prediction, count))
    matrix = pd.DataFrame(rows, columns=["true_label", "predicted", "count"])
    matrix.to_csv(OUT / "symbolic_confusion.csv", index=False)
    assert matrix[matrix.true_label == "Equivalent"]["count"].sum() == 200
    assert matrix[matrix.true_label == "NotEquivalent"]["count"].sum() == 400
    assert matrix["count"].sum() == 600
    assert frame.predicted.eq("Unknown").sum() == 20
    tp = int(
        ((frame.true_label == "Equivalent") & (frame.predicted == "Equivalent")).sum()
    )
    tn = int(
        (
            (frame.true_label == "NotEquivalent") & (frame.predicted == "NotEquivalent")
        ).sum()
    )
    fp = int(
        (
            (frame.true_label == "NotEquivalent") & (frame.predicted == "Equivalent")
        ).sum()
    )
    fn = int(
        (
            (frame.true_label == "Equivalent") & (frame.predicted == "NotEquivalent")
        ).sum()
    )
    up = int(
        ((frame.true_label == "Equivalent") & (frame.predicted == "Unknown")).sum()
    )
    un = int(
        ((frame.true_label == "NotEquivalent") & (frame.predicted == "Unknown")).sum()
    )
    if fp != 0:
        raise AssertionError("Unexpected false Equivalent predictions")
    conditional_precision = tp / (tp + fp) if tp + fp else math.nan
    conditional_recall = tp / (tp + fn) if tp + fn else math.nan
    unconditional_recall = tp / (tp + fn + up)
    coverage = pd.read_csv(ROOT / "reports/symbolic_parse_coverage.csv")
    reason = (
        frame[frame.predicted == "Unknown"]
        .groupby(["dataset_id", "task_kind", "role", "reason"])
        .size()
        .reset_index(name="count")
    )
    reason.to_csv(OUT / "symbolic_unknown_reasons.csv", index=False)
    (OUT / "symbolic_pair_audit.md").write_text(
        "# Символьная проверка: 600 сохранённых пар\n\n"
        "Источник: `reports/symbolic_equivalence_pairs.csv` (без новой генерации). Положительная метка определяется `role=positive`; оба negative-роли составляют отрицательные 400 пар.\n\n"
        "Версия проверки: v1.0.1, commit `ad18d18e606dc7fe269f344d3e1ad7022bfdb823`; "
        "[запуск и запись пар](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/scripts/run_symbolic_experiments.py), "
        "[трёхзначное отношение](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/features/equivalence.py).\n\n"
        f"Матрица 2×3: `symbolic_confusion.csv`. TP={tp}, TN={tn}, FP={fp}, FN={fn}, Unknown positive={up}, Unknown negative={un}. "
        f"Conditional precision на решённых парах={conditional_precision:.3f}; conditional recall={conditional_recall:.3f}; "
        f"recall с Unknown как непринятым положительным решением={unconditional_recall:.3f}. "
        "Для 20 Unknown типы и причины перечислены в `symbolic_unknown_reasons.csv`. "
        "Unknown не является отрицательным доказательством; исходная причина `unsupported_or_unproved_class`.\n\n"
        "Реальное покрытие парсера взято из `reports/symbolic_parse_coverage.csv` и `reports/real_mathnet_parser_report.md`; "
        "это анализ отдельных формул без проверенных меток эквивалентности реальных пар. "
        f"В файле покрытия {len(coverage)} строк; нельзя вычислять на нём precision.\n",
        encoding="utf-8",
    )


def main() -> None:
    plan = json.loads((OUT / "diagnostic_plan.json").read_text(encoding="utf-8"))
    if plan["official_benchmark_status"] != "previously_opened_test_posthoc_only":
        raise ValueError("Diagnostic protocol was not frozen")
    sample = frozen_sample()
    qrels = load_qrels()
    top200 = ROOT / "article_followup/cache/top200/manifest.json"
    rerun = json.loads(top200.read_text(encoding="utf-8"))
    if rerun["prefix_match_count"] != 15000:
        raise ValueError("Top200 did not match frozen top100")
    CACHE.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    all_rows = []
    source_ranks = defaultdict(list)
    source_stats = defaultdict(lambda: Counter())
    pair_jaccard = defaultdict(list)
    production = defaultdict(lambda: Counter())
    first_rank_bins = defaultdict(lambda: Counter())
    errors = []
    local_queue = []
    public_queue = []
    query_texts = {
        r["_id"]: r["text"]
        for line in (ROOT / "data/raw/mathnet_retrieve/easy/queries.jsonl").open(
            encoding="utf-8"
        )
        if (r := json.loads(line)) and r["_id"] in sample
    }
    corpus_texts = {}
    with (ROOT / "data/raw/mathnet_retrieve/easy/corpus.jsonl").open(
        encoding="utf-8"
    ) as f:
        for line in f:
            r = json.loads(line)
            if r["_id"].split("::")[0] in sample:
                corpus_texts[r["_id"]] = r["text"]
    for start in range(0, 15000, 200):
        chunk = f"chunk_{start:05d}.parquet"
        frames = {name: source_frame(name, chunk) for name in READ_SYSTEMS}
        top_path = OUT / "cache/top200" / chunk
        if sha(top_path) != rerun["chunks_sha256"][chunk]:
            raise ValueError(f"Top200 chunk checksum mismatch: {chunk}")
        top = pd.read_parquet(top_path)
        fixed = pd.read_parquet(OFFICIAL / "fixed_candidates" / chunk)
        ids = frames["math_bm25_notation"].query_id.tolist()
        if len(ids) != 200 or any(
            f.query_id.tolist() != ids for f in (*frames.values(), top, fixed)
        ):
            raise ValueError(f"Frozen query order mismatch at {chunk}")
        for i, qid in enumerate(ids):
            source_hits = {
                name: [
                    SearchHit(str(d), j + 1, float(s))
                    for j, (d, s) in enumerate(
                        zip(frames[name].iloc[i].doc_ids, frames[name].iloc[i].scores)
                    )
                ]
                for name in SOURCES
            }
            source_ids = {
                name: [h.doc_id for h in hits] for name, hits in source_hits.items()
            }
            source_rank_maps = {
                name: rank_map(frames[name].iloc[i].doc_ids) for name in READ_SYSTEMS
            }
            original_pool = json.loads(fixed.iloc[i].candidates_json)
            original_pool_ids = [r["doc_id"] for r in original_pool]
            variant_data = {}
            math100 = source_ids["math_bm25_notation"]
            math200 = list(top.iloc[i].doc_ids)
            if math200[:100] != math100:
                raise ValueError("Top200 prefix mismatch during diagnostics")
            variant_data["math_bm25_notation_top100"] = (
                math100,
                math100,
                math100,
                float(frames["math_bm25_notation"].iloc[i].latency_ms),
            )
            variant_data["math_bm25_notation_top200"] = (
                math200,
                math200,
                math200,
                float(top.iloc[i].latency_ms),
            )
            for name, sources in COMBINATIONS.items():
                partial = {s: source_hits[s] for s in sources}
                t0 = time.perf_counter_ns()
                candidates = fuse(
                    partial, rrf_k=plan["rrf_k"], budget=None, tie_key=opaque_id
                )
                fusion_ms = (time.perf_counter_ns() - t0) / 1e6
                before = [c.doc_id for c in candidates]
                after = before[: plan["candidate_budget"]]
                query_latency = (
                    sum(float(frames[s].iloc[i].latency_ms) for s in sources)
                    + fusion_ms
                )
                variant_data[name] = (after[:100], before, after, query_latency)
                if name == "rrf_math_e5c_symbolic":
                    if after != original_pool_ids or after[:100] != list(
                        frames["rrf_all"].iloc[i].doc_ids
                    ):
                        raise ValueError(f"Original RRF/pool mismatch: {qid}")
            variant_data["original_rrf_all"] = (
                list(frames["rrf_all"].iloc[i].doc_ids),
                variant_data["rrf_math_e5c_symbolic"][1],
                original_pool_ids,
                float(frames["rrf_all"].iloc[i].latency_ms),
            )
            variant_data["original_ranker_math"] = (
                list(frames["full_hybrid"].iloc[i].doc_ids),
                variant_data["rrf_math_e5c_symbolic"][1],
                original_pool_ids,
                float(frames["full_hybrid"].iloc[i].latency_ms),
            )
            pool_set = set(original_pool_ids)
            source_sets = {s: set(source_ids[s]) for s in SOURCES}
            source_stats[("bm25_pool_missing", "hard")]["docs"] += sum(
                d not in pool_set for d in math100
            )
            source_stats[("bm25_pool_missing", "hard")]["queries"] += bool(
                any(d not in pool_set for d in math100)
            )
            for a in SOURCES:
                for b in SOURCES:
                    if a >= b:
                        continue
                    pair_jaccard[(a, b)].append(
                        len(source_sets[a] & source_sets[b])
                        / len(source_sets[a] | source_sets[b])
                    )
            for tier in TIERS:
                gold = qrels[tier][qid]
                for name in READ_SYSTEMS:
                    source_ranks[(name, tier)].append(
                        source_rank_maps[name].get(gold, 0)
                    )
                for s in SOURCES:
                    source_stats[(s, tier)]["hit"] += gold in source_sets[s]
                for a in SOURCES:
                    for b in SOURCES:
                        if a >= b:
                            continue
                        key = (a, b, tier)
                        source_stats[key]["both"] += (
                            gold in source_sets[a] and gold in source_sets[b]
                        )
                        source_stats[key]["a_only"] += (
                            gold in source_sets[a] and gold not in source_sets[b]
                        )
                        source_stats[key]["b_only"] += (
                            gold not in source_sets[a] and gold in source_sets[b]
                        )
                        source_stats[key]["union"] += (
                            gold in source_sets[a] or gold in source_sets[b]
                        )
                for name, (ranked, before, after, latency) in variant_data.items():
                    rank = rank_map(ranked).get(gold, 0)
                    all_rows.append(
                        (
                            qid,
                            tier,
                            name,
                            rank,
                            int(gold in before),
                            int(gold in after),
                            len(before),
                            len(after),
                            latency,
                        )
                    )
            # The three known golds are not the complete set of relevant documents.
            known = {qrels[t][qid] for t in TIERS}
            for name, ranked in (
                ("math_bm25_notation", math100),
                (
                    "math_bm25_variables",
                    list(frames["math_bm25_variables"].iloc[i].doc_ids),
                ),
                ("e5_a", source_ids["e5_a"]),
            ):
                positions = rank_map(ranked)
                hits10 = sum(positions.get(d, 0) in range(1, 11) for d in known)
                first = min((positions[d] for d in known if d in positions), default=0)
                easy_only = (
                    positions.get(qrels["easy"][qid], 0) in range(1, 11) and hits10 == 1
                )
                nm_above = any(
                    d.startswith(qid + "::nm::") and (first == 0 or j < first)
                    for j, d in enumerate(ranked, 1)
                )
                production[name][f"known_hits_{hits10}"] += 1
                production[name]["easy_only"] += easy_only
                production[name]["known_in_top100"] += first > 0
                production[name]["near_miss_above_first_known"] += (
                    nm_above if first > 0 else 0
                )
                production[name]["no_known_in_top100"] += first == 0
                first_rank_bins[name][
                    "none_top100"
                    if first == 0
                    else "1"
                    if first == 1
                    else "2-5"
                    if first <= 5
                    else "6-10"
                    if first <= 10
                    else "11-100"
                ] += 1
            if qid in sample:
                method_lists = {
                    "math_bm25_notation": math100,
                    "math_bm25_variables": list(
                        frames["math_bm25_variables"].iloc[i].doc_ids
                    ),
                    "e5_a": source_ids["e5_a"],
                    "e5_c": source_ids["e5_c"],
                    "symbolic": source_ids["symbolic"],
                    "rrf_all": variant_data["original_rrf_all"][0],
                    "full_hybrid": variant_data["original_ranker_math"][0],
                }
                rank_info = {
                    s: {t: rank_map(docs).get(qrels[t][qid], 0) for t in TIERS}
                    for s, docs in method_lists.items()
                }
                near_info = {
                    s: {
                        d: j
                        for j, d in enumerate(docs, 1)
                        if d.startswith(qid + "::nm::")
                    }
                    for s, docs in method_lists.items()
                }
                g = qrels["hard"][qid]
                errors.append(
                    {
                        "query_id": qid,
                        "gold_ids_json": json.dumps({t: qrels[t][qid] for t in TIERS}),
                        "gold_ranks_json": json.dumps(rank_info),
                        "near_miss_ranks_json": json.dumps(near_info),
                        "hard_gold_in_union": int(
                            g in variant_data["original_rrf_all"][1]
                        ),
                        "hard_gold_in_pool200": int(g in original_pool_ids),
                        "hard_gold_rrf_top10": int(
                            rank_info["rrf_all"]["hard"] in range(1, 11)
                        ),
                        "hard_gold_rerank_top10": int(
                            rank_info["full_hybrid"]["hard"] in range(1, 11)
                        ),
                        "manual_domain": "unknown_pending_review",
                        "manual_cause": "unknown_pending_review",
                        "expert_label_status": "unreviewed",
                    }
                )
                public_queue.append(
                    {
                        "query_id": qid,
                        "source_url": "https://huggingface.co/datasets/ShadenA/MathNet-Retrieve",
                        "gold_ids_json": json.dumps({t: qrels[t][qid] for t in TIERS}),
                        "review_prompt": "Open source by ID; assign domain and error cause using rubric; do not infer irrelevance from absent qrel",
                        "reviewer_1": "",
                        "reviewer_2": "",
                        "adjudication": "",
                    }
                )
                local_queue.append(
                    {
                        "query_id": qid,
                        "query_text": query_texts[qid],
                        "easy_gold_text": corpus_texts.get(qrels["easy"][qid], ""),
                        "medium_gold_text": corpus_texts.get(qrels["medium"][qid], ""),
                        "hard_gold_text": corpus_texts.get(qrels["hard"][qid], ""),
                        "near_miss_texts_json": json.dumps(
                            {
                                d: t
                                for d, t in corpus_texts.items()
                                if d.startswith(qid + "::nm::")
                            },
                            ensure_ascii=False,
                        ),
                        "domain": "",
                        "cause": "",
                        "reviewer_id": "",
                    }
                )
        if start % 3000 == 0:
            print(f"diagnostics {start + 200}/15000", flush=True)
    per = pd.DataFrame(
        all_rows,
        columns=[
            "query_id",
            "tier",
            "variant",
            "gold_rank",
            "gold_in_union",
            "gold_in_pool200",
            "union_size",
            "pool_size",
            "latency_ms",
        ],
    )
    if (
        len(per) != len(VARIANTS) * 15000 * 3
        or per.groupby(["tier", "variant"]).query_id.nunique().ne(15000).any()
    ):
        raise ValueError("Missing or duplicate query metrics")
    per.to_parquet(CACHE / "hybrid_per_query.parquet", index=False)
    original = pd.read_csv(ROOT / "reports/final_results.csv")
    for (name, tier), ranks in source_ranks.items():
        actual = metrics(np.asarray(ranks, dtype=int))
        ref = original[(original.system == name) & (original.tier == tier)].iloc[0]
        if len(ranks) != 15000 or any(abs(actual[k] - ref[k]) > 1e-12 for k in actual):
            raise ValueError(f"Frozen source metrics disagree: {name}/{tier}")
    for variant, system in (
        ("math_bm25_notation_top100", "math_bm25_notation"),
        ("original_rrf_all", "rrf_all"),
        ("original_ranker_math", "full_hybrid"),
    ):
        for tier in TIERS:
            subset = per[(per.variant == variant) & (per.tier == tier)]
            actual = metrics(subset.gold_rank.to_numpy())
            ref = original[(original.system == system) & (original.tier == tier)].iloc[
                0
            ]
            if any(abs(actual[k] - ref[k]) > 1e-12 for k in actual):
                raise ValueError(f"Frozen metrics disagree: {variant}/{tier}")
    summary = []
    transitions = []
    for tier in TIERS:
        baseline = per[
            (per.variant == "math_bm25_notation_top100") & (per.tier == tier)
        ].set_index("query_id")
        rrf = per[(per.variant == "original_rrf_all") & (per.tier == tier)].set_index(
            "query_id"
        )
        for name in VARIANTS:
            section = (
                per[(per.variant == name) & (per.tier == tier)]
                .set_index("query_id")
                .loc[baseline.index]
            )
            m = metrics(section.gold_rank.to_numpy())
            delta, low, high = paired_binary_ci(
                section.gold_rank.to_numpy(), baseline.gold_rank.to_numpy()
            )
            delta_rrf, low_rrf, high_rrf = paired_binary_ci(
                section.gold_rank.to_numpy(), rrf.gold_rank.to_numpy()
            )
            latency = section.latency_ms.to_numpy()
            summary.append(
                {
                    "variant": name,
                    "tier": tier,
                    "queries": len(section),
                    **m,
                    "oracle_recall_union": float(section.gold_in_union.mean()),
                    "oracle_recall_pool200": float(section.gold_in_pool200.mean()),
                    "mean_union_size": float(section.union_size.mean()),
                    "mean_pool_size": float(section.pool_size.mean()),
                    "lost_gold_by_pool200": int(
                        (
                            (section.gold_in_union == 1)
                            & (section.gold_in_pool200 == 0)
                        ).sum()
                    ),
                    "latency_p50_ms": float(np.percentile(latency, 50)),
                    "latency_p95_ms": float(np.percentile(latency, 95)),
                    "delta_r10_vs_math": delta,
                    "ci95_low": low,
                    "ci95_high": high,
                    "delta_r10_vs_original_rrf": delta_rrf,
                    "ci95_rrf_low": low_rrf,
                    "ci95_rrf_high": high_rrf,
                    "latency_origin": "frozen"
                    if name
                    in (
                        "math_bm25_notation_top100",
                        "original_rrf_all",
                        "original_ranker_math",
                    )
                    else "new_top200_rerun"
                    if name == "math_bm25_notation_top200"
                    else "sum_frozen_source_latency_plus_new_fusion_time",
                    "status": "posthoc_diagnostic",
                }
            )
            for reference, base in (
                ("math_bm25_notation_top100", baseline),
                ("original_rrf_all", rrf),
            ):
                x = section.gold_rank.between(1, 10)
                y = base.gold_rank.between(1, 10)
                transitions.append(
                    {
                        "variant": name,
                        "reference": reference,
                        "tier": tier,
                        "both_hit": int((x & y).sum()),
                        "variant_only": int((x & ~y).sum()),
                        "reference_only": int((~x & y).sum()),
                        "both_miss": int((~x & ~y).sum()),
                        "available_in_pool200": int(section.gold_in_pool200.sum()),
                        "available_and_top10": int(
                            (section.gold_in_pool200.astype(bool) & x).sum()
                        ),
                    }
                )
    ablation = pd.DataFrame(summary)
    ablation.to_csv(OUT / "hybrid_ablation.csv", index=False)
    pd.DataFrame(transitions).to_csv(OUT / "rank_transitions.csv", index=False)
    overlap = []
    for key, count in source_stats.items():
        if len(key) == 2 and key[0] in SOURCES:
            overlap.append(
                {
                    "kind": "source",
                    "source_a": key[0],
                    "source_b": "",
                    "tier": key[1],
                    "queries": 15000,
                    "a_gold_top100": count["hit"],
                    "b_gold_top100": None,
                    "both_gold": None,
                    "a_unique_gold": None,
                    "b_unique_gold": None,
                    "union_gold": count["hit"],
                    "mean_document_jaccard": None,
                }
            )
        elif len(key) == 3:
            a, b, tier = key
            overlap.append(
                {
                    "kind": "pair",
                    "source_a": a,
                    "source_b": b,
                    "tier": tier,
                    "queries": 15000,
                    "a_gold_top100": source_stats[(a, tier)]["hit"],
                    "b_gold_top100": source_stats[(b, tier)]["hit"],
                    "both_gold": count["both"],
                    "a_unique_gold": count["a_only"],
                    "b_unique_gold": count["b_only"],
                    "union_gold": count["union"],
                    "mean_document_jaccard": float(np.mean(pair_jaccard[(a, b)])),
                }
            )
    pd.DataFrame(overlap).to_csv(OUT / "candidate_overlap.csv", index=False)
    prod = []
    for name in ("math_bm25_notation", "math_bm25_variables", "e5_a"):
        row = original[(original.system == name) & (original.tier == "hard")].iloc[0]
        c = production[name]
        prod.append(
            {
                "system": name,
                "queries": 15000,
                "official_easy_recall@10": float(
                    original[
                        (original.system == name) & (original.tier == "easy")
                    ].iloc[0]["recall@10"]
                ),
                "official_medium_recall@10": float(
                    original[
                        (original.system == name) & (original.tier == "medium")
                    ].iloc[0]["recall@10"]
                ),
                "official_hard_recall@10": float(row["recall@10"]),
                "any_equivalent_hit@10": float(row["any_equivalent_hit@10"]),
                "any_equivalent_recall@10": float(row["any_equivalent_recall@10"]),
                "latency_p50_ms": float(row.latency_p50_ms),
                "latency_p95_ms": float(row.latency_p95_ms),
                **{
                    f"known_hits_top10_{k}": int(c[f"known_hits_{k}"]) for k in range(4)
                },
                "easy_only_top10": int(c["easy_only"]),
                "known_in_top100": int(c["known_in_top100"]),
                "near_miss_above_first_known_count": int(
                    c["near_miss_above_first_known"]
                ),
                "near_miss_above_first_known_denominator": int(c["known_in_top100"]),
                "no_known_in_top100": int(c["no_known_in_top100"]),
                "relevance_scope": "three_publisher_gold_only_not_expert_complete",
            }
        )
        if sum(c[f"known_hits_{k}"] for k in range(4)) != 15000:
            raise ValueError("Known-gold count distribution does not sum to 15 000")
    pd.DataFrame(prod).to_csv(OUT / "production_metric_comparison.csv", index=False)
    pd.DataFrame(
        [
            {"system": s, "first_known_rank_bin": b, "queries": count}
            for s, counts in first_rank_bins.items()
            for b, count in counts.items()
        ]
    ).to_csv(OUT / "production_first_known_rank.csv", index=False)
    errors = pd.DataFrame(errors).sort_values("query_id")
    if (
        len(errors) != 100
        or errors.query_id.nunique() != 100
        or set(errors.query_id) != sample
    ):
        raise ValueError("Error sample disagrees with frozen random sample")
    errors.to_csv(OUT / "error_sample_100.csv", index=False)
    pd.DataFrame(public_queue).sort_values("query_id").to_csv(
        OUT / "error_annotation_queue.csv", index=False
    )
    pd.DataFrame(local_queue).sort_values("query_id").to_csv(
        CACHE / "error_annotation_queue_local.csv", index=False
    )
    symbolic_audit()
    make_figures(ablation, pd.DataFrame(prod))
    write_reports(
        ablation,
        pd.DataFrame(transitions),
        pd.DataFrame(overlap),
        pd.DataFrame(prod),
        errors,
        source_stats,
    )
    audit = {
        "status": "posthoc_diagnostic_only",
        "release": "v1.0.1",
        "queries": 15000,
        "random_sample_seed": json.loads(
            (OUT / "sampling_plan.json").read_text(encoding="utf-8")
        )["seed"],
        "source_rankings_manifest_sha256": sha(
            ROOT / "data/final_benchmark/official/rankings_manifest.json"
        ),
        "top200_manifest_sha256": sha(top200),
        "frozen_metrics_recomputed": True,
        "frozen_systems_recomputed": list(READ_SYSTEMS),
        "original_rrf_order_and_pool_reproduced": True,
        "missing_bm25_docs_in_original_pool": dict(
            source_stats[("bm25_pool_missing", "hard")]
        ),
        "cache_per_query_sha256": sha(CACHE / "hybrid_per_query.parquet"),
    }
    (OUT / "diagnostics_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "variants": len(VARIANTS),
                "queries": 15000,
                "sample": len(errors),
                "bm25_pool_missing": audit["missing_bm25_docs_in_original_pool"],
            },
            ensure_ascii=False,
        )
    )


def make_figures(ablation: pd.DataFrame, prod: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "mathrank-followup",
        }
    )
    hard = ablation[ablation.tier == "hard"].copy()
    hard[
        [
            "variant",
            "recall@10",
            "oracle_recall_union",
            "oracle_recall_pool200",
            "latency_p95_ms",
        ]
    ].to_csv(FIGURES / "hybrid_quality_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    names = hard.variant.tolist()
    ax.barh(names, hard["recall@10"] * 100, color="#16697a")
    ax.invert_yaxis()
    ax.set(
        xlabel="Hard Recall@10, %",
        title="Постфактум RRF: тот же открытый официальный test",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "hybrid_quality.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        FIGURES / "hybrid_quality.svg", metadata={"Date": None}, bbox_inches="tight"
    )
    plt.close(fig)
    hard[["variant", "latency_p50_ms", "latency_p95_ms", "latency_origin"]].to_csv(
        FIGURES / "hybrid_latency_source.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(hard.variant, hard.latency_p95_ms, color="#785a91")
    ax.invert_yaxis()
    ax.set(
        xlabel="P95, мс",
        title="Задержка: замороженная и составная (метод указан в CSV)",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "hybrid_latency.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        FIGURES / "hybrid_latency.svg", metadata={"Date": None}, bbox_inches="tight"
    )
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(hard))
    w = 0.4
    ax.bar(
        x - w / 2,
        hard.oracle_recall_union * 100,
        width=w,
        label="Union до 200",
        color="#5c783b",
    )
    ax.bar(
        x + w / 2,
        hard.oracle_recall_pool200 * 100,
        width=w,
        label="Пул 200",
        color="#785a91",
    )
    ax.set_xticks(x, names, rotation=70, ha="right", fontsize=8)
    ax.set(
        ylabel="Доля запросов с Hard gold, %",
        title="Покрытие кандидатов до и после ограничения",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "candidate_coverage.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        FIGURES / "candidate_coverage.svg", metadata={"Date": None}, bbox_inches="tight"
    )
    plt.close(fig)
    prod[
        [
            "system",
            "known_hits_top10_0",
            "known_hits_top10_1",
            "known_hits_top10_2",
            "known_hits_top10_3",
        ]
    ].to_csv(FIGURES / "known_gold_distribution_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(3)
    for k, color in zip(range(4), ("#d7e0e2", "#8bb5bd", "#3e8590", "#16697a")):
        values = prod[f"known_hits_top10_{k}"].to_numpy() / 15000 * 100
        ax.bar(prod.system, values, bottom=bottom, label=str(k), color=color)
        bottom += values
    ax.set(
        ylabel="Доля запросов, %",
        title="Число найденных из трёх опубликованных gold в top-10",
        ylim=(0, 100),
    )
    ax.legend(title="Gold найдено", frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(FIGURES / "known_gold_distribution.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        FIGURES / "known_gold_distribution.svg",
        metadata={"Date": None},
        bbox_inches="tight",
    )
    plt.close(fig)
    for path in FIGURES.glob("*.svg"):
        path.write_text(
            "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )


def write_reports(ablation, transitions, overlap, prod, errors, stats) -> None:
    hard = ablation[ablation.tier == "hard"].set_index("variant")
    rrf = hard.loc["original_rrf_all"]
    ranker = hard.loc["original_ranker_math"]
    math = hard.loc["math_bm25_notation_top100"]
    top200 = hard.loc["math_bm25_notation_top200"]
    transition = transitions[
        (transitions.tier == "hard")
        & (transitions.variant == "original_ranker_math")
        & (transitions.reference == "original_rrf_all")
    ].iloc[0]
    in_pool = int(ranker.oracle_recall_pool200 * 15000)
    (OUT / "hybrid_diagnostics.md").write_text(
        "# Гибрид: постфактум диагностика, не новый закрытый тест\n\n"
        "Все новые варианты описаны в `diagnostic_plan.json` до расчёта. Использованы те же 15 000 query ID, 117 088 документов, исходные top-100 и замороженное правило RRF `k=60`, tie-break по непрозрачному SHA ID, бюджет 200. "
        "Оригинальные RRF top-100 и пул 200 воспроизведены по порядку ID из источников; исходные Recall/MRR/NDCG пересчитаны без расхождений. Новые RRF и top-200 являются только диагностикой ранее открытого MathNet-Retrieve.\n\n"
        f"Hard: Math BM25 top-100 R@10={math['recall@10']:.4f}, top-200 R@10={top200['recall@10']:.4f}; R@100 одинаков по конструкции. "
        f"Оригинальный RRF R@10={rrf['recall@10']:.4f}; CatBoost/full hybrid R@10={ranker['recall@10']:.4f}. "
        f"В фиксированном пуле доступен Hard gold у {in_pool}/15000 запросов; в top-10 после rerank {int(transition.available_and_top10)} "
        f"({int(transition.available_and_top10) / in_pool:.1%} от доступных). "
        f"Переход RRF→CatBoost: улучшено {int(transition.variant_only)}, потеряно {int(transition.reference_only)} запросов по Hard gold@10. "
        f"Парная разность CatBoost − RRF по R@10 {ranker.delta_r10_vs_original_rrf:+.4f}, 95% bootstrap CI "
        f"[{ranker.ci95_rrf_low:+.4f}, {ranker.ci95_rrf_high:+.4f}]. "
        "Все tiers, R@1/5/10/100, MRR@10, nDCG@10, Oracle до/после 200, латентность, парные CI R@10 и численность переходов — в `hybrid_ablation.csv` и `rank_transitions.csv`.\n\n"
        "`candidate_overlap.csv` показывает покрытие каждого источника, попарное пересечение, уникальные gold и сходство списков документов. "
        f"У исходного пула нет {stats[('bm25_pool_missing', 'hard')]['docs']} документов из Math BM25 top-100, хотя они входили в исходный список; запросов с хотя бы одним таким пропуском — {stats[('bm25_pool_missing', 'hard')]['queries']}. "
        "Поэтому сохранённые признаки CatBoost не образуют полный отдельный BM25-only пул. Его честная оценка требует пересчитать признаки для ~1,5 млн пар на всём официальном корпусе; такой запуск в этом пакете не выполнен, результат заблокирован. "
        "Подмена E5-C на E5-A в уже обученном CatBoost также не является чистой абляцией из-за сдвига признаков и не выполнялась. Weighted RRF заблокирован до новой независимой dev-разметки.\n\n"
        "Задержка новых RRF составлена из сохранённых задержек источников плюс нового времени fusion; top-200 измерен отдельным локальным прогоном. "
        "Их P50/P95 не следует выдавать за синхронный повтор исходного end-to-end измерения. Оригинальные RRF и CatBoost используют сохранённые финальные задержки. "
        "Параметры на официальных qrels не выбирались. Для сравнения E5-A/C как решения нужен новый набор с проверенными qrels, без пересечения с прежним тестом и обучением; ранее открытый holdout не подходит.\n",
        encoding="utf-8",
    )
    production_rows = prod.set_index("system")
    notation = production_rows.loc["math_bm25_notation"]
    variables = production_rows.loc["math_bm25_variables"]
    e5a = production_rows.loc["e5_a"]
    (OUT / "production_choice.md").write_text(
        "# Выбор режима production: две цели\n\n"
        "Таблица `production_metric_comparison.csv` сопоставляет три замороженных метода по official и any-equivalent метрикам, задержке и распределению 0/1/2/3 известных gold в top-10. "
        "`production_first_known_rank.csv` даёт распределение первого известного релевантного ранга. Near miss определяется только опубликованным суффиксом ID и автоматической проверкой создателей; другие документы без qrel не объявлены отрицательными. "
        "Precision@10 по экспертной релевантности недоступен.\n\n"
        f"На ранее открытом тесте any-equivalent Hit@10: notation {notation['any_equivalent_hit@10']:.4f}, "
        f"variables {variables['any_equivalent_hit@10']:.4f}, E5-A {e5a['any_equivalent_hit@10']:.4f}; "
        f"попадание опубликованного Hard gold@10: {notation['official_hard_recall@10']:.4f}, "
        f"{variables['official_hard_recall@10']:.4f}, {e5a['official_hard_recall@10']:.4f} соответственно. "
        f"P95: {notation.latency_p95_ms:.2f}, {variables.latency_p95_ms:.2f}, {e5a.latency_p95_ms:.2f} мс. "
        f"Только Easy gold в top-10: {int(notation.easy_only_top10)}, {int(variables.easy_only_top10)}, "
        f"{int(e5a.easy_only_top10)} запросов. Это разные цели качества; ни одна из этих цифр не заменяет экспертную полноту меток.\n\n"
        "**Цель A: найти хотя бы одно эквивалентное условие.** В новой независимой экспертно размеченной коллекции заранее выбрать основную any-equivalent Hit@10, долю экспертно подтверждённых near misses выше первой цели и ограничение P95. "
        "После оценки выбирать наилучший метод, удовлетворяющий бюджету задержки. Текущий demo default Math BM25 notation не меняется.\n\n"
        "**Цель B: найти сильно замаскированную формулировку.** На новом независимом тесте заранее выбрать Hard Recall@10 по полной экспертной проверке, отдельно MRR@10 и P95. "
        "Уровень Hard опубликованного MathNet-Retrieve не является такой независимой проверкой после финального прогона. "
        "При неполной разметке писать «попадание опубликованного gold», а не полноту всех математически эквивалентных документов.\n",
        encoding="utf-8",
    )
    counts = {m: int(errors.hard_gold_rerank_top10.sum()) for m in ["sample"]}
    (OUT / "error_analysis_100.md").write_text(
        "# Случайные 100 запросов: аудит без экспертных меток\n\n"
        "`sample_ids.json` создан до просмотра выдач командой `scripts/freeze_sample.py`, seed 20261229; метод и SHA исходных 15 000 ID в `sampling_plan.json`. "
        "`error_sample_100.csv` фиксирует ранги всех трёх опубликованных gold для семи методов, позиции опубликованных near misses, наличие Hard gold в union и пуле 200, RRF top-10 и после CatBoost. "
        f"В этой фиксированной сотне Hard gold в пуле 200 у {int(errors.hard_gold_in_pool200.sum())} запросов, в RRF top-10 у {int(errors.hard_gold_rrf_top10.sum())}, после reranker у {counts['sample']}. "
        "Это автоматические факты о рангах, не причины ошибок.\n\n"
        "Колонки `manual_domain`, `manual_cause` и `expert_label_status` пока не размечены человеком. Разрешённые домены: алгебра, геометрия, теория чисел, комбинаторика, смешанная, неизвестно. "
        "Причины: изменение числа/знака, переформулировка, смена представления, пропущенная формула/ошибка парсера, недостаточное покрытие, ошибка fusion/reranker, неизвестно. "
        "Два независимых рецензента должны заполнять очередь слепо, затем считать согласие по согласованным категориям и разрешать расхождения. Сейчас таких рецензий нет: согласие и экспертные причины не вычисляются.\n\n"
        "Публичная `error_annotation_queue.csv` содержит ID и ссылку на источник без дословных условий. Локальная полная очередь с текстами находится в `cache/error_annotation_queue_local.csv` и исключена из архива, поскольку права на исходные олимпиадные условия нужно проверить отдельно. "
        "Отсутствие qrel не считается отрицательной экспертной меткой.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
