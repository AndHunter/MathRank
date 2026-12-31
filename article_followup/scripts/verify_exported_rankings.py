"""Recompute frozen metrics and the hybrid failure partition from public exports."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"
KS = (1, 5, 10, 100)
TIERS = ("easy", "medium", "hard")
SOURCES = {"math_bm25_notation", "e5_c", "symbolic"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_qrels() -> dict[str, dict[str, str]]:
    frozen = json.loads(
        (ROOT / "reports/final_experiment_manifest.json").read_text(encoding="utf-8")
    )
    result = {}
    for tier in TIERS:
        relative = f"data/raw/mathnet_retrieve/{tier}/qrels/test.jsonl"
        path = ROOT / relative
        if sha(path) != frozen["raw_files_sha256"][relative]:
            raise ValueError(f"Pinned qrels checksum mismatch: {tier}")
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        result[tier] = {r["query-id"]: r["corpus-id"] for r in rows}
        if len(rows) != len(result[tier]) or len(rows) != 15000:
            raise ValueError("Missing or duplicate qrels")
    return result


def groups(system: str, expected_hash: str):
    path = OUT / "rankings" / f"{system}.parquet"
    if sha(path) != expected_hash:
        raise ValueError(f"Export checksum mismatch: {system}")
    reader = pq.ParquetFile(path)
    seen = set()
    for group_index in range(reader.num_row_groups):
        table = reader.read_row_group(group_index)
        if table.schema.names != ["query_id", "doc_id", "rank", "score"]:
            raise ValueError("Export schema differs")
        frame = table.to_pandas()
        for qid, group in frame.groupby("query_id", sort=False):
            if qid in seen or group.doc_id.nunique() != len(group):
                raise ValueError(f"Duplicate query/document: {system}/{qid}")
            if group["rank"].tolist() != list(range(1, len(group) + 1)):
                raise ValueError(f"Conflicting rank: {system}/{qid}")
            seen.add(qid)
            yield qid, group.doc_id.tolist()
    if len(seen) != 15000:
        raise ValueError(f"Missing queries: {system}/{len(seen)}")


def main() -> None:
    export = json.loads((OUT / "rankings_manifest.json").read_text(encoding="utf-8"))
    entries = {item["system"]: item for item in export["files"]}
    qrels = load_qrels()
    expected_ids = set(qrels["easy"])
    pool_hard = {}
    for qid, docs in groups("fixed_candidates", entries["fixed_candidates"]["sha256"]):
        pool_hard[qid] = qrels["hard"][qid] in docs
    union_hard = defaultdict(bool)
    final_hit_hard = {}
    rechecked = []
    original = pd.read_csv(ROOT / "reports/final_results.csv")
    for system in (
        s for s in entries if s not in {"fixed_candidates", "math_bm25_notation_top200"}
    ):
        sums = {tier: defaultdict(float) for tier in TIERS}
        observed = set()
        for qid, docs in groups(system, entries[system]["sha256"]):
            if len(docs) != 100:
                raise ValueError(f"Incomplete top-100: {system}/{qid}")
            observed.add(qid)
            positions = {doc_id: rank for rank, doc_id in enumerate(docs, 1)}
            known = {qrels[tier][qid] for tier in TIERS}
            if len(known) != 3:
                raise ValueError("Expected three distinct publisher gold IDs")
            for tier in TIERS:
                rank = positions.get(qrels[tier][qid], 0)
                for k in KS:
                    sums[tier][f"recall@{k}"] += int(0 < rank <= k)
                    known_count = sum(
                        0 < positions.get(doc_id, 0) <= k for doc_id in known
                    )
                    sums[tier][f"any_equivalent_hit@{k}"] += int(known_count > 0)
                    sums[tier][f"any_equivalent_recall@{k}"] += known_count / 3
                sums[tier]["mrr@10"] += 1 / rank if 0 < rank <= 10 else 0
                sums[tier]["ndcg@10"] += (
                    1 / math.log2(rank + 1) if 0 < rank <= 10 else 0
                )
            if system in SOURCES:
                union_hard[qid] |= qrels["hard"][qid] in positions
            if system == "full_hybrid":
                final_hit_hard[qid] = 0 < positions.get(qrels["hard"][qid], 0) <= 10
        if observed != expected_ids:
            raise ValueError(f"Query ID set mismatch: {system}")
        for tier in TIERS:
            row = {
                "system": system,
                "tier": tier,
                "queries": 15000,
                **{key: value / 15000 for key, value in sums[tier].items()},
            }
            reference = original[
                (original.system == system) & (original.tier == tier)
            ].iloc[0]
            checked = (
                [f"recall@{k}" for k in KS]
                + ["mrr@10", "ndcg@10"]
                + [
                    f"any_equivalent_{kind}@{k}"
                    for kind in ("hit", "recall")
                    for k in KS
                ]
            )
            if any(abs(row[key] - reference[key]) > 1e-10 for key in checked):
                raise ValueError(
                    f"Exported metrics differ from release: {system}/{tier}"
                )
            if system in {
                "rrf_all",
                "ranker_text",
                "ranker_all_retrieval",
                "ranker_math",
                "full_hybrid",
            }:
                oracle = (
                    sum(pool_hard[qid] for qid in expected_ids) / 15000
                    if tier == "hard"
                    else None
                )
                if (
                    tier == "hard"
                    and abs(oracle - reference.oracle_recall_candidates) > 1e-10
                ):
                    raise ValueError("Pool oracle differs from release")
            rechecked.append(row)
        print(f"verified {system}", flush=True)
    counts = {
        "not_in_source_union": sum(not union_hard[qid] for qid in expected_ids),
        "lost_by_pool_200": sum(
            union_hard[qid] and not pool_hard[qid] for qid in expected_ids
        ),
        "in_pool_below_final_top10": sum(
            pool_hard[qid] and not final_hit_hard[qid] for qid in expected_ids
        ),
        "in_final_top10": sum(final_hit_hard[qid] for qid in expected_ids),
    }
    if list(counts.values()) != [9005, 437, 4926, 632]:
        raise ValueError(f"Exported failure partition differs: {counts}")
    pd.DataFrame(rechecked).to_csv(OUT / "export_metric_recheck.csv", index=False)
    (OUT / "export_verification.json").write_text(
        json.dumps(
            {
                "systems_recomputed": len({r["system"] for r in rechecked}),
                "tiers": list(TIERS),
                "queries_per_system": 15000,
                "official_and_any_equivalent_metrics_match": True,
                "hard_oracle_pool_matches": True,
                "failure_partition": counts,
                "no_raw_text_exported": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"systems": len({r["system"] for r in rechecked}), "partition": counts}
        )
    )


if __name__ == "__main__":
    main()
