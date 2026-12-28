"""Prepare processed Parquet, conservative leakage exclusions, and pilot dev data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_data import check_files  # noqa: E402
from download_data import sha256  # noqa: E402

from src.preprocessing.leakage import CandidateIndex, UnionFind  # noqa: E402
from src.preprocessing.pilot import build_pilot, validate_pilot  # noqa: E402
from src.preprocessing.text import (  # noqa: E402
    clean_markdown,
    features,
    year_from_competition,
)

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs" / "data.yaml"


def write_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def core_rows(manifest: dict) -> list[dict]:
    rows = []
    files = sorted(
        (
            RAW / item["local_path"]
            for item in manifest["files"]
            if item["repo"] == "ShadenA/MathNet"
        )
    )
    for path in files:
        columns = [
            "id",
            "problem_markdown",
            "solutions_markdown",
            "country",
            "competition",
            "topics_flat",
            "language",
            "problem_type",
            "final_answer",
        ]
        table = pq.read_table(path, columns=columns)
        image_counts = pc.list_value_length(
            pq.read_table(path, columns=["images"])["images"]
        ).to_pylist()
        for item, image_count in zip(table.to_pylist(), image_counts, strict=True):
            raw = item["problem_markdown"] or ""
            prepared = features(raw)
            solutions_raw = item["solutions_markdown"] or []
            solutions_clean = [clean_markdown(value) for value in solutions_raw]
            topics = item["topics_flat"] or []
            rows.append(
                {
                    "id": item["id"],
                    "raw_text": raw,
                    **prepared,
                    "raw_solutions": solutions_raw,
                    "clean_solutions": solutions_clean,
                    "solution_char_len": sum(map(len, solutions_clean)),
                    "solution_word_len": sum(
                        len(value.split()) for value in solutions_clean
                    ),
                    "country": item["country"],
                    "competition": item["competition"],
                    "year": year_from_competition(item["competition"]),
                    "topics": topics,
                    "major_topics": sorted({value.split(" > ")[0] for value in topics}),
                    "language": item["language"],
                    "problem_type": item["problem_type"],
                    "final_answer": item["final_answer"],
                    "image_count": image_count or 0,
                }
            )
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate MathNet IDs")
    return rows


def retrieve_rows() -> tuple[list[dict], list[dict], list[dict]]:
    base = RAW / "mathnet_retrieve"

    def build(path: Path, is_query: bool):
        rows = []
        for item in read_jsonl(path):
            identifier = item["_id"]
            family, *suffix = identifier.split("::")
            kind = suffix[0] if suffix else "query"
            tier = suffix[1] if len(suffix) > 1 and kind == "eq" else None
            rows.append(
                {
                    "id": identifier,
                    "family_id": family,
                    "variant_kind": kind,
                    "tier": tier,
                    "is_query": is_query,
                    "raw_text": item["text"],
                    **features(item["text"]),
                }
            )
        return rows

    corpus = build(base / "easy/corpus.jsonl", False)
    queries = build(base / "easy/queries.jsonl", True)
    qrels = [
        {
            "query_id": item["query-id"],
            "doc_id": item["corpus-id"],
            "score": item["score"],
            "tier": tier,
        }
        for tier in ("easy", "medium", "hard")
        for item in read_jsonl(base / tier / "qrels/test.jsonl")
    ]
    cids, qids = {row["id"] for row in corpus}, {row["id"] for row in queries}
    if len(cids) != len(corpus) or len(qids) != len(queries):
        raise ValueError("Duplicate retrieval IDs")
    if any(
        row["query_id"] not in qids or row["doc_id"] not in cids or row["score"] != 1
        for row in qrels
    ):
        raise ValueError("Invalid official qrels")
    if Counter((row["query_id"], row["tier"]) for row in qrels) != Counter(
        {(qid, tier): 1 for qid in qids for tier in ("easy", "medium", "hard")}
    ):
        raise ValueError("Official qrels must have one positive per query and tier")
    return corpus, queries, qrels


def group_core(rows: list[dict], config: dict) -> tuple[list[str], dict, list[dict]]:
    uf = UnionFind(len(rows))
    # Source booklet groups are used only when a year is actually present.
    if config["group_by_competition_year"]:
        source_first = {}
        for i, row in enumerate(rows):
            if row["year"] and row["competition"]:
                key = (row["country"], row["competition"].casefold(), row["year"])
                if key in source_first:
                    uf.union(i, source_first[key])
                else:
                    source_first[key] = i
    index = CandidateIndex(
        rows,
        config["max_token_document_frequency"],
        config["max_formula_document_frequency"],
    )
    reasons = Counter()
    links = []
    for i, row in enumerate(rows):
        matches = index.find_all(
            row,
            max_rare_tokens=config["max_rare_tokens_per_query"],
            fuzzy_threshold=config["fuzzy_ratio_threshold"],
            jaccard_threshold=config["token_jaccard_threshold"],
            same_index=i,
        )
        for reason, j, score in matches:
            if reason != "id":
                uf.union(i, j)
                reasons[reason] += 1
                links.append(
                    {
                        "id_a": row["id"],
                        "id_b": rows[j]["id"],
                        "reason": reason,
                        "similarity": score,
                        "language_a": row["language"],
                        "language_b": rows[j]["language"],
                    }
                )
    members = defaultdict(list)
    for i in range(len(rows)):
        members[uf.find(i)].append(i)
    group_ids = [""] * len(rows)
    for group in members.values():
        group_id = min(rows[i]["id"] for i in group)
        for i in group:
            group_ids[i] = group_id
    return (
        group_ids,
        {
            "group_count": len(members),
            "largest_group": max(map(len, members.values())),
            "within_core_match_counts": dict(reasons),
        },
        links,
    )


def detect_leakage(core: list[dict], retrieval: list[dict], config: dict):
    index = CandidateIndex(
        retrieval,
        config["max_token_document_frequency"],
        config["max_formula_document_frequency"],
    )
    matches, reasons_by_id = [], {}
    counts = Counter()
    priority = ("id", "exact_text", "normalized_text", "near_text", "rare_formula")
    for n, row in enumerate(core, 1):
        found = index.find(
            row,
            max_rare_tokens=config["max_rare_tokens_per_query"],
            fuzzy_threshold=config["fuzzy_ratio_threshold"],
            jaccard_threshold=config["token_jaccard_threshold"],
        )
        reasons_by_id[row["id"]] = set(found)
        for reason, (i, score) in sorted(found.items()):
            counts[reason] += 1
            hit = retrieval[i]
            matches.append(
                {
                    "mathnet_id": row["id"],
                    "retrieve_id": hit["id"],
                    "retrieve_family": hit["family_id"],
                    "reason": reason,
                    "similarity": score,
                    "retrieve_is_query": hit["is_query"],
                }
            )
        if n % 5000 == 0:
            print(f"leakage checked {n}/{len(core)}", flush=True)
    primary = Counter(
        next(
            (reason for reason in priority if reason in reasons_by_id[row["id"]]),
            "none",
        )
        for row in core
    )
    return (
        matches,
        reasons_by_id,
        {reason: counts[reason] for reason in priority},
        {**{reason: primary[reason] for reason in priority}, "none": primary["none"]},
    )


def assign_splits(
    rows: list[dict],
    group_ids: list[str],
    reasons_by_id: dict,
    seed: int,
    dev_fraction: float,
) -> dict:
    direct_groups = {
        gid
        for row, gid in zip(rows, group_ids, strict=True)
        if reasons_by_id[row["id"]]
    }
    groups_by_split = defaultdict(set)
    exclusion = Counter()
    for row, gid in zip(rows, group_ids, strict=True):
        row["group_id"] = gid
        row["leakage_reasons"] = sorted(reasons_by_id[row["id"]])
        if gid in direct_groups:
            split = "excluded"
            exclusion["direct" if row["leakage_reasons"] else "group_closure"] += 1
        else:
            fraction = (
                int(hashlib.sha256(f"{seed}:{gid}".encode()).hexdigest()[:16], 16)
                / 2**64
            )
            split = "dev" if fraction < dev_fraction else "train"
        row["split"] = split
        groups_by_split[split].add(gid)
    assert groups_by_split["train"].isdisjoint(groups_by_split["dev"])
    assert groups_by_split["excluded"].isdisjoint(
        groups_by_split["train"] | groups_by_split["dev"]
    )
    return {
        "counts": dict(Counter(row["split"] for row in rows)),
        "group_counts": {key: len(value) for key, value in groups_by_split.items()},
        "exclusion": dict(exclusion),
        "group_overlap": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    bad = check_files(manifest)
    if bad:
        raise RuntimeError("Raw file integrity failure: " + "; ".join(bad))
    core = core_rows(manifest)
    corpus, queries, qrels = retrieve_rows()
    print(
        f"loaded {len(core)} MathNet, {len(corpus)} corpus, {len(queries)} queries",
        flush=True,
    )
    leakage_config = config["leakage"]
    groups, group_stats, core_links = group_core(core, leakage_config)
    print(f"formed {group_stats['group_count']} MathNet groups", flush=True)
    matches, reasons, reason_counts, primary_counts = detect_leakage(
        core, corpus + queries, leakage_config
    )
    split_stats = assign_splits(
        core, groups, reasons, config["seed"], config["dev_fraction"]
    )
    print(f"split counts: {split_stats['counts']}", flush=True)
    train = [row for row in core if row["split"] == "train"]
    dev = [row for row in core if row["split"] == "dev"]
    if not train or not dev:
        raise RuntimeError("Train or dev split is empty")
    pilot = build_pilot(
        dev,
        PROCESSED / "pilot",
        REPORTS / "manual_review.csv",
        config["seed"],
        config["pilot"]["verified_algebra_queries"],
        config["pilot"]["pending_mathnet_queries"],
    )
    validate_pilot(pilot)
    outputs = {
        "mathnet_all.parquet": core,
        "mathnet_train.parquet": train,
        "mathnet_dev.parquet": dev,
        "retrieve_corpus.parquet": corpus,
        "retrieve_queries.parquet": queries,
        "retrieve_qrels.parquet": qrels,
        "leakage_matches.parquet": matches,
        "core_duplicate_links.parquet": core_links,
        "pilot/queries.parquet": pilot["queries"],
        "pilot/corpus.parquet": pilot["corpus"],
        "pilot/verified_qrels.parquet": pilot["verified_qrels"],
        "pilot/pending_qrels.parquet": pilot["pending_qrels"],
    }
    files = []
    for name, rows in outputs.items():
        path = PROCESSED / name
        write_parquet(rows, path)
        files.append(
            {
                "path": name,
                "rows": len(rows),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    REPORTS.mkdir(exist_ok=True)
    leakage_stats = {
        "mathnet_rows": len(core),
        "retrieve_rows_checked": len(corpus) + len(queries),
        "retrieve_families_checked": len(
            {row["family_id"] for row in corpus + queries}
        ),
        "direct_reason_counts_nonexclusive": reason_counts,
        "direct_primary_reason_counts": primary_counts,
        "groups": group_stats,
        "splits": split_stats,
        "pilot": {
            "verified_queries": len(pilot["verified_qrels"]),
            "pending_queries": len(pilot["pending_qrels"]),
            "manual_review_rows": pilot["manual_review_rows"],
        },
    }
    (REPORTS / "leakage_stats.json").write_text(
        json.dumps(leakage_stats, indent=2) + "\n", encoding="utf-8"
    )
    code_files = (
        "scripts/prepare_data.py",
        "src/preprocessing/text.py",
        "src/preprocessing/leakage.py",
        "src/preprocessing/pilot.py",
    )
    result = {
        "format_version": 1,
        "raw_revisions": {
            repo: info["revision"] for repo, info in manifest["sources"].items()
        },
        "config_sha256": sha256(args.config),
        "code_sha256": {name: sha256(ROOT / name) for name in code_files},
        "python_version": sys.version.split()[0],
        "package_versions": {
            name: version(name) for name in ("pyarrow", "rapidfuzz", "sympy", "PyYAML")
        },
        "seed": config["seed"],
        "files": files,
        "splits": split_stats,
    }
    (PROCESSED / "manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(leakage_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
