"""Audit pinned MathNet files without modifying official labels."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from download_data import MANIFEST, RAW, ROOT, sha256

TIERS = ("easy", "medium", "hard")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def check_files(manifest: dict) -> list[str]:
    problems = []
    for item in manifest["files"]:
        path = RAW / item["local_path"]
        if not path.is_file():
            problems.append(f"missing: {item['local_path']}")
        elif path.stat().st_size != item["size"]:
            problems.append(f"size mismatch: {item['local_path']}")
        elif item.get("sha256") and sha256(path) != item["sha256"]:
            problems.append(f"sha256 mismatch: {item['local_path']}")
    return problems


def audit_core(paths: list[Path]) -> dict:
    counts = Counter()
    nulls = Counter()
    blanks = Counter()
    duplicates = Counter()
    ids = set()
    texts = set()
    schema = None
    for path in paths:
        pf = pq.ParquetFile(path)
        fields = {field.name: str(field.type) for field in pf.schema_arrow}
        if schema is None:
            schema = fields
        elif schema != fields:
            counts["schema_mismatch_files"] += 1
        for batch in pf.iter_batches(batch_size=512):
            # Rows are small enough per batch; image bytes are not retained.
            for row in batch.to_pylist():
                counts["rows"] += 1
                for key, value in row.items():
                    if value is None:
                        nulls[key] += 1
                    elif value == "" or value == []:
                        blanks[key] += 1
                key = row.get("id")
                if key in ids:
                    duplicates["id"] += 1
                ids.add(key)
                problem = row.get("problem_markdown")
                if problem in texts:
                    duplicates["problem_markdown_exact"] += 1
                texts.add(problem)
                if row.get("images"):
                    counts["rows_with_images"] += 1
                    counts["image_items"] += len(row["images"])
                if row.get("solutions_markdown"):
                    counts["rows_with_solutions"] += 1
    return {
        "files": len(paths),
        "counts": dict(counts),
        "schema": schema,
        "nulls": dict(nulls),
        "blanks": dict(blanks),
        "duplicates": dict(duplicates),
        "unique_ids": len(ids),
        "unique_problem_texts": len(texts),
    }


def audit_retrieval() -> dict:
    base = RAW / "mathnet_retrieve"
    corpus = list(read_jsonl(base / "easy/corpus.jsonl"))
    queries = list(read_jsonl(base / "easy/queries.jsonl"))
    corpus_ids = [row.get("_id") for row in corpus]
    query_ids = [row.get("_id") for row in queries]
    cset, qset = set(corpus_ids), set(query_ids)
    result = {
        "corpus": {
            "rows": len(corpus),
            "unique_ids": len(cset),
            "columns": sorted(set().union(*(row.keys() for row in corpus))),
            "missing_ids": sum(not x for x in corpus_ids),
            "blank_text": sum(not str(row.get("text") or "").strip() for row in corpus),
        },
        "queries": {
            "rows": len(queries),
            "unique_ids": len(qset),
            "columns": sorted(set().union(*(row.keys() for row in queries))),
            "missing_ids": sum(not x for x in query_ids),
            "blank_text": sum(
                not str(row.get("text") or "").strip() for row in queries
            ),
        },
        "tiers": {},
    }
    result["corpus"]["duplicate_ids"] = len(corpus_ids) - len(cset)
    result["queries"]["duplicate_ids"] = len(query_ids) - len(qset)
    result["corpus"]["duplicate_texts_exact"] = len(corpus) - len(
        {row.get("text") for row in corpus}
    )
    result["queries"]["duplicate_texts_exact"] = len(queries) - len(
        {row.get("text") for row in queries}
    )
    result["corpus"]["id_kinds"] = dict(
        Counter(
            "equivalent"
            if "::eq::" in str(x)
            else "near_miss"
            if "::nm::" in str(x)
            else "other"
            for x in corpus_ids
        )
    )
    family_kinds = defaultdict(Counter)
    for identifier in corpus_ids:
        parts = str(identifier).split("::")
        if len(parts) >= 2:
            family_kinds[parts[0]][parts[1]] += 1
    result["corpus"]["query_family_equivalent_counts"] = dict(
        sorted(Counter(family_kinds[q]["eq"] for q in qset).items())
    )
    result["corpus"]["query_family_near_miss_counts"] = dict(
        sorted(Counter(family_kinds[q]["nm"] for q in qset).items())
    )
    result["corpus"]["nonquery_families"] = len(family_kinds.keys() - qset)
    gold_by_tier = {}
    for tier in TIERS:
        rows = list(read_jsonl(base / tier / "qrels/test.jsonl"))
        columns = sorted(set().union(*(row.keys() for row in rows)))
        query_key = "query-id"
        corpus_key = "corpus-id"
        gold = defaultdict(set)
        scores = Counter()
        missing_q = missing_c = 0
        for row in rows:
            qid, cid = row.get(query_key), row.get(corpus_key)
            missing_q += qid not in qset
            missing_c += cid not in cset
            gold[qid].add(cid)
            scores[str(row.get("score"))] += 1
        gold_by_tier[tier] = gold
        result["tiers"][tier] = {
            "rows": len(rows),
            "columns": columns,
            "scores": dict(scores),
            "unique_queries": len(gold),
            "missing_queries": len(qset - gold.keys()),
            "multi_positive_queries": sum(len(v) != 1 for v in gold.values()),
            "broken_query_references": missing_q,
            "broken_corpus_references": missing_c,
            "duplicate_pairs": len(rows) - sum(map(len, gold.values())),
            "wrong_tier_positive": sum(
                not str(cid).endswith(f"::eq::{tier}")
                for values in gold.values()
                for cid in values
            ),
            "wrong_family_positive": sum(
                not str(cid).startswith(str(qid) + "::")
                for qid, values in gold.items()
                for cid in values
            ),
        }
    result["cross_tier"] = {
        "same_gold_count": sum(
            len(set.union(*(gold_by_tier[t][q] for t in TIERS))) < 3 for q in qset
        ),
        "alternate_gold_present_in_corpus": sum(
            all(next(iter(gold_by_tier[t][q]), None) in cset for t in TIERS)
            for q in qset
        ),
    }
    return result


def structural_errors(report: dict) -> list[str]:
    errors = []
    core = report["mathnet"]
    if core["counts"].get("schema_mismatch_files", 0) or core["duplicates"].get(
        "id", 0
    ):
        errors.append("MathNet schema mismatch or duplicate IDs")
    retrieve = report["retrieve"]
    for kind in ("corpus", "queries"):
        if retrieve[kind]["duplicate_ids"] or retrieve[kind]["missing_ids"]:
            errors.append(f"{kind} has missing or duplicate IDs")
    for tier, values in retrieve["tiers"].items():
        keys = (
            "missing_queries",
            "multi_positive_queries",
            "broken_query_references",
            "broken_corpus_references",
            "duplicate_pairs",
            "wrong_tier_positive",
            "wrong_family_positive",
        )
        if any(values[key] for key in keys) or values["scores"] != {
            "1": values["rows"]
        }:
            errors.append(f"{tier} qrels failed structural checks")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "audit_report.json"
    )
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = check_files(manifest)
    if errors:
        raise RuntimeError("Data integrity check failed:\n" + "\n".join(errors))
    paths = [
        RAW / f["local_path"]
        for f in manifest["files"]
        if f["repo"] == "ShadenA/MathNet"
    ]
    report = {
        "source_revisions": {
            key: value["revision"] for key, value in manifest["sources"].items()
        },
        "file_integrity": {"checked": len(manifest["files"]), "errors": errors},
        "mathnet": audit_core(paths),
        "retrieve": audit_retrieval(),
    }
    report["structural_errors"] = structural_errors(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["structural_errors"]:
        raise RuntimeError(
            "Structural data checks failed: " + "; ".join(report["structural_errors"])
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
