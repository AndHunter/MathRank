"""Screen authored annotation drafts against both processed source corpora.

This is a scalable lexical candidate screen, not proof of semantic independence.
It streams upstream Parquet and only fuzzy-scores rows sharing query terms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.text import WORD_RE, match_text


def terms(text: str) -> frozenset[str]:
    return frozenset(word for word in WORD_RE.findall(text) if len(word) >= 3)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_rows(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                yield {
                    "id": record["id"],
                    "raw_text": record["text"],
                    "match_text": match_text(record["text"]),
                    "family_id": record.get("family_id"),
                }
        return
    parquet = pq.ParquetFile(path)
    fields = parquet.schema.names
    identifier = (
        "id" if "id" in fields else "doc_id" if "doc_id" in fields else "query_id"
    )
    raw = "raw_text" if "raw_text" in fields else "text"
    columns = [identifier, raw]
    if "match_text" in fields:
        columns.append("match_text")
    if "family_id" in fields:
        columns.append("family_id")
    for batch in parquet.iter_batches(batch_size=2048, columns=columns):
        for record in batch.to_pylist():
            yield {
                "id": record[identifier],
                "raw_text": record[raw],
                "match_text": record.get("match_text") or match_text(record[raw]),
                "family_id": record.get("family_id"),
            }


def screen(queue: dict, sources: dict[str, Path]) -> dict:
    drafts = [
        {"draft_id": q["query_id"], "raw": q["text"]} for q in queue["queries"]
    ] + [
        {"draft_id": c["document_id"], "raw": c["text"]}
        for q in queue["queries"]
        for c in q["candidates"]
    ]
    for draft in drafts:
        draft["normalized"] = match_text(draft["raw"])
        draft["terms"] = terms(draft["normalized"])
    inverted: dict[str, set[int]] = defaultdict(set)
    raw_index: dict[str, set[int]] = defaultdict(set)
    normalized_index: dict[str, set[int]] = defaultdict(set)
    id_index: dict[str, set[int]] = defaultdict(set)
    for index, draft in enumerate(drafts):
        raw_index[draft["raw"]].add(index)
        normalized_index[draft["normalized"]].add(index)
        id_index[draft["draft_id"]].add(index)
        for term in draft["terms"]:
            inverted[term].add(index)
    matches = []
    checked = {}
    for source_name, source_path in sources.items():
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        checked[source_name] = 0
        for row in source_rows(source_path):
            checked[source_name] += 1
            normalized = row["match_text"] or match_text(row["raw_text"])
            bag = terms(normalized)
            candidate_counts = Counter(
                i for term in bag for i in inverted.get(term, ())
            )
            exact_candidates = (
                id_index.get(row["id"], set())
                | raw_index.get(row["raw_text"], set())
                | normalized_index.get(normalized, set())
            )
            for index in exact_candidates:
                candidate_counts[index] += 0
            for index, count in candidate_counts.items():
                draft = drafts[index]
                reason = None
                score = 0.0
                if row["id"] == draft["draft_id"]:
                    reason, score = "id", 1.0
                elif row["raw_text"] == draft["raw"]:
                    reason, score = "exact_text", 1.0
                elif normalized == draft["normalized"]:
                    reason, score = "normalized_text", 1.0
                elif count >= 2:
                    length_ratio = min(len(normalized), len(draft["normalized"])) / max(
                        len(normalized), len(draft["normalized"]), 1
                    )
                    if length_ratio >= 0.65:
                        jaccard = count / max(len(bag | draft["terms"]), 1)
                        similarity = fuzz.ratio(normalized, draft["normalized"]) / 100
                        if similarity >= 0.86 or (
                            jaccard >= 0.78
                            and count >= 3
                            and len(draft["terms"]) >= 5
                            and similarity >= 0.72
                        ):
                            reason, score = "near_text", max(jaccard, similarity)
                if reason:
                    matches.append(
                        {
                            "draft_id": draft["draft_id"],
                            "source": source_name,
                            "source_id": row["id"],
                            "source_family_id": row.get("family_id"),
                            "reason": reason,
                            "score": round(score, 4),
                        }
                    )
    counts = dict(Counter(item["reason"] for item in matches))
    return {
        "queue_version": queue["version"],
        "status": "lexical_screen_only",
        "source_rows": checked,
        "match_counts": counts,
        "matches": matches,
        "limitations": "Rare paraphrases and semantic equivalents may evade lexical screening; expert provenance review remains required.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue", type=Path, default=ROOT / "data/annotation/pilot_v0.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/annotation_leakage_pilot.json"
    )
    args = parser.parse_args()
    queue_bytes = args.queue.read_bytes()
    queue = json.loads(queue_bytes)
    sources = {
        "mathnet": ROOT / "data/processed/mathnet_all.parquet",
        "mathnet_retrieve_corpus": ROOT / "data/processed/retrieve_corpus.parquet",
        "baseline_dev_corpus": ROOT / "data/processed/baseline_dev/corpus.parquet",
        "baseline_dev_queries": ROOT / "data/processed/baseline_dev/queries.parquet",
        "dense_dev_corpus": ROOT / "data/processed/dense_dev/corpus.parquet",
        "dense_dev_queries": ROOT / "data/processed/dense_dev/queries.parquet",
        "demo_corpus": ROOT / "data/demo/problems_v1.jsonl",
    }
    source_hashes = {name: sha256_file(path) for name, path in sources.items()}
    manifest = json.loads(
        (ROOT / "data/processed/manifest.json").read_text(encoding="utf-8")
    )
    expected_hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    for source_name in ("mathnet", "mathnet_retrieve_corpus"):
        filename = sources[source_name].name
        if source_hashes[source_name] != expected_hashes[filename]:
            raise ValueError(f"Processed source checksum mismatch: {source_name}")
    result = screen(queue, sources)
    result["source_sha256"] = source_hashes
    result["queue_sha256"] = hashlib.sha256(queue_bytes).hexdigest()
    result["processed_manifest_sha256"] = hashlib.sha256(
        (ROOT / "data/processed/manifest.json").read_bytes()
    ).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(result["source_rows"], result["match_counts"])


if __name__ == "__main__":
    main()
