"""Conservative pair checks and leakage/duplicate audits."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from rapidfuzz.fuzz import ratio

from src.features.equivalence import Verdict, canonical_signature, check_equivalence
from src.preprocessing.math_parser import parse_problem


def verified_verdict(query: str, document: str) -> Verdict:
    return check_equivalence(parse_problem(query), parse_problem(document)).verdict


def require_label(query: str, document: str, label: int) -> None:
    expected = Verdict.EQUIVALENT if label == 1 else Verdict.NON_EQUIVALENT
    actual = verified_verdict(query, document)
    if actual != expected:
        raise ValueError(f"Expected {expected.value}, got {actual.value}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().casefold().encode("utf-8")).hexdigest()


def _shingles(text: str) -> set[str]:
    value = re.sub(r"\s+", " ", text.casefold())
    return {value[i : i + 5] for i in range(max(1, len(value) - 4))}


def duplicate_audit(rows: list[dict], threshold: float = 0.92) -> dict:
    """LSH-like shingle bands shortlist candidates; no corpus-wide pairwise scan."""
    hashes = defaultdict(list)
    bands = defaultdict(list)
    near = []
    cross_split_near = []
    existing_dev_near = []
    train_holdout_near = []
    for i, row in enumerate(rows):
        text = row["document"]
        hashes[sha256_text(text)].append(i)
        shingles = _shingles(text)
        if not shingles:
            continue
        minima = sorted(
            int(hashlib.blake2b(token.encode(), digest_size=8).hexdigest(), 16)
            for token in shingles
        )[:8]
        for band_index in range(0, len(minima), 2):
            bands[(band_index, tuple(minima[band_index : band_index + 2]))].append(i)
    candidates = set()
    for indices in bands.values():
        if len(indices) > 400:
            continue
        for a_index, a in enumerate(indices):
            for b in indices[a_index + 1 :]:
                if rows[a]["group_id"] != rows[b]["group_id"]:
                    candidates.add((min(a, b), max(a, b)))
    for a, b in candidates:
        if ratio(rows[a]["document"], rows[b]["document"]) / 100 >= threshold:
            near.append((a, b))
            if rows[a].get("split") != rows[b].get("split"):
                cross_split_near.append((a, b))
                splits = {rows[a].get("split"), rows[b].get("split")}
                if "existing_dev" in splits:
                    existing_dev_near.append((a, b))
                elif splits == {"train", "holdout"}:
                    train_holdout_near.append((a, b))
    return {
        "exact_duplicate_document_texts": sum(
            len(v) - 1 for v in hashes.values() if len(v) > 1
        ),
        "cross_group_near_duplicate_pairs": len(near),
        "candidate_pairs_checked": len(candidates),
        "cross_split_near_duplicate_pairs": len(cross_split_near),
        "existing_dev_near_duplicate_pairs": len(existing_dev_near),
        "train_holdout_near_duplicate_pairs": len(train_holdout_near),
        "near_example_indices": near[:20],
        "cross_split_example_indices": cross_split_near[:20],
    }


def validate_rows(
    rows: list[dict],
    train_source_ids: set[str],
    dev_source_ids: set[str],
    forbidden_signatures: set[str],
) -> dict:
    if train_source_ids & dev_source_ids:
        raise ValueError("MathNet train/dev source overlap")
    labels = defaultdict(set)
    for row in rows:
        if row["source_task_id"] not in train_source_ids:
            raise ValueError("Unknown train source task")
        if row["source_task_id"] in dev_source_ids:
            raise ValueError("Dev source task leaked")
        candidate_source_id = row.get("candidate_source_task_id")
        if candidate_source_id is not None and (
            candidate_source_id not in train_source_ids
            or candidate_source_id in dev_source_ids
        ):
            raise ValueError("Candidate source task is outside independent train")
        if row["verification_method"] != "symbolic_exact":
            raise ValueError("Unverified pair in supervised rows")
        labels[(row["query"], row["document"])].add(row["label"])
        signature = canonical_signature(parse_problem(row["query"]))
        if signature in forbidden_signatures:
            raise ValueError("Existing dev mathematical signature leaked")
    if any(len(values) > 1 for values in labels.values()):
        raise ValueError("Conflicting pair labels")
    return {
        "pairs": len(rows),
        "unique_query_document_pairs": len(labels),
        "conflicting_pairs": 0,
        "source_overlap": 0,
        "dev_signature_overlap": 0,
    }
