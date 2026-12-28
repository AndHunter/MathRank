"""Build independent, symbolically verified LTR groups and fixed candidate pools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.positive_generation import TRAIN_TEMPLATES, make_group
from src.evaluation.benchmark import load_verified_dev
from src.features.equivalence import canonical_signature
from src.preprocessing.math_parser import parse_problem
from src.ranking.workflow import load_config, make_feature_rows, path, sha256
from src.retrieval.base import Document


def build_groups(config: dict):
    old = pd.read_parquet(path(config, "stage6") / "groups.parquet")
    holdout = pd.read_parquet(path(config, "stage6") / "holdout_groups.parquet")
    previous_source_groups = set(old.source_group_id) | set(holdout.source_group_id)
    previous_signatures = set(old.query_signature) | set(holdout.query_signature)
    stage6_pairs = pd.read_parquet(
        path(config, "stage6") / "pairs.parquet", columns=["document_signature"]
    )
    previous_signatures.update(stage6_pairs.document_signature.dropna())
    for key in ("original_dev", "supplemental_dev"):
        documents, queries, _ = load_verified_dev(path(config, key))
        previous_signatures.update(
            canonical_signature(parse_problem(row["text"])) for row in queries
        )
        previous_signatures.update(
            canonical_signature(parse_problem(doc.text)) for doc in documents
        )
    previous_signatures.discard(None)
    sources = pd.read_parquet(path(config, "mathnet_train"), columns=["id", "group_id"])
    used = set()
    groups = []
    seed = config["seed"]
    for row in sources.sort_values("id").to_dict("records"):
        if row["group_id"] in previous_source_groups | used:
            continue
        kind = TRAIN_TEMPLATES[len(groups) % len(TRAIN_TEMPLATES)]
        for nonce in range(100):
            group = make_group(
                row["id"],
                row["group_id"],
                kind,
                seed,
                split="ranking_train",
                nonce=nonce,
            )
            signatures = {
                canonical_signature(parse_problem(text))
                for text in (group.query, group.positive, group.hard_1, group.hard_2)
            }
            if None not in signatures and not signatures & previous_signatures:
                break
        else:
            continue
        groups.append(group)
        used.add(row["group_id"])
        previous_signatures.update(signatures)
        if len(groups) == config["train_groups"]:
            break
    if len(groups) != config["train_groups"]:
        raise ValueError("Insufficient new verified ranking groups")
    return groups, old, holdout


def main():
    config = load_config()
    output = path(config, "ranking_data")
    output.mkdir(parents=True, exist_ok=True)
    groups, old, holdout = build_groups(config)
    corpus = []
    queries = []
    metadata = []
    signatures = {}
    for group in groups:
        queries.append(
            {
                "query_id": group.group_id,
                "text": group.query,
                "task_kind": group.template_family,
            }
        )
        metadata.append(
            {
                "query_id": group.group_id,
                "source_task_id": group.source_task_id,
                "source_group_id": group.source_group_id,
                "template_family": group.template_family,
                "query_signature": group.query_signature,
            }
        )
        for role in ("positive", "hard_1", "hard_2"):
            doc_id = f"{group.group_id}:{role}"
            text = getattr(group, role)
            signature = canonical_signature(parse_problem(text))
            if signature is None:
                raise ValueError("Unverified generated document")
            corpus.append(Document(doc_id, text))
            signatures[doc_id] = signature
    qrels = {}
    qrel_rows = []
    for group in groups:
        relevant = {
            doc_id: 1
            for doc_id, sig in signatures.items()
            if sig == group.query_signature
        }
        if f"{group.group_id}:positive" not in relevant:
            raise ValueError("Generated positive failed symbolic verification")
        qrels[group.group_id] = relevant
        qrel_rows.extend(
            {
                "query_id": group.group_id,
                "document_id": doc_id,
                "relevance": 1,
                "verification_method": "symbolic_exact",
            }
            for doc_id in relevant
        )
    if set(x.source_task_id for x in groups) & set(old.source_task_id) | set(
        x.source_task_id for x in groups
    ) & set(holdout.source_task_id):
        raise ValueError("Ranking source task overlap with encoder data")
    print(
        f"New groups: {len(groups)}, corpus: {len(corpus)}, qrels: {len(qrel_rows)}",
        flush=True,
    )
    frame, pool, timing, build = make_feature_rows(config, corpus, queries, qrels)
    frame.to_parquet(output / "ranking_train.parquet", index=False)
    pool.to_parquet(output / "ranking_train_candidates.parquet", index=False)
    pd.DataFrame([vars(doc) for doc in corpus]).to_parquet(
        output / "ranking_corpus.parquet", index=False
    )
    pd.DataFrame(queries).to_parquet(output / "ranking_queries.parquet", index=False)
    pd.DataFrame(qrel_rows).to_parquet(output / "ranking_qrels.parquet", index=False)
    pd.DataFrame(metadata).to_parquet(
        output / "ranking_group_provenance.parquet", index=False
    )
    pd.DataFrame(
        [{k: v for k, v in row.items() if k != "source_results"} for row in timing]
    ).to_parquet(output / "ranking_timings.parquet", index=False)
    missing = sum(
        not bool(frame.loc[frame.query_id == qid, "relevance"].sum()) for qid in qrels
    )
    manifest = {
        "seed": config["seed"],
        "groups": len(groups),
        "documents": len(corpus),
        "qrels": len(qrel_rows),
        "candidate_rows": len(frame),
        "candidate_missed_groups": missing,
        "source_overlap_with_stage6": 0,
        "verification": "exact_canonical_form_with_domain",
        "build_seconds_by_retriever": build,
        "config_sha256": sha256(ROOT / "configs/ranking.yaml"),
        "stage6_groups_sha256": sha256(path(config, "stage6") / "groups.parquet"),
        "stage6_holdout_sha256": sha256(
            path(config, "stage6") / "holdout_groups.parquet"
        ),
        "files": {file.name: sha256(file) for file in sorted(output.glob("*.parquet"))},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    review = pd.read_parquet(path(config, "stage6") / "manual_review_queue.parquet")
    if not review.review_status.eq("pending").all():
        raise ValueError("Manual review queue contains unexpected adjudicated rows")
    review.to_csv(
        ROOT / "reports/stage8_real_review.csv", index=False, encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "groups",
                    "documents",
                    "qrels",
                    "candidate_rows",
                    "candidate_missed_groups",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
