"""Frozen train-only retrieval mining with strict symbolic label filtering."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.features.equivalence import Verdict, canonical_signature, check_equivalence
from src.models.encoder import EncoderSpec
from src.preprocessing.math_parser import parse_problem
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.symbolic import SymbolicRetriever

from .positive_generation import GeneratedGroup


@dataclass(frozen=True)
class ControlledDocument:
    doc_id: str
    text: str
    source_group_id: str
    source_task_id: str
    template_family: str
    signature: str
    role: str


def controlled_corpus(
    groups: list[GeneratedGroup],
) -> tuple[list[ControlledDocument], int]:
    output = []
    seen = set()
    duplicate_count = 0
    for group in groups:
        for role, text in [
            ("positive", group.positive),
            ("hard_1", group.hard_1),
            ("hard_2", group.hard_2),
        ]:
            if text in seen:
                duplicate_count += 1
                continue
            seen.add(text)
            signature = canonical_signature(parse_problem(text))
            if signature is None:
                raise ValueError("Generated controlled document is not verifiable")
            output.append(
                ControlledDocument(
                    f"{group.group_id}:{role}",
                    text,
                    group.group_id,
                    group.source_task_id,
                    group.template_family,
                    signature,
                    role,
                )
            )
    return output, duplicate_count


def _models(corpus: list[Document], e5: DenseRetriever, candidate_limit: int):
    models = {
        "bm25": BM25Retriever(),
        "math_bm25": MathAwareBM25Retriever(normalize_notation=False),
        "symbolic": SymbolicRetriever(candidate_limit=candidate_limit),
    }
    timings = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(corpus)
        timings[name] = time.perf_counter() - start
    start = time.perf_counter()
    e5.fit(corpus)
    timings["e5"] = time.perf_counter() - start
    models["e5"] = e5
    return models, timings


def mine_controlled(
    groups: list[GeneratedGroup],
    documents: list[ControlledDocument],
    spec: EncoderSpec,
    model_cache: Path,
    embedding_cache: Path,
    top_k: int = 20,
    candidate_limit: int = 160,
) -> tuple[dict, list[dict], dict, dict]:
    corpus = [Document(item.doc_id, item.text) for item in documents]
    metadata = {item.doc_id: item for item in documents}
    e5 = DenseRetriever(spec, model_cache, embedding_cache, backend="auto")
    models, timings = _models(corpus, e5, candidate_limit)
    query_vectors = e5._encoder().encode(
        [group.query for group in groups], role="query"
    )
    vectors = {doc_id: e5.index.vectors[i] for i, doc_id in enumerate(e5.index.ids)}
    selected, retrieval_rows = {}, []
    for i, group in enumerate(groups):
        query = parse_problem(group.query)
        candidates = defaultdict(
            lambda: {"methods": set(), "best_rank": 10**9, "best_score": float("-inf")}
        )
        for method in ("bm25", "math_bm25", "e5", "symbolic"):
            hits = (
                e5.index.search(query_vectors[i], top_k)
                if method == "e5"
                else models[method].search(group.query, top_k)
            )
            for hit in hits:
                doc = metadata[hit.doc_id]
                if (
                    doc.source_group_id == group.group_id
                    or doc.signature == group.query_signature
                ):
                    continue
                state = candidates[hit.doc_id]
                state["methods"].add(method)
                state["best_rank"] = min(state["best_rank"], hit.rank)
                state["best_score"] = max(state["best_score"], hit.score)
                retrieval_rows.append(
                    {
                        "group_id": group.group_id,
                        "query": group.query,
                        "candidate_id": hit.doc_id,
                        "candidate_text": doc.text,
                        "method": method,
                        "rank": hit.rank,
                        "score": hit.score,
                        "candidate_source": "controlled_train",
                        "precheck": "different_exact_signature",
                    }
                )
        ordering = sorted(
            candidates,
            key=lambda doc_id: (
                candidates[doc_id]["best_rank"],
                -len(candidates[doc_id]["methods"]),
                doc_id,
            ),
        )
        chosen = None
        for doc_id in ordering:
            doc = metadata[doc_id]
            if doc.text in {group.query, group.positive, group.hard_1, group.hard_2}:
                continue
            verdict = check_equivalence(query, parse_problem(doc.text)).verdict
            if verdict == Verdict.NON_EQUIVALENT:
                chosen = doc_id
                break
        if chosen is None:
            raise ValueError(f"No verified mined hard negative for {group.group_id}")
        doc = metadata[chosen]
        selected[group.group_id] = {
            "document": doc.text,
            "candidate_id": chosen,
            "candidate_source_task_id": doc.source_task_id,
            "candidate_group_id": doc.source_group_id,
            "mined_by": sorted(candidates[chosen]["methods"]),
            "e5_cosine": float(query_vectors[i] @ vectors[chosen]),
        }
    stats = {
        "index_build_seconds": timings,
        "controlled_documents": len(documents),
        "retrieval_candidates": len(retrieval_rows),
        "selected": len(selected),
        "e5_device": e5._encoder().device,
        "e5_revision": spec.revision,
        "e5_peak_vram_mb": e5._encoder().peak_vram_mb(),
    }
    vector_cache = {
        "queries": query_vectors,
        "documents": vectors,
        "encoder": e5._encoder(),
    }
    return selected, retrieval_rows, stats, vector_cache


def mine_real_review_queue(
    groups: list[GeneratedGroup],
    real_sources: list[dict],
    spec: EncoderSpec,
    model_cache: Path,
    embedding_cache: Path,
    query_count: int = 40,
    top_k: int = 1,
    candidate_limit: int = 160,
) -> tuple[list[dict], dict]:
    """All real MathNet candidates remain unverified and outside supervised outputs."""
    corpus = [Document(row["id"], row["clean_text"]) for row in real_sources]
    models, timings = _models(
        corpus, DenseRetriever(spec, model_cache, embedding_cache), candidate_limit
    )
    e5 = models["e5"]
    selected = groups[:query_count]
    vectors = e5._encoder().encode([group.query for group in selected], role="query")
    text_by_id = {row["id"]: row["clean_text"] for row in real_sources}
    queue = []
    seen = set()
    for i, group in enumerate(selected):
        for method in ("bm25", "math_bm25", "e5", "symbolic"):
            hits = (
                e5.index.search(vectors[i], top_k)
                if method == "e5"
                else models[method].search(group.query, top_k)
            )
            for hit in hits:
                key = (group.group_id, hit.doc_id)
                if key in seen:
                    continue
                seen.add(key)
                queue.append(
                    {
                        "group_id": group.group_id,
                        "query": group.query,
                        "candidate_source_task_id": hit.doc_id,
                        "candidate_text": text_by_id[hit.doc_id],
                        "method": method,
                        "rank": hit.rank,
                        "score": hit.score,
                        "verification_method": "unverified_full_problem",
                        "review_status": "pending",
                        "review_note": "Formula-level match cannot establish full Olympiad task relevance",
                    }
                )
    return queue, {
        "real_train_corpus": len(corpus),
        "queries_sampled": len(selected),
        "queued_pairs": len(queue),
        "index_build_seconds": timings,
    }
