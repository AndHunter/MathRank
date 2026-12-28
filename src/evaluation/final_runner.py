"""Resumable, label-blind retrieval for the frozen final benchmark.

This module deliberately never opens qrels. The analysis module is separate.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

from src.features.ranking_features import (
    ALL_FEATURES,
    ALL_RETRIEVAL_TEXT_FEATURES,
    BASE_FEATURES,
    RankingFeatureExtractor,
)
from src.models.encoder import EncoderSpec, FrozenEncoder
from src.ranking.symbolic_confidence import whole_task_proven
from src.retrieval.base import Document, SearchHit
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.fusion import Candidate, fuse
from src.retrieval.symbolic import SymbolicRetriever
from src.retrieval.tfidf import TfidfWordRetriever
from src.retrieval.vector_index import VectorIndex

ROOT = Path(__file__).resolve().parents[2]
SPARSE_SYSTEMS = (
    "tfidf_word",
    "bm25",
    "math_bm25_raw",
    "math_bm25_notation",
    "math_bm25_variables",
    "symbolic",
)
DENSE_SYSTEMS = ("frozen_e5", "e5_a", "e5_b", "e5_c")
RANKER_SYSTEMS = ("ranker_text", "ranker_all_retrieval", "ranker_math", "full_hybrid")


def opaque_id(identifier: str) -> str:
    """Hide official ID syntax from retrieval and all deterministic tie breaks."""
    return hashlib.sha256(("MathRank-stage9|" + identifier).encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def load_config() -> dict:
    return yaml.safe_load(
        (ROOT / "configs/final_benchmark.yaml").read_text(encoding="utf-8")
    )


def load_texts(path: Path, id_field: str = "_id") -> list[Document]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            rows.append(Document(str(item[id_field]), str(item["text"])))
    if len({row.doc_id for row in rows}) != len(rows) or any(
        not row.text for row in rows
    ):
        raise ValueError(f"Invalid IDs or text in {path}")
    return rows


def load_official_texts(config: dict) -> tuple[list[Document], list[Document]]:
    benchmark = config["benchmark"]
    corpus = load_texts(ROOT / benchmark["corpus"])
    queries = load_texts(ROOT / benchmark["queries"])
    if (
        len(corpus) != benchmark["expected_documents"]
        or len(queries) != benchmark["expected_queries"]
    ):
        raise ValueError("Official corpus/query count mismatch")
    return corpus, queries


def _ranked_records(
    queries: Sequence[Document],
    hit_lists: Sequence[Sequence[SearchHit]],
    latencies: Sequence[float],
    encode_ms: Sequence[float] | None = None,
    search_ms: Sequence[float] | None = None,
) -> pd.DataFrame:
    if not (len(queries) == len(hit_lists) == len(latencies)):
        raise ValueError("Ranking chunk length mismatch")
    records = []
    for i, (query, hits) in enumerate(zip(queries, hit_lists)):
        ids = [hit.doc_id for hit in hits]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate ranking document ID")
        records.append(
            {
                "query_id": query.doc_id,
                "doc_ids": ids,
                "scores": [float(hit.score) for hit in hits],
                "latency_ms": float(latencies[i]),
                "encode_ms": float(encode_ms[i]) if encode_ms is not None else 0.0,
                "search_ms": float(search_ms[i]) if search_ms is not None else 0.0,
            }
        )
    return pd.DataFrame(records)


class RankingStore:
    def __init__(
        self,
        base: Path,
        model_id: str,
        query_ids: list[str],
        chunk_size: int,
        fingerprint: str,
    ):
        self.folder = base / "rankings" / model_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.query_ids = query_ids
        self.chunk_size = chunk_size
        self.fingerprint = fingerprint
        self.manifest_path = self.folder / "manifest.json"
        self.manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else {
                "model_id": model_id,
                "fingerprint": fingerprint,
                "chunks": {},
                "query_count": len(query_ids),
                "chunk_size": chunk_size,
            }
        )
        if (
            self.manifest["fingerprint"] != fingerprint
            or self.manifest["query_count"] != len(query_ids)
            or self.manifest["chunk_size"] != chunk_size
        ):
            raise ValueError(f"Ranking manifest mismatch for {model_id}")

    def spans(self):
        for start in range(0, len(self.query_ids), self.chunk_size):
            yield start, min(start + self.chunk_size, len(self.query_ids))

    def _file(self, start: int) -> Path:
        return self.folder / f"chunk_{start:05d}.parquet"

    def complete(self, start: int, end: int) -> bool:
        file = self._file(start)
        meta = self.manifest["chunks"].get(str(start))
        if not file.exists():
            return False
        frame = pd.read_parquet(file, columns=["query_id"])
        if frame.query_id.tolist() != self.query_ids[start:end]:
            raise ValueError(f"Ranking chunk query IDs mismatch: {file}")
        digest = sha256(file)
        if meta is not None and meta["sha256"] != digest:
            raise ValueError(f"Ranking chunk checksum mismatch: {file}")
        if meta is None:
            self.manifest["chunks"][str(start)] = {
                "sha256": digest,
                "rows": end - start,
            }
            atomic_json(self.manifest_path, self.manifest)
        return True

    def write(self, start: int, end: int, frame: pd.DataFrame) -> None:
        if frame.query_id.tolist() != self.query_ids[start:end]:
            raise ValueError("Ranking rows are out of order")
        file = self._file(start)
        temporary = file.with_suffix(".parquet.tmp")
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, file)
        self.manifest["chunks"][str(start)] = {
            "sha256": sha256(file),
            "rows": len(frame),
        }
        atomic_json(self.manifest_path, self.manifest)

    def read(self, start: int, end: int) -> pd.DataFrame:
        if not self.complete(start, end):
            raise FileNotFoundError(self._file(start))
        return pd.read_parquet(self._file(start))

    def all_complete(self) -> bool:
        return all(self.complete(start, end) for start, end in self.spans())


def frame_hits(frame: pd.DataFrame) -> dict[str, list[SearchHit]]:
    result = {}
    for row in frame.itertuples():
        result[row.query_id] = [
            SearchHit(str(doc_id), rank, float(score))
            for rank, (doc_id, score) in enumerate(zip(row.doc_ids, row.scores), 1)
        ]
    return result


def filter_self(
    hits: Sequence[SearchHit], query_id: str, top_k: int
) -> list[SearchHit]:
    selected = [hit for hit in hits if hit.doc_id != query_id][:top_k]
    return [
        SearchHit(hit.doc_id, rank, hit.score) for rank, hit in enumerate(selected, 1)
    ]


def _sparse_model(name: str, config: dict):
    settings = config["retrieval"]
    if name == "tfidf_word":
        return TfidfWordRetriever(tuple(settings["word_ngram_range"]))
    if name == "bm25":
        return BM25Retriever(settings["bm25_k1"], settings["bm25_b"])
    if name.startswith("math_bm25"):
        return MathAwareBM25Retriever(
            settings["bm25_k1"],
            settings["bm25_b"],
            normalize_notation=name != "math_bm25_raw",
            canonicalize_variables=name == "math_bm25_variables",
        )
    if name == "symbolic":
        return SymbolicRetriever(settings["symbolic_candidate_limit"])
    raise ValueError(name)


def _memory() -> tuple[float, float | None]:
    rss_mb = psutil.Process().memory_info().rss / 2**20
    vram = None
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        measure = getattr(torch.xpu, "max_memory_allocated", None)
        if measure is not None:
            try:
                vram = float(measure()) / 2**20
            except RuntimeError:
                pass
    elif torch.cuda.is_available():
        vram = float(torch.cuda.max_memory_allocated()) / 2**20
    return rss_mb, vram


def _summary(
    store: RankingStore,
    base: Path,
    *,
    build_seconds: float,
    index_bytes: int,
    peak_rss_mb: float,
    peak_vram_mb: float | None,
    batch_throughput_qps: float | None = None,
) -> dict:
    latencies, encode, search = [], [], []
    for start, end in store.spans():
        frame = store.read(start, end)
        latencies.extend(frame.latency_ms.tolist())
        encode.extend(frame.encode_ms.tolist())
        search.extend(frame.search_ms.tolist())
    value = {
        "model_id": store.manifest["model_id"],
        "queries": len(latencies),
        "build_seconds": float(build_seconds),
        "index_bytes": int(index_bytes),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "sequential_throughput_qps": 1000.0 * len(latencies) / sum(latencies),
        "encode_p50_ms": float(np.percentile(encode, 50)),
        "search_p50_ms": float(np.percentile(search, 50)),
        "peak_rss_mb": float(peak_rss_mb),
        "peak_vram_mb": peak_vram_mb,
        "batch_throughput_qps": batch_throughput_qps,
        "ranking_manifest_sha256": sha256(store.manifest_path),
    }
    atomic_json(base / "summaries" / f"{value['model_id']}.json", value)
    return value


class FinalRunner:
    def __init__(
        self,
        config: dict,
        corpus: list[Document],
        queries: list[Document],
        base: Path,
        fingerprint: str,
    ):
        self.config = config
        self.corpus = corpus
        self.model_corpus = [
            Document(opaque_id(doc.doc_id), doc.text) for doc in corpus
        ]
        self.opaque_to_raw = {opaque_id(doc.doc_id): doc.doc_id for doc in corpus}
        if len(self.opaque_to_raw) != len(corpus):
            raise ValueError("Opaque ID collision or duplicate corpus ID")
        self.tie_keys = {doc.doc_id: opaque_id(doc.doc_id) for doc in corpus}
        self.queries = queries
        self.base = base
        self.base.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.query_ids = [row.doc_id for row in queries]
        self.corpus_ids = [row.doc_id for row in corpus]
        self.chunk_size = int(config["retrieval"]["query_chunk_size"])

    def store(self, model_id: str) -> RankingStore:
        return RankingStore(
            self.base, model_id, self.query_ids, self.chunk_size, self.fingerprint
        )

    def _index_meta(self, name: str) -> Path:
        return self.base / "indexes" / f"{name}.json"

    def run_sparse(self, name: str) -> dict:
        if name not in SPARSE_SYSTEMS:
            raise ValueError(name)
        store = self.store(name)
        summary_path = self.base / "summaries" / f"{name}.json"
        if summary_path.exists() and store.all_complete():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        index_path = self.base / "indexes" / f"{name}.joblib"
        meta_path = self._index_meta(name)
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else None
        )
        model = _sparse_model(name, self.config)
        if meta is not None and index_path.exists():
            if (
                meta["fingerprint"] != self.fingerprint
                or sha256(index_path) != meta["sha256"]
            ):
                raise ValueError(f"Sparse index changed: {name}")
            model = type(model).load(index_path)
            build_seconds = meta["build_seconds"]
        else:
            start = time.perf_counter()
            model.fit(self.model_corpus)
            build_seconds = time.perf_counter() - start
            index_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = index_path.with_suffix(".joblib.tmp")
            model.save(temporary)
            os.replace(temporary, index_path)
            atomic_json(
                meta_path,
                {
                    "fingerprint": self.fingerprint,
                    "sha256": sha256(index_path),
                    "build_seconds": build_seconds,
                    "index_bytes": index_path.stat().st_size,
                },
            )
        for query in self.queries[: min(5, len(self.queries))]:
            model.search(query.text, self.config["retrieval"]["top_k"])
        max_rss, _ = _memory()
        for start, end in store.spans():
            if store.complete(start, end):
                continue
            hit_lists, latencies = [], []
            for query in self.queries[start:end]:
                t0 = time.perf_counter_ns()
                top_k = self.config["retrieval"]["top_k"]
                opaque_hits = filter_self(
                    model.search(query.text, top_k + 1), opaque_id(query.doc_id), top_k
                )
                hit_lists.append(
                    [
                        SearchHit(self.opaque_to_raw[hit.doc_id], hit.rank, hit.score)
                        for hit in opaque_hits
                    ]
                )
                latencies.append((time.perf_counter_ns() - t0) / 1e6)
            store.write(
                start,
                end,
                _ranked_records(self.queries[start:end], hit_lists, latencies),
            )
            rss, _ = _memory()
            max_rss = max(max_rss, rss)
            print(f"{name}: {end}/{len(self.queries)}", flush=True)
        del model
        gc.collect()
        return _summary(
            store,
            self.base,
            build_seconds=build_seconds,
            index_bytes=index_path.stat().st_size,
            peak_rss_mb=max_rss,
            peak_vram_mb=None,
        )

    def _encoder_spec(self, name: str) -> EncoderSpec:
        settings = self.config["dense"]
        base = dict(
            model_id=settings["model_id"],
            revision=settings["revision"],
            family=settings["family"],
            max_length=settings["max_length"],
            batch_size=settings["batch_size"],
            device=settings["device"],
        )
        if name == "frozen_e5":
            return EncoderSpec(**base)
        if name not in DENSE_SYSTEMS:
            raise ValueError(name)
        checkpoint = ROOT / settings["checkpoints"][name]
        train_manifest = json.loads(
            (ROOT / "reports/finetuning_manifest.json").read_text(encoding="utf-8")
        )
        stage7_name = {"e5_a": "A_random", "e5_b": "B_hard", "e5_c": "C_mixed"}[name]
        expected = next(
            row["weights_sha256"]
            for row in train_manifest["models"]
            if row["model_id"] == stage7_name
        )
        if sha256(checkpoint / "model.safetensors") != expected:
            raise ValueError(f"Checkpoint changed: {name}")
        return EncoderSpec(**base, local_path=str(checkpoint), artifact_sha256=expected)

    def _document_vectors(
        self, name: str, encoder: FrozenEncoder
    ) -> tuple[Path, float]:
        folder = self.base / "embeddings" / name
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "documents.npy"
        meta_path = folder / "documents.json"
        if output.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta["fingerprint"] != self.fingerprint
                or sha256(output) != meta["sha256"]
            ):
                raise ValueError(f"Document vector cache changed: {name}")
            vectors = np.load(output, mmap_mode="r", allow_pickle=False)
            if vectors.shape[0] != len(self.corpus):
                raise ValueError("Document vector count mismatch")
            return output, meta["encode_seconds"]
        state_path = folder / "chunks.json"
        state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {"fingerprint": self.fingerprint, "chunks": {}, "encode_seconds": 0.0}
        )
        if state["fingerprint"] != self.fingerprint:
            raise ValueError("Document embedding chunk fingerprint mismatch")
        chunk_size = int(self.config["retrieval"]["dense_document_chunk_size"])
        for start in range(0, len(self.corpus), chunk_size):
            end = min(start + chunk_size, len(self.corpus))
            file = folder / f"document_chunk_{start:06d}.npy"
            item = state["chunks"].get(str(start))
            if file.exists():
                vectors = np.load(file, mmap_mode="r", allow_pickle=False)
                if (
                    vectors.shape[0] != end - start
                    or item is not None
                    and sha256(file) != item["sha256"]
                ):
                    raise ValueError(f"Corrupt embedding chunk: {file}")
                if item is None:
                    state["chunks"][str(start)] = {
                        "sha256": sha256(file),
                        "rows": end - start,
                    }
                    atomic_json(state_path, state)
                continue
            t0 = time.perf_counter()
            vectors = encoder.encode(
                [row.text for row in self.corpus[start:end]], role="document"
            )
            state["encode_seconds"] += time.perf_counter() - t0
            temporary = file.with_suffix(".npy.tmp")
            with temporary.open("wb") as stream:
                np.save(stream, vectors, allow_pickle=False)
            os.replace(temporary, file)
            state["chunks"][str(start)] = {"sha256": sha256(file), "rows": end - start}
            atomic_json(state_path, state)
            print(f"{name} document embeddings: {end}/{len(self.corpus)}", flush=True)
        first = np.load(
            folder / "document_chunk_000000.npy", mmap_mode="r", allow_pickle=False
        )
        temporary = output.with_suffix(".npy.tmp")
        combined = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=(len(self.corpus), first.shape[1]),
        )
        for start in range(0, len(self.corpus), chunk_size):
            chunk = np.load(
                folder / f"document_chunk_{start:06d}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            combined[start : start + len(chunk)] = chunk
        combined.flush()
        del combined
        os.replace(temporary, output)
        atomic_json(
            meta_path,
            {
                "fingerprint": self.fingerprint,
                "sha256": sha256(output),
                "encode_seconds": state["encode_seconds"],
                "rows": len(self.corpus),
            },
        )
        return output, state["encode_seconds"]

    def run_dense(self, name: str) -> dict:
        if name not in DENSE_SYSTEMS:
            raise ValueError(name)
        store = self.store(name)
        summary_path = self.base / "summaries" / f"{name}.json"
        if summary_path.exists() and store.all_complete():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        spec = self._encoder_spec(name)
        encoder = FrozenEncoder(spec, ROOT / self.config["dense"]["model_cache"])
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.reset_peak_memory_stats()
        elif torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        encoder.load()
        load_seconds = time.perf_counter() - start
        vectors_path, document_encode_seconds = self._document_vectors(name, encoder)
        start = time.perf_counter()
        vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
        index = VectorIndex(self.config["retrieval"]["backend"]).fit(
            [doc.doc_id for doc in self.model_corpus], vectors, already_normalized=True
        )
        vector_index_seconds = time.perf_counter() - start
        del vectors
        for query in self.queries[: min(5, len(self.queries))]:
            index.search(
                encoder.encode([query.text], role="query")[0],
                self.config["retrieval"]["top_k"],
            )
        max_rss, max_vram = _memory()
        query_cache = self.base / "embeddings" / name / "queries"
        query_cache.mkdir(parents=True, exist_ok=True)
        for start, end in store.spans():
            if store.complete(start, end):
                continue
            hit_lists, latencies, encode_ms, search_ms, query_vectors = (
                [],
                [],
                [],
                [],
                [],
            )
            for query in self.queries[start:end]:
                t0 = time.perf_counter_ns()
                vector = encoder.encode([query.text], role="query")[0]
                t1 = time.perf_counter_ns()
                top_k = self.config["retrieval"]["top_k"]
                opaque_hits = filter_self(
                    index.search(vector, top_k + 1), opaque_id(query.doc_id), top_k
                )
                hits = [
                    SearchHit(self.opaque_to_raw[hit.doc_id], hit.rank, hit.score)
                    for hit in opaque_hits
                ]
                t2 = time.perf_counter_ns()
                query_vectors.append(vector)
                hit_lists.append(hits)
                latencies.append((t2 - t0) / 1e6)
                encode_ms.append((t1 - t0) / 1e6)
                search_ms.append((t2 - t1) / 1e6)
            file = query_cache / f"chunk_{start:05d}.npy"
            temporary = file.with_suffix(".npy.tmp")
            with temporary.open("wb") as stream:
                np.save(
                    stream,
                    np.asarray(query_vectors, dtype=np.float32),
                    allow_pickle=False,
                )
            os.replace(temporary, file)
            store.write(
                start,
                end,
                _ranked_records(
                    self.queries[start:end], hit_lists, latencies, encode_ms, search_ms
                ),
            )
            rss, vram = _memory()
            max_rss = max(max_rss, rss)
            max_vram = max((x for x in (max_vram, vram) if x is not None), default=None)
            print(f"{name}: {end}/{len(self.queries)}", flush=True)
        batch_count = min(512, len(self.queries))
        t0 = time.perf_counter()
        batched_vectors = encoder.encode(
            [row.text for row in self.queries[:batch_count]], role="query"
        )
        batched_hits = index.search_many(
            batched_vectors,
            self.config["retrieval"]["top_k"] + 1,
            self.config["retrieval"]["dense_search_block_size"],
        )
        batched_hits = [
            [
                SearchHit(self.opaque_to_raw[hit.doc_id], hit.rank, hit.score)
                for hit in filter_self(
                    hits, opaque_id(query.doc_id), self.config["retrieval"]["top_k"]
                )
            ]
            for hits, query in zip(batched_hits, self.queries[:batch_count])
        ]
        batch_seconds = time.perf_counter() - t0
        expected = []
        for start, end in store.spans():
            if start >= batch_count:
                break
            frame = store.read(start, end)
            expected.extend(list(frame.doc_ids)[: max(0, batch_count - start)])
        batch_rank_mismatches = sum(
            [hit.doc_id for hit in actual] != list(gold)
            for actual, gold in zip(batched_hits, expected)
        )
        batch_qps = batch_count / batch_seconds
        result = _summary(
            store,
            self.base,
            build_seconds=load_seconds + document_encode_seconds + vector_index_seconds,
            index_bytes=vectors_path.stat().st_size,
            peak_rss_mb=max_rss,
            peak_vram_mb=max_vram,
            batch_throughput_qps=batch_qps,
        )
        result.update(
            model_load_seconds=load_seconds,
            document_encode_seconds=document_encode_seconds,
            vector_index_seconds=vector_index_seconds,
            batch_throughput_sample_queries=batch_count,
            batch_sequential_rank_mismatches=batch_rank_mismatches,
        )
        atomic_json(summary_path, result)
        del encoder, index
        gc.collect()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def run_fusion(self) -> dict:
        name = "rrf_all"
        store = self.store(name)
        pool_store = self.store("fixed_candidates")
        summary_path = self.base / "summaries" / f"{name}.json"
        if summary_path.exists() and store.all_complete() and pool_store.all_complete():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        names = self.config["hybrid"]["sources"]
        sources = {source: self.store(source) for source in names}
        max_rss, _ = _memory()
        for start, end in store.spans():
            if store.complete(start, end) and pool_store.complete(start, end):
                continue
            source_frames = {
                source: source_store.read(start, end)
                for source, source_store in sources.items()
            }
            data = {
                source: frame_hits(frame) for source, frame in source_frames.items()
            }
            latencies = {
                source: dict(zip(frame.query_id, frame.latency_ms))
                for source, frame in source_frames.items()
            }
            rankings, elapsed, pool_rows = [], [], []
            for query in self.queries[start:end]:
                results = {source: data[source][query.doc_id] for source in names}
                t0 = time.perf_counter_ns()
                candidates = fuse(
                    results,
                    rrf_k=self.config["hybrid"]["rrf_k"],
                    budget=self.config["hybrid"]["candidate_budget"],
                    tie_key=self.tie_keys.__getitem__,
                )
                fusion_ms = (time.perf_counter_ns() - t0) / 1e6
                rankings.append(
                    [
                        SearchHit(item.doc_id, rank, item.rrf_score)
                        for rank, item in enumerate(
                            candidates[: self.config["retrieval"]["top_k"]], 1
                        )
                    ]
                )
                elapsed.append(
                    sum(float(latencies[source][query.doc_id]) for source in names)
                    + fusion_ms
                )
                pool_rows.append(
                    {
                        "query_id": query.doc_id,
                        "candidates_json": json.dumps(
                            [asdict(item) for item in candidates],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
            pool_store.write(start, end, pd.DataFrame(pool_rows))
            store.write(
                start, end, _ranked_records(self.queries[start:end], rankings, elapsed)
            )
            rss, _ = _memory()
            max_rss = max(max_rss, rss)
            print(f"rrf_all: {end}/{len(self.queries)}", flush=True)
        dense_summary = json.loads(
            (self.base / "summaries/e5_c.json").read_text(encoding="utf-8")
        )
        return _summary(
            store,
            self.base,
            build_seconds=0.0,
            index_bytes=0,
            peak_rss_mb=max_rss,
            peak_vram_mb=dense_summary.get("peak_vram_mb"),
        )

    def _ranker_models(self):
        from catboost import CatBoostRanker

        training = json.loads(
            (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
        )
        chosen = {
            row["variant"]: row
            for row in training["models"]
            if row["loss"] == self.config["hybrid"]["ranker_loss"]
        }
        names = {
            "ranker_text": ("text_retrieval", BASE_FEATURES),
            "ranker_all_retrieval": (
                "all_retrieval_no_pair_math",
                ALL_RETRIEVAL_TEXT_FEATURES,
            ),
            "ranker_math": ("with_math", ALL_FEATURES),
        }
        output = {}
        for name, (variant, features) in names.items():
            item = chosen[variant]
            path = ROOT / self.config["hybrid"][name]
            if sha256(path) != item["model_sha256"]:
                raise ValueError(f"Ranker changed: {name}")
            model = CatBoostRanker()
            model.load_model(str(path))
            output[name] = (model, features, path.stat().st_size)
        return output

    def run_rankers(self) -> dict[str, dict]:
        stores = {name: self.store(name) for name in RANKER_SYSTEMS}
        summary_paths = {
            name: self.base / "summaries" / f"{name}.json" for name in RANKER_SYSTEMS
        }
        if all(
            summary_paths[name].exists() and stores[name].all_complete()
            for name in RANKER_SYSTEMS
        ):
            return {
                name: json.loads(summary_paths[name].read_text(encoding="utf-8"))
                for name in RANKER_SYSTEMS
            }
        source_names = ("bm25", "math_bm25_notation", "e5_c", "frozen_e5", "symbolic")
        source_stores = {name: self.store(name) for name in source_names}
        pool_store = self.store("fixed_candidates")
        if not pool_store.all_complete():
            raise ValueError("Fixed candidate pool is incomplete")
        models = self._ranker_models()
        start = time.perf_counter()
        # Parse each document once. The eager and lazy paths return identical
        # features, while cross-query candidate reuse makes eager parsing much
        # faster on the full official corpus.
        extractor = RankingFeatureExtractor(self.corpus, lazy_math=False)
        feature_build_seconds = time.perf_counter() - start
        feature_index_bytes = sum(
            array.nbytes
            for matrix in (extractor.word_matrix, extractor.char_matrix)
            for array in (matrix.data, matrix.indices, matrix.indptr)
        )
        texts = {doc.doc_id: doc.text for doc in self.corpus}
        max_rss, _ = _memory()
        feature_folder = self.base / "features"
        feature_folder.mkdir(parents=True, exist_ok=True)
        top_k = self.config["retrieval"]["top_k"]
        for start, end in pool_store.spans():
            if all(store.complete(start, end) for store in stores.values()):
                continue
            source_frames = {
                name: source_stores[name].read(start, end) for name in source_names
            }
            source_hits = {
                name: frame_hits(frame) for name, frame in source_frames.items()
            }
            source_times = {
                name: dict(zip(frame.query_id, frame.latency_ms))
                for name, frame in source_frames.items()
            }
            pool_frame = pool_store.read(start, end)
            pools = {
                row.query_id: [
                    Candidate(**item) for item in json.loads(row.candidates_json)
                ]
                for row in pool_frame.itertuples()
            }
            feature_path = feature_folder / f"chunk_{start:05d}.parquet"
            if feature_path.exists():
                feature_frame = pd.read_parquet(feature_path)
                if (
                    list(feature_frame.query_id.drop_duplicates())
                    != self.query_ids[start:end]
                ):
                    raise ValueError("Cached ranking feature query mismatch")
            else:
                feature_rows = []
                for query in self.queries[start:end]:
                    candidates = pools[query.doc_id]
                    results = {
                        name: source_hits[name][query.doc_id] for name in source_names
                    }
                    t0 = time.perf_counter_ns()
                    rows = extractor.extract(query.text, candidates, results)
                    feature_ms = (time.perf_counter_ns() - t0) / 1e6
                    for rank, (candidate, row) in enumerate(zip(candidates, rows), 1):
                        feature_rows.append(
                            {
                                "query_id": query.doc_id,
                                "document_id": candidate.doc_id,
                                "candidate_rank": rank,
                                "feature_ms_query": feature_ms,
                                **row,
                            }
                        )
                feature_frame = pd.DataFrame(feature_rows)
                temporary = feature_path.with_suffix(".parquet.tmp")
                feature_frame.to_parquet(temporary, index=False)
                os.replace(temporary, feature_path)
            output_hits = {name: [] for name in RANKER_SYSTEMS}
            output_latency = {name: [] for name in RANKER_SYSTEMS}
            output_features = {name: [] for name in RANKER_SYSTEMS}
            output_rerank = {name: [] for name in RANKER_SYSTEMS}
            for query in self.queries[start:end]:
                frame = feature_frame[feature_frame.query_id == query.doc_id]
                candidates = pools[query.doc_id]
                if frame.document_id.tolist() != [
                    candidate.doc_id for candidate in candidates
                ]:
                    raise ValueError("Feature rows differ from fixed candidate pool")
                retrieval_ms = sum(
                    float(source_times[name][query.doc_id]) for name in source_names
                )
                feature_ms = float(frame.feature_ms_query.iloc[0])
                for name, (model, features, _) in models.items():
                    t0 = time.perf_counter_ns()
                    scores = np.asarray(
                        model.predict(frame.loc[:, features]), dtype=float
                    )
                    rerank_ms = (time.perf_counter_ns() - t0) / 1e6
                    if len(scores) != len(frame) or not np.isfinite(scores).all():
                        raise ValueError("Invalid CatBoost scores")
                    order = sorted(
                        zip(frame.document_id, scores),
                        key=lambda item: (-float(item[1]), self.tie_keys[item[0]]),
                    )
                    hits = [
                        SearchHit(str(doc_id), rank, float(score))
                        for rank, (doc_id, score) in enumerate(order[:top_k], 1)
                    ]
                    output_hits[name].append(hits)
                    output_latency[name].append(retrieval_ms + feature_ms + rerank_ms)
                    output_features[name].append(feature_ms)
                    output_rerank[name].append(rerank_ms)
                    if name == "ranker_math":
                        priority = [
                            whole_task_proven(
                                query.text,
                                texts[doc_id],
                                equivalent=bool(row.equivalent_proven),
                                parser_coverage=row.parser_coverage,
                            )
                            for doc_id, row in zip(
                                frame.document_id, frame.itertuples()
                            )
                        ]
                        combined = sorted(
                            zip(frame.document_id, scores, priority),
                            key=lambda item: (
                                -bool(item[2]),
                                -float(item[1]),
                                self.tie_keys[item[0]],
                            ),
                        )
                        full_hits = [
                            SearchHit(str(doc_id), rank, float(score))
                            for rank, (doc_id, score, _) in enumerate(
                                combined[:top_k], 1
                            )
                        ]
                        output_hits["full_hybrid"].append(full_hits)
                        output_latency["full_hybrid"].append(
                            retrieval_ms + feature_ms + rerank_ms
                        )
                        output_features["full_hybrid"].append(feature_ms)
                        output_rerank["full_hybrid"].append(rerank_ms)
            for name in RANKER_SYSTEMS:
                if not stores[name].complete(start, end):
                    stores[name].write(
                        start,
                        end,
                        _ranked_records(
                            self.queries[start:end],
                            output_hits[name],
                            output_latency[name],
                            output_features[name],
                            output_rerank[name],
                        ),
                    )
            extractor._lazy_document_math.cache_clear()
            rss, _ = _memory()
            max_rss = max(max_rss, rss)
            print(f"rankers: {end}/{len(self.queries)}", flush=True)
        result = {}
        dense_vram = max(
            (
                json.loads(
                    (self.base / "summaries" / f"{name}.json").read_text(
                        encoding="utf-8"
                    )
                ).get("peak_vram_mb")
                or 0.0
                for name in ("e5_c", "frozen_e5")
            ),
            default=0.0,
        )
        for name in RANKER_SYSTEMS:
            model_bytes = (
                models["ranker_math"][2] if name == "full_hybrid" else models[name][2]
            )
            row = _summary(
                stores[name],
                self.base,
                build_seconds=feature_build_seconds,
                index_bytes=feature_index_bytes + model_bytes,
                peak_rss_mb=max_rss,
                peak_vram_mb=dense_vram,
            )
            row.update(
                feature_p50_ms=row.pop("encode_p50_ms"),
                rerank_p50_ms=row.pop("search_p50_ms"),
                model_bytes=model_bytes,
                latency_note="sum of sequential source timings plus measured feature/rerank time",
            )
            atomic_json(summary_paths[name], row)
            result[name] = row
        del extractor, models
        gc.collect()
        return result
