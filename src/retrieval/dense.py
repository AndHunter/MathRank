"""Frozen-encoder dense retrieval with revision-aware embedding caches."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from src.models.encoder import EncoderSpec, FrozenEncoder, normalize_math_text

from .base import BaseRetriever, Document, SearchHit
from .vector_index import VectorIndex


def corpus_sha256(corpus: Sequence[Document]) -> str:
    digest = hashlib.sha256()
    for row in corpus:
        digest.update(
            json.dumps(
                [row.doc_id, row.text], ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


class DenseRetriever(BaseRetriever):
    def __init__(
        self,
        spec: EncoderSpec,
        model_cache: str | Path,
        embedding_cache: str | Path,
        backend: str = "auto",
        normalize_math: bool = False,
    ):
        self.spec = spec
        self.model_cache = Path(model_cache)
        self.embedding_cache = Path(embedding_cache)
        self.backend = backend
        self.normalize_math = normalize_math
        self.encoder: FrozenEncoder | None = None
        self.index: VectorIndex | None = None
        self.corpus_hash = ""
        self.model_load_seconds = 0.0
        self.document_encode_seconds = 0.0
        self.index_build_seconds = 0.0
        self.cache_hit = False

    def _encoder(self) -> FrozenEncoder:
        if self.encoder is None:
            self.encoder = FrozenEncoder(self.spec, self.model_cache)
        return self.encoder

    def _prepare(self, text: str) -> str:
        return normalize_math_text(text) if self.normalize_math else text

    def _cache_key(self) -> str:
        parameters = {
            "spec": asdict(self.spec),
            "corpus_sha256": self.corpus_hash,
            "normalize_math": self.normalize_math,
            "device": self._encoder().device,
            "dtype": str(self._encoder().dtype),
            "attention_impl": self._encoder().attention_impl,
            "format_version": 3,
        }
        return hashlib.sha256(
            json.dumps(parameters, sort_keys=True).encode()
        ).hexdigest()

    def fit(self, corpus: Sequence[Document]) -> "DenseRetriever":
        if not corpus:
            raise ValueError("Corpus is empty")
        ids = [row.doc_id for row in corpus]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate document IDs")
        self.corpus_hash = corpus_sha256(corpus)
        start = time.perf_counter()
        self._encoder().load()
        self.model_load_seconds = time.perf_counter() - start
        self.embedding_cache.mkdir(parents=True, exist_ok=True)
        cache_path = self.embedding_cache / f"{self._cache_key()}.npz"
        self.cache_hit = cache_path.exists()
        if self.cache_hit:
            with np.load(cache_path, allow_pickle=False) as data:
                if data["ids"].tolist() != ids:
                    raise ValueError("Embedding cache ID mismatch")
                vectors = data["vectors"]
            self.document_encode_seconds = 0.0
        else:
            start = time.perf_counter()
            vectors = self._encoder().encode(
                [self._prepare(row.text) for row in corpus], role="document"
            )
            self.document_encode_seconds = time.perf_counter() - start
            with cache_path.open("wb") as stream:
                np.savez_compressed(stream, ids=np.asarray(ids), vectors=vectors)
        start = time.perf_counter()
        self.index = VectorIndex(self.backend).fit(ids, vectors)
        self.index_build_seconds = time.perf_counter() - start
        return self

    def search_with_timing(
        self, query: str, top_k: int = 10
    ) -> tuple[list[SearchHit], float, float, np.ndarray]:
        if self.index is None:
            raise RuntimeError("Call fit before search")
        start = time.perf_counter_ns()
        vector = self._encoder().encode([self._prepare(query)], role="query")[0]
        encode_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        hits = self.index.search(vector, top_k)
        search_ms = (time.perf_counter_ns() - start) / 1e6
        return hits, encode_ms, search_ms, vector

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        return self.search_with_timing(query, top_k)[0]

    def save(self, path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Call fit before save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "spec": asdict(self.spec),
            "model_cache": str(self.model_cache),
            "embedding_cache": str(self.embedding_cache),
            "backend": self.backend,
            "normalize_math": self.normalize_math,
            "corpus_hash": self.corpus_hash,
        }
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                ids=np.asarray(self.index.ids),
                vectors=self.index.vectors,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )

    @classmethod
    def load(cls, path: str | Path) -> "DenseRetriever":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            ids = data["ids"].tolist()
            vectors = data["vectors"]
        result = cls(
            EncoderSpec(**metadata["spec"]),
            metadata["model_cache"],
            metadata["embedding_cache"],
            metadata["backend"],
            metadata["normalize_math"],
        )
        result.corpus_hash = metadata["corpus_hash"]
        result.index = VectorIndex(result.backend).fit(
            ids, vectors, already_normalized=True
        )
        return result
