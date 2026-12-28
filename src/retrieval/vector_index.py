"""Exact cosine search with FAISS IndexFlatIP or a NumPy fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import SearchHit, rank_scores


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Expected a finite two-dimensional array")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Zero vectors cannot be indexed")
    return np.ascontiguousarray(values / lengths)


class VectorIndex:
    def __init__(self, backend: str = "auto"):
        if backend not in {"auto", "faiss", "numpy"}:
            raise ValueError("backend must be auto, faiss, or numpy")
        self.requested_backend = backend
        self.backend = "numpy"
        self.ids: list[str] = []
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self._faiss = None

    def fit(
        self, ids: list[str], vectors: np.ndarray, already_normalized: bool = False
    ) -> "VectorIndex":
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Index requires unique nonempty document IDs")
        if already_normalized:
            matrix = np.ascontiguousarray(vectors, dtype=np.float32)
            if (
                matrix.ndim != 2
                or not np.all(np.isfinite(matrix))
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)
            ):
                raise ValueError("Stored vectors are not unit normalized")
        else:
            matrix = l2_normalize(vectors)
        if matrix.shape[0] != len(ids):
            raise ValueError("IDs and vectors differ in length")
        self.ids = list(ids)
        self.vectors = matrix
        self._faiss = None
        if self.requested_backend in {"auto", "faiss"}:
            try:
                import faiss
            except ImportError:
                if self.requested_backend == "faiss":
                    raise RuntimeError(
                        "FAISS is unavailable; choose backend=numpy or auto"
                    ) from None
            else:
                self._faiss = faiss.IndexFlatIP(matrix.shape[1])
                self._faiss.add(matrix)
                self.backend = "faiss"
                return self
        self.backend = "numpy"
        return self

    def scores_numpy(self, vector: np.ndarray) -> np.ndarray:
        if not self.ids:
            raise RuntimeError("Call fit before search")
        query = l2_normalize(vector)
        if query.shape != (1, self.vectors.shape[1]):
            raise ValueError("Wrong query dimension")
        return self.vectors @ query[0]

    def search(self, vector: np.ndarray, top_k: int) -> list[SearchHit]:
        if not self.ids:
            raise RuntimeError("Call fit before search")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query = l2_normalize(vector)
        if query.shape != (1, self.vectors.shape[1]):
            raise ValueError("Wrong query dimension")
        if self.backend == "faiss":
            # Exact flat top-K. Expand only if a tie crosses the cutoff, then
            # apply the same deterministic document-ID tie break as NumPy.
            k = min(top_k, len(self.ids))
            fetch = min(len(self.ids), max(k + 1, 16))
            while True:
                scores, positions = self._faiss.search(query, fetch)
                if fetch == len(self.ids) or float(scores[0, fetch - 1]) < float(
                    scores[0, k - 1]
                ):
                    break
                fetch = min(len(self.ids), fetch * 2)
            selected = sorted(
                zip(scores[0], positions[0]),
                key=lambda item: (-float(item[0]), self.ids[int(item[1])]),
            )[:k]
            return [
                SearchHit(self.ids[int(position)], rank, float(score))
                for rank, (score, position) in enumerate(selected, 1)
            ]
        else:
            ordered_scores = self.vectors @ query[0]
        return rank_scores(ordered_scores, self.ids, top_k)

    def search_many(
        self, vectors: np.ndarray, top_k: int, block_size: int = 64
    ) -> list[list[SearchHit]]:
        """Exact bounded-memory search for a query batch, never Q×D at once."""
        if not self.ids:
            raise RuntimeError("Call fit before search")
        if top_k < 1 or block_size < 1:
            raise ValueError("top_k and block_size must be positive")
        queries = l2_normalize(vectors)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Wrong query dimension")
        k = min(top_k, len(self.ids))
        output: list[list[SearchHit]] = []
        for start in range(0, len(queries), block_size):
            block = queries[start : start + block_size]
            if self.backend == "faiss":
                fetch = min(len(self.ids), max(k + 1, 16))
                scores, positions = self._faiss.search(block, fetch)
                for i in range(len(block)):
                    if (
                        fetch < len(self.ids)
                        and scores[i, fetch - 1] == scores[i, k - 1]
                    ):
                        output.append(self.search(block[i], k))
                        continue
                    selected = sorted(
                        zip(scores[i, :k], positions[i, :k]),
                        key=lambda item: (-float(item[0]), self.ids[int(item[1])]),
                    )
                    output.append(
                        [
                            SearchHit(self.ids[int(position)], rank, float(score))
                            for rank, (score, position) in enumerate(selected, 1)
                        ]
                    )
            else:
                score_block = block @ self.vectors.T
                output.extend(rank_scores(row, self.ids, k) for row in score_block)
        return output

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                ids=np.asarray(self.ids),
                vectors=self.vectors,
                backend=np.asarray(self.requested_backend),
            )

    @classmethod
    def load(cls, path: str | Path, backend: str | None = None) -> "VectorIndex":
        with np.load(path, allow_pickle=False) as data:
            requested = backend or str(data["backend"])
            ids = data["ids"].tolist()
            vectors = data["vectors"]
        return cls(requested).fit(ids, vectors, already_normalized=True)
