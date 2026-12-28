"""Read-only search service over verified, operator-built indices."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .config import PUBLIC_METHODS, Settings
from .indexing import LoadedIndex, load_corpus, load_index


class SearchService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.started = time.monotonic()
        self.docs, self.metadata, self.corpus_sha256 = load_corpus(settings)
        self.doc_lookup = {row.doc_id: row for row in self.docs}
        self.models: dict[str, object] = {}
        self.manifests: dict[str, dict] = {}
        self.load_seconds: dict[str, float] = {}
        self.unavailable: dict[str, str] = {}
        self.executor = ThreadPoolExecutor(
            max_workers=settings.values["security"]["max_inflight"],
            thread_name_prefix="mathrank-search",
        )
        for method in ("math_bm25", "symbolic", "e5"):
            if not settings.values["methods"][method]["enabled"]:
                self.unavailable[method] = "disabled_by_config"
                continue
            self._try_load(method)
        if settings.values["methods"]["hybrid"]["enabled"]:
            self._try_load_hybrid()
        else:
            self.unavailable["hybrid"] = "disabled_by_config"

    def _try_load(self, method: str) -> None:
        try:
            artifact = load_index(self.settings, method, self.docs, self.corpus_sha256)
            self.models[method] = artifact.model
            self.manifests[method] = artifact.manifest
            self.load_seconds[method] = artifact.load_seconds
        except Exception as exc:
            # Keep the process alive so /ready can report a broken index.
            self.unavailable[method] = type(exc).__name__

    def _try_load_hybrid(self) -> None:
        try:
            components: dict[str, LoadedIndex] = {}
            for name in ("math_bm25", "symbolic", "e5", "e5_c", "bm25_aux"):
                if name in self.models:
                    components[name] = LoadedIndex(
                        self.models[name], self.manifests[name], self.load_seconds[name]
                    )
                else:
                    components[name] = load_index(
                        self.settings, name, self.docs, self.corpus_sha256
                    )
            feature = load_index(self.settings, "hybrid", self.docs, self.corpus_sha256)
            from catboost import CatBoostRanker

            from src.features.ranking_features import ALL_FEATURES
            from src.retrieval.hybrid import HybridRetriever, TwoStageRetriever

            ranker = CatBoostRanker()
            ranker.load_model(
                str(
                    self.settings.path(
                        self.settings.values["methods"]["hybrid"]["ranker_path"]
                    )
                )
            )
            conf = self.settings.values["methods"]["hybrid"]
            sources = {
                "math_bm25": components["math_bm25"].model,
                "e5_c": components["e5_c"].model,
                "symbolic": components["symbolic"].model,
            }
            hybrid = HybridRetriever(
                sources,
                source_k=conf["source_k"],
                budget=conf["candidate_budget"],
                rrf_k=conf["rrf_k"],
            )
            model = TwoStageRetriever(
                hybrid,
                {
                    "bm25": components["bm25_aux"].model,
                    "frozen_e5": components["e5"].model,
                },
                ranker,
                ALL_FEATURES,
                proof_priority=conf["proof_priority"],
            )
            model.extractor = feature.model
            model.texts = {row.doc_id: row.text for row in self.docs}
            self.models["hybrid"] = model
            self.manifests["hybrid"] = feature.manifest
            self.load_seconds["hybrid"] = feature.load_seconds + sum(
                item.load_seconds
                for name, item in components.items()
                if name not in self.models
            )
        except Exception as exc:
            self.unavailable["hybrid"] = type(exc).__name__

    @property
    def ready(self) -> bool:
        return "math_bm25" in self.models

    def available_models(self) -> list[dict]:
        return [
            {
                "method": method,
                "available": method in self.models,
                "default": method == self.settings.default_method,
                "reason": None
                if method in self.models
                else self.unavailable.get(method, "unavailable"),
                "index_version": self.manifests[method]["version"]
                if method in self.models
                else None,
            }
            for method in PUBLIC_METHODS
        ]

    def version_info(self) -> dict:
        return {
            "application": self.settings.values["application"]["version"],
            "corpus_sha256": self.corpus_sha256,
            "models": {
                name: {
                    "index_version": manifest["version"],
                    "index_sha256": next(iter(manifest["files_sha256"].values())),
                    "model_revision": manifest["spec"].get("model", {}).get("revision"),
                    "model_sha256": manifest["spec"]
                    .get("model", {})
                    .get("weights_sha256"),
                    "ranker_sha256": manifest["spec"].get("ranker_sha256"),
                    "component_versions": manifest["spec"].get("components"),
                    "load_seconds": self.load_seconds[name],
                    "build_seconds": manifest["build_seconds"],
                }
                for name, manifest in self.manifests.items()
            },
        }

    def search(self, query: str, method: str, top_k: int) -> dict:
        if method not in PUBLIC_METHODS:
            raise ValueError("Unknown search method")
        if method not in self.models:
            raise RuntimeError("Selected index is unavailable")
        start = time.perf_counter_ns()
        hits = self.models[method].search(query, top_k)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        return {
            "method": method,
            "duration_ms": elapsed_ms,
            "score_note": "Retrieval ranking score; not a probability of equivalence.",
            "results": [
                {
                    "document_id": hit.doc_id,
                    "text": self.doc_lookup[hit.doc_id].text,
                    "source": self.metadata[hit.doc_id]["source"],
                    "license": self.metadata[hit.doc_id]["license"],
                    "rank": hit.rank,
                    "score": hit.score,
                    "method": method,
                }
                for hit in hits
            ],
        }

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
