"""Fresh CPU-only end-to-end search timings on a frozen official query sample."""

from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import faiss  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from catboost import CatBoostRanker  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_runner import (  # noqa: E402
    filter_self,
    load_config,
    load_official_texts,
    opaque_id,
)
from src.features.ranking_features import (  # noqa: E402
    ALL_FEATURES,
    RankingFeatureExtractor,
)
from src.models.encoder import EncoderSpec, FrozenEncoder  # noqa: E402
from src.ranking.symbolic_confidence import whole_task_proven  # noqa: E402
from src.retrieval.base import SearchHit  # noqa: E402
from src.retrieval.fusion import fuse  # noqa: E402
from src.retrieval.vector_index import VectorIndex  # noqa: E402

OUT = ROOT / "article_followup/final_audit"
BASE = ROOT / "data/final_benchmark/official"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SearchSession:
    def __init__(self) -> None:
        self.config = load_config()
        self.corpus, self.queries = load_official_texts(self.config)
        self.query_by_id = {q.doc_id: q for q in self.queries}
        self.opaque_ids = [opaque_id(doc.doc_id) for doc in self.corpus]
        self.raw_by_opaque = dict(zip(self.opaque_ids, (d.doc_id for d in self.corpus)))
        self.text_by_raw = {doc.doc_id: doc.text for doc in self.corpus}
        if len(self.raw_by_opaque) != 117088 or len(self.query_by_id) != 15000:
            raise ValueError("Corpus/query count mismatch")
        frozen = json.loads(
            (ROOT / "reports/final_experiment_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        for relative in (
            "data/raw/mathnet_retrieve/easy/corpus.jsonl",
            "data/raw/mathnet_retrieve/easy/queries.jsonl",
        ):
            if sha(ROOT / relative) != frozen["raw_files_sha256"][relative]:
                raise ValueError(f"Raw source checksum mismatch: {relative}")
        self.sparse = {}
        for name in ("bm25", "math_bm25_notation", "math_bm25_variables", "symbolic"):
            path = BASE / "indexes" / f"{name}.joblib"
            meta = json.loads(
                (BASE / "indexes" / f"{name}.json").read_text(encoding="utf-8")
            )
            if sha(path) != meta["sha256"]:
                raise ValueError(f"Index checksum mismatch: {name}")
            model = joblib.load(path)
            if model.ids != self.opaque_ids:
                raise ValueError(f"Index corpus order mismatch: {name}")
            self.sparse[name] = model
        self.dense = {}
        for name in ("frozen_e5", "e5_a", "e5_c"):
            dense_config = self.config["dense"]
            spec = EncoderSpec(
                model_id=dense_config["model_id"],
                revision=dense_config["revision"],
                family="e5",
                max_length=512,
                batch_size=16,
                device="cpu",
                local_path=str(ROOT / dense_config["checkpoints"][name])
                if name != "frozen_e5"
                else "",
                artifact_sha256=frozen["model_weights_sha256"][name]
                if name != "frozen_e5"
                else "",
            )
            encoder = FrozenEncoder(spec, ROOT / dense_config["model_cache"])
            encoder.load()
            if encoder.device != "cpu":
                raise ValueError("Dense inference did not select CPU")
            folder = BASE / "embeddings" / name
            vector_path = folder / "documents.npy"
            meta = json.loads((folder / "documents.json").read_text(encoding="utf-8"))
            if sha(vector_path) != meta["sha256"] or meta["rows"] != 117088:
                raise ValueError(f"Document vectors changed: {name}")
            vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
            index = VectorIndex("faiss").fit(
                self.opaque_ids, vectors, already_normalized=True
            )
            if index.backend != "faiss":
                raise ValueError("Expected exact CPU FAISS")
            self.dense[name] = (encoder, index)
        self.extractor = RankingFeatureExtractor(self.corpus, lazy_math=False)
        model_path = ROOT / self.config["hybrid"]["ranker_math"]
        model_hash = next(
            row["model_sha256"]
            for row in json.loads(
                (ROOT / "reports/ranking_train_manifest.json").read_text(
                    encoding="utf-8"
                )
            )["models"]
            if row["variant"] == "with_math" and row["loss"] == "PairLogit"
        )
        if sha(model_path) != model_hash:
            raise ValueError("Frozen CatBoost model checksum mismatch")
        self.ranker = CatBoostRanker()
        self.ranker.load_model(str(model_path))

    def _raw(self, hits: list[SearchHit]) -> list[SearchHit]:
        return [SearchHit(self.raw_by_opaque[h.doc_id], h.rank, h.score) for h in hits]

    def sparse_search(self, name: str, qid: str, text: str) -> list[SearchHit]:
        hits = self.sparse[name].search(text, 101)
        return self._raw(filter_self(hits, opaque_id(qid), 100))

    def dense_search(self, name: str, qid: str, text: str) -> list[SearchHit]:
        encoder, index = self.dense[name]
        vector = encoder.encode([text], role="query")[0]
        return self._raw(filter_self(index.search(vector, 101), opaque_id(qid), 100))

    def hybrid(self, qid: str, text: str, rerank: bool) -> list[SearchHit]:
        results = {
            "math_bm25_notation": self.sparse_search("math_bm25_notation", qid, text),
            "e5_c": self.dense_search("e5_c", qid, text),
            "symbolic": self.sparse_search("symbolic", qid, text),
        }
        candidates = fuse(results, rrf_k=60, budget=200, tie_key=opaque_id)
        if not rerank:
            return [
                SearchHit(c.doc_id, rank, c.rrf_score)
                for rank, c in enumerate(candidates[:100], 1)
            ]
        results["bm25"] = self.sparse_search("bm25", qid, text)
        results["frozen_e5"] = self.dense_search("frozen_e5", qid, text)
        rows = self.extractor.extract(text, candidates, results)
        scores = np.asarray(
            self.ranker.predict(
                pd.DataFrame(rows).loc[:, ALL_FEATURES], thread_count=1
            ),
            dtype=float,
        )
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Invalid CatBoost prediction")
        order = sorted(
            (
                c.doc_id,
                float(score),
                whole_task_proven(
                    text,
                    self.text_by_raw[c.doc_id],
                    equivalent=bool(row["equivalent_proven"]),
                    parser_coverage=row["parser_coverage"],
                ),
            )
            for c, row, score in zip(candidates, rows, scores)
        )
        order.sort(key=lambda item: (-bool(item[2]), -item[1], opaque_id(item[0])))
        return [
            SearchHit(doc_id, rank, score)
            for rank, (doc_id, score, _) in enumerate(order[:100], 1)
        ]

    def search(self, name: str, qid: str) -> list[SearchHit]:
        query = self.query_by_id[qid].text
        if name in self.sparse:
            return self.sparse_search(name, qid, query)
        if name in self.dense:
            return self.dense_search(name, qid, query)
        if name in ("rrf_all", "full_hybrid"):
            return self.hybrid(qid, query, rerank=name == "full_hybrid")
        raise ValueError(name)


def main() -> None:
    protocol = json.loads((OUT / "speed_protocol.json").read_text(encoding="utf-8"))
    if protocol["profile"] != "cpu_one_thread" or protocol["timed_query_count"] != 1000:
        raise ValueError("Unexpected timing protocol")
    if (OUT / "speed_per_query.parquet").exists():
        raise FileExistsError("Raw speed results already exist")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        t0 = time.perf_counter()
        session = SearchSession()
        setup_seconds = time.perf_counter() - t0
        print(f"loaded all indexes/models/features in {setup_seconds:.1f}s", flush=True)
        rows = []
        controls = []
        process = psutil.Process()
        for method in protocol["methods"]:
            qid = protocol["warmup_query_ids"][0]
            start = time.perf_counter_ns()
            hits = session.search(method, qid)
            rows.append(
                {
                    "run_id": "cold",
                    "query_id": qid,
                    "method": method,
                    "profile": "cpu_one_thread",
                    "latency_ms": (time.perf_counter_ns() - start) / 1e6,
                    "success": len(hits) == 100,
                    "error": "",
                    "cold_warm": "cold_after_preload",
                }
            )
            for warm_id in protocol["warmup_query_ids"][1:]:
                session.search(method, warm_id)
            print(f"warmed {method}", flush=True)
        for run, methods in enumerate(protocol["method_order_by_run"], 1):
            for method in methods:
                for position, qid in enumerate(protocol["timed_query_ids"]):
                    start = time.perf_counter_ns()
                    error = ""
                    try:
                        hits = session.search(method, qid)
                        if len(hits) != 100 or len({h.doc_id for h in hits}) != 100:
                            raise ValueError(
                                "Search returned non-unique or short top-100"
                            )
                        if run == 1 and position < 20:
                            controls.append(
                                {
                                    "method": method,
                                    "query_id": qid,
                                    "doc_ids": [h.doc_id for h in hits],
                                    "scores": [h.score for h in hits],
                                }
                            )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"[:300]
                    rows.append(
                        {
                            "run_id": str(run),
                            "query_id": qid,
                            "method": method,
                            "profile": "cpu_one_thread",
                            "latency_ms": (time.perf_counter_ns() - start) / 1e6,
                            "success": not bool(error),
                            "error": error,
                            "cold_warm": "warm",
                        }
                    )
                print(f"run={run} method={method} done, rows={len(rows)}", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_parquet(
            OUT / "speed_per_query.parquet", index=False, compression="zstd"
        )
        (OUT / "speed_control_rankings.json").write_text(
            json.dumps(controls, ensure_ascii=False), encoding="utf-8"
        )
        summary = []
        for (run, method), group in frame[frame.run_id != "cold"].groupby(
            ["run_id", "method"]
        ):
            values = group.loc[group.success, "latency_ms"].to_numpy()
            summary.append(
                {
                    "run_id": run,
                    "method": method,
                    "profile": "cpu_one_thread",
                    "queries": len(group),
                    "errors": int((~group.success).sum()),
                    "p50_ms": float(np.percentile(values, 50)) if len(values) else None,
                    "p95_ms": float(np.percentile(values, 95)) if len(values) else None,
                    "p99_ms": float(np.percentile(values, 99)) if len(values) else None,
                    "throughput_qps": len(group) / (group.latency_ms.sum() / 1000),
                    "peak_ram_mb": getattr(
                        process.memory_info(), "peak_wset", process.memory_info().rss
                    )
                    / 2**20,
                    "peak_vram_mb": None,
                    "setup_seconds_excluded": setup_seconds,
                }
            )
        summary_frame = pd.DataFrame(summary)
        summary_frame.to_csv(OUT / "speed_summary.csv", index=False)
        print(
            json.dumps(
                {
                    "rows": len(frame),
                    "errors": int((~frame.success).sum()),
                    "setup_seconds": setup_seconds,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
