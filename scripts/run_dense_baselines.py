"""Evaluate frozen dense encoders and fixed classical controls on verified dev."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.benchmark import evaluate_model, load_verified_dev  # noqa: E402
from src.evaluation.metrics import macro_average, query_metrics  # noqa: E402
from src.models.encoder import EncoderSpec  # noqa: E402
from src.preprocessing.dense_dev import build_dense_dev  # noqa: E402
from src.preprocessing.verified_dev import sha256  # noqa: E402
from src.retrieval.base import rank_scores  # noqa: E402
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever  # noqa: E402
from src.retrieval.dense import DenseRetriever  # noqa: E402
from src.retrieval.tfidf import TfidfWordRetriever  # noqa: E402

CONFIG = ROOT / "configs/dense.yaml"
RUNS = ROOT / "reports/dense_runs"
REPORTS = ROOT / "reports"
INDICES = ROOT / "data/indices"
BASELINES = ("tfidf_word_1", "bm25_default", "math_bm25_raw")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class PeakRSS:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def verify_stage2() -> None:
    manifest = json.loads(
        (ROOT / "data/processed/manifest.json").read_text(encoding="utf-8")
    )
    for row in manifest["files"]:
        path = ROOT / "data/processed" / row["path"]
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(f"Stage-2 integrity failure: {path}")


def dense_one(experiment: dict, config: dict) -> None:
    spec = EncoderSpec(
        **{
            key: value
            for key, value in experiment.items()
            if key not in {"id", "normalize_math"}
        }
    )
    model = DenseRetriever(
        spec,
        ROOT / config["model_cache"],
        ROOT / config["embedding_cache"],
        backend=config["backend"],
        normalize_math=experiment["normalize_math"],
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    for dataset in config["datasets"]:
        folder = ROOT / dataset["path"]
        documents, queries, qrels = load_verified_dev(folder)
        corpus_rows = pq.read_table(folder / "corpus.parquet").to_pylist()
        roles = {row["doc_id"]: row["role"] for row in corpus_rows}
        by_family = {row["family_id"]: {} for row in corpus_rows}
        for row in corpus_rows:
            by_family[row["family_id"]][row["role"]] = row["doc_id"]
        index_path = INDICES / f"dense_{experiment['id']}_{dataset['id']}.npz"
        with PeakRSS() as memory:
            start = time.perf_counter()
            model.fit(documents)
            build_seconds = time.perf_counter() - start
            model.save(index_path)
            for row in queries[: config["warmup_queries"]]:
                model.search(row["text"], config["top_k"])
            per_query, predictions = [], []
            faiss_numpy_mismatches = 0
            for row in queries:
                hits, encode_ms, vector_ms, query_vector = model.search_with_timing(
                    row["text"], config["top_k"]
                )
                qid = row["query_id"]
                scores = model.index.scores_numpy(query_vector)
                numpy_hits = rank_scores(scores, model.index.ids, config["top_k"])
                if [hit.doc_id for hit in numpy_hits] != [hit.doc_id for hit in hits]:
                    faiss_numpy_mismatches += 1
                positions = {doc_id: i for i, doc_id in enumerate(model.index.ids)}
                family_docs = by_family[row["family_id"]]
                pair_scores = {
                    f"cosine_{role}": float(scores[positions[did]])
                    for role, did in family_docs.items()
                }
                metrics = query_metrics(hits, qrels[qid])
                per_query.append(
                    {
                        "model_id": experiment["id"],
                        "dataset_id": dataset["id"],
                        "query_id": qid,
                        "task_kind": row["task_kind"],
                        "query_chars": len(row["text"]),
                        "top1_role": roles[hits[0].doc_id] if hits else "none",
                        "top1_doc_id": hits[0].doc_id if hits else "",
                        "encode_ms": encode_ms,
                        "vector_search_ms": vector_ms,
                        "latency_ms": encode_ms + vector_ms,
                        **pair_scores,
                        **metrics,
                    }
                )
                predictions.append(
                    {
                        "model_id": experiment["id"],
                        "dataset_id": dataset["id"],
                        "query_id": qid,
                        "hits": [
                            {"doc_id": hit.doc_id, "rank": hit.rank, "score": hit.score}
                            for hit in hits
                        ],
                    }
                )
        macro = macro_average(per_query)
        macro.update(
            {
                "model_id": experiment["id"],
                "dataset_id": dataset["id"],
                "family": "dense",
                "model_revision": spec.revision,
                "device": model._encoder().device,
                "index_backend": model.index.backend,
                "cache_hit": model.cache_hit,
                "queries": len(queries),
                "documents": len(documents),
                "build_seconds": build_seconds,
                "model_load_seconds": model.model_load_seconds,
                "document_encode_seconds": model.document_encode_seconds,
                "index_build_seconds": model.index_build_seconds,
                "index_bytes": index_path.stat().st_size,
                "faiss_numpy_rank_mismatches": faiss_numpy_mismatches,
                "peak_ram_mb": memory.peak / 2**20,
                "peak_vram_mb": model._encoder().peak_vram_mb(),
            }
        )
        for name, field in (
            ("latency", "latency_ms"),
            ("encode", "encode_ms"),
            ("vector_search", "vector_search_ms"),
        ):
            values = [row[field] for row in per_query]
            macro[f"{name}_p50_ms"] = float(np.percentile(values, 50))
            macro[f"{name}_p95_ms"] = float(np.percentile(values, 95))
        # Loading the index must preserve the exact ranking without reloading weights.
        restored = DenseRetriever.load(index_path)
        probe = model._encoder().encode(
            [model._prepare(queries[0]["text"])], role="query"
        )[0]
        if restored.index.search(probe, 100) != model.index.search(probe, 100):
            raise RuntimeError("Dense index serialization changed ranking")
        stem = f"{experiment['id']}_{dataset['id']}"
        (RUNS / f"{stem}.json").write_text(
            json.dumps(macro, indent=2) + "\n", encoding="utf-8"
        )
        write_csv(RUNS / f"{stem}_per_query.csv", per_query)
        with (RUNS / f"{stem}_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction) + "\n")
        print(
            f"{stem}: Hit@1={macro['hit@1']:.3f}, R@10={macro['recall@10']:.3f}, "
            f"backend={model.index.backend}",
            flush=True,
        )


def classical_controls(config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    summaries, per_rows, predictions = [], [], []
    constructors = {
        "tfidf_word_1": lambda: TfidfWordRetriever((1, 1)),
        "bm25_default": BM25Retriever,
        "math_bm25_raw": lambda: MathAwareBM25Retriever(
            normalize_notation=False, canonicalize_variables=False
        ),
    }
    for dataset in config["datasets"]:
        folder = ROOT / dataset["path"]
        documents, queries, qrels = load_verified_dev(folder)
        roles = {
            row["doc_id"]: row["role"]
            for row in pq.read_table(folder / "corpus.parquet").to_pylist()
        }
        query_meta = {row["query_id"]: row for row in queries}
        for model_id in BASELINES:
            model = constructors[model_id]()
            path = INDICES / f"dense_control_{model_id}_{dataset['id']}.joblib"
            summary, per_query, found = evaluate_model(
                model, documents, queries, qrels, path, top_k=config["top_k"]
            )
            summary.update(
                {
                    "model_id": model_id,
                    "dataset_id": dataset["id"],
                    "family": "classical",
                    "index_backend": "sparse",
                    "peak_ram_mb": summary["observed_peak_rss_mb"],
                    "peak_vram_mb": None,
                    "encode_p50_ms": 0.0,
                    "encode_p95_ms": 0.0,
                    "vector_search_p50_ms": None,
                    "vector_search_p95_ms": None,
                }
            )
            summaries.append(summary)
            for row, prediction in zip(per_query, found, strict=True):
                qid = row["query_id"]
                top = prediction["hits"][0]["doc_id"] if prediction["hits"] else ""
                row.update(
                    {
                        "model_id": model_id,
                        "dataset_id": dataset["id"],
                        "query_chars": len(query_meta[qid]["text"]),
                        "top1_role": roles[top] if top else "none",
                        "top1_doc_id": top,
                    }
                )
                prediction.update({"model_id": model_id, "dataset_id": dataset["id"]})
            per_rows.extend(per_query)
            predictions.extend(found)
            print(
                f"{model_id}_{dataset['id']}: Hit@1={summary['hit@1']:.3f}, "
                f"R@10={summary['recall@10']:.3f}",
                flush=True,
            )
    return summaries, per_rows, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", help="Internal frozen-encoder subprocess")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if args.one:
        experiment = next(row for row in config["encoders"] if row["id"] == args.one)
        dense_one(experiment, config)
        return
    verify_stage2()
    build_dense_dev(
        ROOT / "data/processed/dense_dev",
        ROOT / "data/processed/mathnet_dev.parquet",
        config["seed"],
        per_kind=20,
        distractors=200,
        original_dev=ROOT / "data/processed/baseline_dev",
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    INDICES.mkdir(parents=True, exist_ok=True)
    summaries, per_rows, predictions = classical_controls(config)
    failures = {}
    for experiment in config["encoders"]:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", experiment["id"]],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        print(result.stdout, flush=True)
        if result.returncode:
            failures[experiment["id"]] = result.stderr[-4000:]
            print(f"{experiment['id']} unavailable: {result.stderr[-500:]}", flush=True)
            continue
        for dataset in config["datasets"]:
            stem = f"{experiment['id']}_{dataset['id']}"
            summaries.append(
                json.loads((RUNS / f"{stem}.json").read_text(encoding="utf-8"))
            )
            with (RUNS / f"{stem}_per_query.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                per_rows.extend(csv.DictReader(stream))
            with (RUNS / f"{stem}_predictions.jsonl").open(encoding="utf-8") as stream:
                predictions.extend(json.loads(line) for line in stream)
    write_csv(REPORTS / "dense_results.csv", summaries)
    write_csv(REPORTS / "dense_per_query.csv", per_rows)
    with (REPORTS / "dense_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row) + "\n")
    manifest = {
        "config_sha256": sha256(CONFIG),
        "stage2_manifest_sha256": sha256(ROOT / "data/processed/manifest.json"),
        "original_dev_manifest_sha256": sha256(
            ROOT / "data/processed/baseline_dev/manifest.json"
        ),
        "supplemental_dev_manifest_sha256": sha256(
            ROOT / "data/processed/dense_dev/manifest.json"
        ),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "huggingface_hub",
                "faiss-cpu",
                "numpy",
                "scipy",
                "scikit-learn",
                "sympy",
                "pyarrow",
            )
        },
        "models": [
            {"id": row["id"], "model_id": row["model_id"], "revision": row["revision"]}
            for row in config["encoders"]
        ],
        "failures": failures,
        "code_sha256": {
            name: sha256(ROOT / name)
            for name in (
                "src/models/encoder.py",
                "src/retrieval/dense.py",
                "src/retrieval/vector_index.py",
                "src/retrieval/base.py",
                "src/preprocessing/dense_dev.py",
                "scripts/run_dense_baselines.py",
            )
        },
        "results_sha256": sha256(REPORTS / "dense_results.csv"),
        "per_query_sha256": sha256(REPORTS / "dense_per_query.csv"),
        "predictions_sha256": sha256(REPORTS / "dense_predictions.jsonl"),
    }
    (REPORTS / "dense_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote dense results and manifest", flush=True)


if __name__ == "__main__":
    main()
