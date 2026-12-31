"""Freeze a label-blind CPU timing sample and hardware description."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"
METHODS = (
    "bm25",
    "math_bm25_notation",
    "math_bm25_variables",
    "frozen_e5",
    "e5_a",
    "symbolic",
    "e5_c",
    "rrf_all",
    "full_hybrid",
)
SEED = 20270101


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cim(class_name: str, properties: str) -> list[dict]:
    command = (
        f"Get-CimInstance {class_name} | Select-Object {properties} | "
        "ConvertTo-Json -Compress"
    )
    raw = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", command], text=True
    ).strip()
    if not raw:
        return []
    value = json.loads(raw)
    return value if isinstance(value, list) else [value]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "speed_protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Speed protocol already frozen")
    source = ROOT / "data/raw/mathnet_retrieve/easy/queries.jsonl"
    with source.open(encoding="utf-8") as stream:
        ids = [json.loads(line)["_id"] for line in stream]
    if len(ids) != 15000 or len(set(ids)) != 15000:
        raise ValueError("Expected 15 000 unique official query IDs")
    sample = random.Random(SEED).sample(sorted(ids), 1050)
    warmup = sample[:50]
    timed = sample[50:]
    orders = []
    for run in range(3):
        order = list(METHODS)
        random.Random(SEED + 100 + run).shuffle(order)
        orders.append(order)
    protocol = {
        "status": "frozen_before_timing",
        "profile": "cpu_one_thread",
        "source_release": "v1.0.1",
        "benchmark_revision": "f3ecc756a7487c1a08d7a4bde1158d4091dbeabc",
        "corpus_count": 117088,
        "available_query_count": 15000,
        "timed_query_count": 1000,
        "warmup_other_query_count": 50,
        "repeats": 3,
        "seed": SEED,
        "source_query_sha256": sha(source),
        "methods": list(METHODS),
        "method_order_by_run": orders,
        "top_k": 100,
        "internal_limits": {
            "search_plus_self": 101,
            "symbolic_candidate_limit": 160,
            "source_k": 100,
            "rrf_k": 60,
            "candidate_budget": 200,
        },
        "timing_scope": "sequential search end-to-end including query encoding, fusion, feature extraction and rerank where applicable; excludes index/model load and HTTP",
        "result_cache": "disabled; document preprocessing/indexes preloaded",
        "thread_policy": {
            "OMP_NUM_THREADS": 1,
            "OPENBLAS_NUM_THREADS": 1,
            "MKL_NUM_THREADS": 1,
            "NUMEXPR_NUM_THREADS": 1,
            "torch_intraop": 1,
            "torch_interop": 1,
            "faiss_omp": 1,
            "catboost_predict": 1,
        },
        "cold_warm": "one first query per method is cold-after-load; 50 disjoint queries warm each method; timed 1000-query runs follow",
        "timed_query_ids": timed,
        "warmup_query_ids": warmup,
    }
    hardware = {
        "profile": "cpu_one_thread",
        "cpu": cim(
            "Win32_Processor",
            "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed",
        ),
        "gpu": cim("Win32_VideoController", "Name,DriverVersion"),
        "ram_total_bytes": psutil.virtual_memory().total,
        "os": platform.platform(),
        "python": platform.python_version(),
        "libraries": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "torch",
                "transformers",
                "faiss-cpu",
                "catboost",
                "psutil",
                "sympy",
            )
        },
        "device_by_stage": {
            "bm25": "cpu",
            "math_bm25": "cpu",
            "symbolic": "cpu",
            "e5_encoder": "cpu",
            "vector_search": "cpu",
            "catboost": "cpu",
        },
        "env_threads_at_freeze": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    (OUT / "speed_hardware.json").write_text(
        json.dumps(hardware, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "timed": len(timed),
                "warmup": len(warmup),
                "methods": len(METHODS),
                "query_sha256": protocol["source_query_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
