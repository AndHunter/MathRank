"""Run named MathRank stages from the repository root with the current Python."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES: dict[str, tuple[tuple[str, ...], ...]] = {
    "smoke": (("scripts/smoke_retrieval.py",),),
    "data": (
        ("scripts/download_data.py",),
        ("scripts/audit_data.py",),
        ("scripts/prepare_data.py",),
    ),
    "classical": (("scripts/run_baselines.py",),),
    "dense": (("scripts/run_dense_baselines.py",),),
    "symbolic": (("scripts/run_symbolic_experiments.py",),),
    "mining": (("scripts/build_training_dataset.py",),),
    "finetuning": (
        ("scripts/train_encoder.py",),
        ("scripts/evaluate_encoder.py",),
    ),
    "hybrid": (
        ("scripts/build_ranking_dataset.py",),
        ("scripts/train_ranker.py",),
        ("scripts/run_hybrid_experiments.py",),
    ),
    "service": (("scripts/build_index.py",),),
    "official": (
        ("scripts/freeze_final_benchmark.py",),
        ("scripts/run_final_benchmark.py", "--official"),
        ("scripts/analyze_final_results.py",),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-official",
        action="store_true",
        help="Explicitly authorize the sealed official benchmark stage",
    )
    args = parser.parse_args()
    if args.stage == "official" and not args.allow_official:
        parser.error(
            "The official stage requires --allow-official; use dev for iteration"
        )
    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", "0")
    for parts in STAGES[args.stage]:
        command = [sys.executable, *parts]
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
