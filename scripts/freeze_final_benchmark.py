"""Lock final benchmark inputs and configurations before any official metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_freeze import build_freeze, verify_freeze
from src.evaluation.final_runner import atomic_json, load_config


def main():
    config = load_config()
    path = ROOT / config["output"]["freeze_manifest"]
    if path.exists():
        frozen = verify_freeze()
        print(f"Existing immutable freeze: {frozen['freeze_id']}")
        return
    frozen = build_freeze()
    atomic_json(path, frozen)
    print(
        json.dumps(
            {
                "freeze_id": frozen["freeze_id"],
                "systems": frozen["systems"],
                "data_revision": frozen["benchmark_revision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
