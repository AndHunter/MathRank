"""Build and verify versioned production indexes without benchmark qrels."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.serving.config import PUBLIC_METHODS, load_settings
from src.serving.indexing import build_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--method", choices=(*PUBLIC_METHODS, "enabled"), default="enabled"
    )
    args = parser.parse_args()
    settings = load_settings(args.config)
    names = (
        [name for name in PUBLIC_METHODS if settings.values["methods"][name]["enabled"]]
        if args.method == "enabled"
        else [args.method]
    )
    for name in names:
        manifest = build_index(settings, name)
        print(
            json.dumps(
                {
                    "method": name,
                    "version": manifest["version"],
                    "documents": manifest["documents"],
                    "build_seconds": manifest["build_seconds"],
                    "files_sha256": manifest["files_sha256"],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "0"
        raise SystemExit(subprocess.call([sys.executable, *sys.argv], env=environment))
    main()
