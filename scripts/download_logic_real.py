"""Download pinned SMT-LIB 2025 logic archives to ignored local storage."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_MD5 = {
    "QF_LIA": "6b78b5c578394cf7a72b22087279f34f",
    "QF_LRA": "20d2d2e032fa8f7c9ea741e08f59ece1",
}


def md5(path: Path) -> str:
    hasher = hashlib.md5()  # noqa: S324 - upstream archive integrity identifier
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(config_path: Path, logics: list[str]) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for logic in logics:
        if logic not in config["archives"]:
            raise ValueError(f"Unsupported logic: {logic}")
        path = ROOT / config["archives"][logic]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and md5(path) == ARCHIVE_MD5[logic]:
            print(logic, "already verified", path)
            continue
        name = path.name
        url = f"https://zenodo.org/api/records/16740866/files/{name}/content"
        offset = path.stat().st_size if path.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(
            url, headers=headers, stream=True, timeout=(30, 120)
        ) as response:
            response.raise_for_status()
            if offset and response.status_code != 206:
                raise RuntimeError(
                    "Server ignored Range; refusing to append a full file"
                )
            with path.open("ab") as stream:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if block:
                        stream.write(block)
        digest = md5(path)
        if digest != ARCHIVE_MD5[logic]:
            raise RuntimeError(f"{logic} checksum mismatch: {digest}")
        print(logic, "verified", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/logic_real.yaml")
    parser.add_argument("--logic", nargs="+", default=["QF_LIA", "QF_LRA"])
    arguments = parser.parse_args()
    try:
        download(arguments.config, arguments.logic)
    except (requests.RequestException, OSError, RuntimeError, ValueError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
