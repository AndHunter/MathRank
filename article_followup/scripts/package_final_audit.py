"""Package the public-safe final audit without raw tasks or large ranking exports."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "article_followup"
ARCHIVE = ROOT / "MathRank_final_article_audit.zip"
MANIFEST = BASE / "final_audit/final_package_manifest.json"
SUFFIXES = {".md", ".json", ".csv", ".png", ".svg", ".parquet", ".py"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def public_files() -> list[Path]:
    files = []
    for path in BASE.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(BASE)
        if any(part in {"cache", "__pycache__", "rankings"} for part in relative.parts):
            continue
        if path == MANIFEST or path.suffix not in SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.relative_to(BASE).as_posix())


def verify_text(path: Path) -> None:
    if path.suffix not in {".md", ".json", ".csv", ".svg"}:
        return
    text = path.read_text(encoding="utf-8")
    if re.search(r"[A-Za-z]:[\\/](?:Users|Visual Studio Code Projects)[\\/]", text):
        raise ValueError(f"Potential local path in {path.name}")
    for forbidden in ("ghp_", "github_pat_", "AKIA"):
        if forbidden in text:
            raise ValueError(f"Potential secret in {path.name}")
    if path.name.startswith("reviewer_") and "query_text" in text:
        raise ValueError("Reviewer form contains source text")


def main() -> None:
    controls_path = BASE / "final_audit/speed_control_rankings.json"
    if controls_path.exists():
        controls = json.loads(controls_path.read_text(encoding="utf-8"))
        if len(controls) != 180 or any(
            set(item) != {"method", "query_id", "doc_ids", "scores"}
            or len(item["doc_ids"]) != 100
            or len(item["scores"]) != 100
            for item in controls
        ):
            raise ValueError("Timing controls have unexpected fields or rows")
    for reviewer in ("A", "B"):
        form_path = BASE / f"final_audit/reviewer_{reviewer}_blind_form.csv"
        if form_path.exists():
            form = pd.read_csv(form_path, keep_default_na=False)
            if any(
                form[column].ne("").any()
                for column in (
                    "math_domain",
                    "relevance_class_0_to_3",
                    "abstain_unknown",
                    "error_cause",
                    "brief_rationale",
                    "reviewer_id",
                )
            ):
                raise ValueError(f"Reviewer {reviewer} has filled or invented labels")
    raw = BASE / "final_audit/speed_per_query.parquet"
    if raw.exists():
        frame = pd.read_parquet(raw)
        if set(frame.columns) != {
            "run_id",
            "query_id",
            "method",
            "profile",
            "latency_ms",
            "success",
            "error",
            "cold_warm",
        }:
            raise ValueError("Unexpected timing schema")
        if (
            frame.error.astype(str)
            .str.contains(r"[A-Z]:\\|/Users/|ghp_|github_pat_", regex=True)
            .any()
        ):
            raise ValueError("Timing errors contain local paths or tokens")
    files = public_files()
    for path in files:
        verify_text(path)
        if path.suffix == ".parquet" and path != raw:
            columns = set(pd.read_parquet(path).columns)
            allowed = (
                {"query_id", "doc_id", "rank", "score"}
                if "public_sample_rankings" in path.parts
                else {
                    "query_id",
                    "tier",
                    "variant",
                    "gold_rank",
                    "gold_in_union",
                    "gold_in_pool200",
                    "union_size",
                    "pool_size",
                    "latency_ms",
                }
            )
            if columns != allowed:
                raise ValueError(f"Unexpected public Parquet schema: {path.name}")
    entries = [
        {
            "path": path.relative_to(BASE).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha(path.read_bytes()),
        }
        for path in files
    ]
    MANIFEST.write_text(
        json.dumps(
            {
                "package": ARCHIVE.name,
                "status": "posthoc_diagnostic_only_not_new_independent_test",
                "source_release": "v1.0.1",
                "entries": entries,
                "excluded": [
                    "cache/",
                    "final_audit/rankings/",
                    "data/raw/",
                    "model weights",
                    "original olympiad texts",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(
        ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in (*files, MANIFEST):
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(
                info,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC failed")
        for entry in entries:
            if (
                sha(archive.read("article_followup/" + entry["path"]))
                != entry["sha256"]
            ):
                raise ValueError(f"Archive checksum mismatch: {entry['path']}")
    print(
        json.dumps(
            {
                "files": len(files) + 1,
                "bytes": ARCHIVE.stat().st_size,
                "sha256": sha(ARCHIVE.read_bytes()),
            }
        )
    )


if __name__ == "__main__":
    main()
