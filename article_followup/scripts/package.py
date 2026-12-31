"""Build a deterministic archive of public-safe article diagnostics."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup"
ARCHIVE = ROOT / "MathRank_article_followup.zip"
FILES = (
    "README.md",
    "verification_results.md",
    "diagnostic_plan.json",
    "sampling_plan.json",
    "sample_ids.json",
    "tokenizer_examples.json",
    "implementation_excerpts.md",
    "experiment_parameters.json",
    "hybrid_ablation.csv",
    "candidate_overlap.csv",
    "rank_transitions.csv",
    "hybrid_diagnostics.md",
    "production_metric_comparison.csv",
    "production_first_known_rank.csv",
    "production_choice.md",
    "symbolic_confusion.csv",
    "symbolic_unknown_reasons.csv",
    "symbolic_pair_audit.md",
    "error_sample_100.csv",
    "error_annotation_queue.csv",
    "error_analysis_100.md",
    "diagnostics_manifest.json",
    "figures/hybrid_quality_source.csv",
    "figures/hybrid_quality.png",
    "figures/hybrid_quality.svg",
    "figures/hybrid_latency_source.csv",
    "figures/hybrid_latency.png",
    "figures/hybrid_latency.svg",
    "figures/candidate_coverage.png",
    "figures/candidate_coverage.svg",
    "figures/known_gold_distribution_source.csv",
    "figures/known_gold_distribution.png",
    "figures/known_gold_distribution.svg",
    "scripts/capture_implementation.py",
    "scripts/freeze_sample.py",
    "scripts/rebuild_top200.py",
    "scripts/reproduce_diagnostics.py",
    "scripts/package.py",
    "tests/test_followup_metrics.py",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_public_text(relative: str, data: bytes) -> None:
    if not relative.endswith((".md", ".csv", ".json", ".svg")):
        return
    text = data.decode("utf-8")
    if re.search(r"[A-Za-z]:[\\/](?:Users|Visual Studio Code Projects)[\\/]", text):
        raise ValueError(f"Potential local path in {relative}")
    for forbidden in ("ghp_", "github_pat_", "AKIA"):
        if forbidden in text:
            raise ValueError(f"Potential credential in {relative}: {forbidden}")
    if relative == "error_annotation_queue.csv" and "query_text" in text:
        raise ValueError("Public annotation queue contains raw source conditions")


def main() -> None:
    entries = []
    for relative in FILES:
        path = OUT / relative
        data = path.read_bytes()
        check_public_text(relative, data)
        entries.append({"path": relative, "bytes": len(data), "sha256": sha256(data)})
    manifest = {
        "package": "MathRank_article_followup.zip",
        "status": "posthoc_diagnostic_only",
        "release": "v1.0.1",
        "source_commit": "ad18d18e606dc7fe269f344d3e1ad7022bfdb823",
        "entries": entries,
        "excluded": [
            "article_followup/cache/ (includes raw source text annotation queue and all per-query caches)",
            "data/raw/ and data/final_benchmark/official/",
            "model weights and indexes",
        ],
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    (OUT / "package_manifest.json").write_bytes(manifest_bytes)
    with zipfile.ZipFile(
        ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for relative in (*FILES, "package_manifest.json"):
            data = (OUT / relative).read_bytes()
            info = zipfile.ZipInfo(
                f"article_followup/{relative}", date_time=(2020, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(
                info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        for row in entries:
            if sha256(archive.read(f"article_followup/{row['path']}")) != row["sha256"]:
                raise ValueError(f"ZIP content differs: {row['path']}")
    print(
        json.dumps(
            {
                "archive": str(ARCHIVE),
                "files": len(FILES) + 1,
                "bytes": ARCHIVE.stat().st_size,
                "sha256": sha256(ARCHIVE.read_bytes()),
            }
        )
    )


if __name__ == "__main__":
    main()
