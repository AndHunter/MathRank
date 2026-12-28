"""Regression tests for file corruption and dangling official labels."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_data  # noqa: E402
from download_data import sha256  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_manifest_detects_corrupted_file(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_data, "RAW", tmp_path)
    path = tmp_path / "sample.jsonl"
    path.write_bytes(b"valid")
    manifest = {
        "files": [{"local_path": "sample.jsonl", "size": 5, "sha256": sha256(path)}]
    }
    assert audit_data.check_files(manifest) == []
    path.write_bytes(b"wrong")
    assert audit_data.check_files(manifest) == ["sha256 mismatch: sample.jsonl"]


def test_retrieval_audit_detects_dangling_qrel(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_data, "RAW", tmp_path)
    base = tmp_path / "mathnet_retrieve"
    write_jsonl(
        base / "easy/corpus.jsonl",
        [{"_id": f"q1::eq::{tier}", "text": tier} for tier in audit_data.TIERS],
    )
    write_jsonl(base / "easy/queries.jsonl", [{"_id": "q1", "text": "question"}])
    for tier in audit_data.TIERS:
        write_jsonl(
            base / tier / "qrels/test.jsonl",
            [
                {
                    "query-id": "q1",
                    "corpus-id": f"q1::eq::{tier}",
                    "score": 1,
                }
            ],
        )
    clean = audit_data.audit_retrieval()
    assert clean["cross_tier"]["alternate_gold_present_in_corpus"] == 1
    assert all(
        clean["tiers"][tier]["broken_corpus_references"] == 0
        for tier in audit_data.TIERS
    )
    write_jsonl(
        base / "hard/qrels/test.jsonl",
        [
            {
                "query-id": "q1",
                "corpus-id": "q1::eq::hard_missing",
                "score": 1,
            }
        ],
    )
    broken = audit_data.audit_retrieval()
    assert broken["tiers"]["hard"]["broken_corpus_references"] == 1
    assert broken["cross_tier"]["alternate_gold_present_in_corpus"] == 0
    assert audit_data.structural_errors(
        {"mathnet": {"counts": {}, "duplicates": {}}, "retrieve": broken}
    ) == ["hard qrels failed structural checks"]
