"""Operator-controlled production configuration; request data never selects paths."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_METHODS = ("math_bm25", "symbolic", "e5", "hybrid")


@dataclass(frozen=True)
class Settings:
    values: dict
    config_path: Path

    def path(self, value: str) -> Path:
        candidate = Path(value)
        return (
            candidate.resolve()
            if candidate.is_absolute()
            else (ROOT / candidate).resolve()
        )

    @property
    def corpus_path(self) -> Path:
        return self.path(self.values["corpus"]["path"])

    @property
    def index_root(self) -> Path:
        return self.path(self.values["index"]["root"])

    @property
    def default_method(self) -> str:
        return self.values["application"]["default_method"]


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_settings(path: str | Path | None = None) -> Settings:
    candidate = Path(
        path or os.environ.get("MATHRANK_CONFIG", ROOT / "configs/production.yaml")
    )
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    values = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Production config must be a mapping")
    for key in ("application", "corpus", "index", "methods", "security"):
        if not isinstance(values.get(key), dict):
            raise ValueError(f"Missing config section: {key}")
    if values["application"].get("default_method") != "math_bm25":
        raise ValueError("Math BM25 is the required default method")
    for method in PUBLIC_METHODS:
        if not isinstance(values["methods"].get(method), dict):
            raise ValueError(f"Missing method config: {method}")
    if (
        not isinstance(values["corpus"].get("max_document_chars"), int)
        or values["corpus"]["max_document_chars"] < 1
    ):
        raise ValueError("Invalid corpus document length limit")
    security = values["security"]
    for key in ("max_query_chars", "max_latex_chars", "max_top_k", "max_inflight"):
        if not isinstance(security.get(key), int) or security[key] < 1:
            raise ValueError(f"Invalid security limit: {key}")
    for key in ("request_timeout_seconds", "queue_timeout_seconds"):
        if not isinstance(security.get(key), (int, float)) or security[key] <= 0:
            raise ValueError(f"Invalid timeout: {key}")
    return Settings(values, candidate.resolve())
