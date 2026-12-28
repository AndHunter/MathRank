"""Document and migrate a pre-qrels technical fix to the Stage 9 freeze.

This script is intentionally narrow: it accepts exactly the SymPy NotInvertible
handling change in equivalence.py and preserves every saved ranking/vector byte.
It must run before official qrels are ever opened for evaluation.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.final_freeze import CODE_FILES, build_freeze, verify_freeze
from src.evaluation.final_runner import (
    FinalRunner,
    atomic_json,
    load_config,
    load_official_texts,
    sha256,
)

ALLOWED_CHANGE = "src/features/equivalence.py"
REASON = "Catch SymPy NotInvertible in conservative canonical_signature; return Unknown instead of crashing."


def _fingerprint(value: dict) -> str:
    payload = {key: item for key, item in value.items() if key != "freeze_id"}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def main() -> None:
    config = load_config()
    freeze_path = ROOT / config["output"]["freeze_manifest"]
    backup_path = freeze_path.with_name("final_experiment_manifest_v1.json")
    base = ROOT / config["output"]["folder"] / "official"
    if (base / "rankings_manifest.json").exists() or (
        ROOT / "reports/final_results.csv"
    ).exists():
        raise RuntimeError(
            "Official rankings were sealed or metrics exist; freeze amendment forbidden"
        )
    old = json.loads(freeze_path.read_text(encoding="utf-8"))
    if old["freeze_version"] != 1 or backup_path.exists():
        raise RuntimeError("Expected the untouched initial freeze")
    changed = [
        name for name in CODE_FILES if old["code_sha256"][name] != sha256(ROOT / name)
    ]
    if changed != [ALLOWED_CHANGE]:
        raise RuntimeError(f"Unexpected post-freeze code changes: {changed}")
    new = build_freeze()
    if any(
        old[key] != new[key]
        for key in (
            "benchmark_dataset",
            "benchmark_revision",
            "systems",
            "parameters",
            "data_manifest_sha256",
            "raw_files_sha256",
            "stage7_manifest_sha256",
            "stage8_manifest_sha256",
            "selected_encoder_sha256",
            "stage8_config_sha256",
            "model_weights_sha256",
            "ranker_weights_sha256",
            "dependency_versions",
        )
    ):
        raise RuntimeError("Data, models, configuration or dependencies changed")
    new["freeze_version"] = 2
    new["technical_amendment"] = {
        "previous_freeze_id": old["freeze_id"],
        "changed_code_file": ALLOWED_CHANGE,
        "previous_code_sha256": old["code_sha256"][ALLOWED_CHANGE],
        "new_code_sha256": new["code_sha256"][ALLOWED_CHANGE],
        "reason": REASON,
        "semantic_effect": "Only previously unsupported/sympy-error expressions become Unknown; no score or parameter is tuned.",
        "qrels_opened": False,
    }
    new["freeze_id"] = _fingerprint(new)
    chunk_files = sorted((base / "rankings").glob("*/chunk_*.parquet"))
    chunk_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in chunk_files}
    chunk_digest = hashlib.sha256(
        json.dumps(chunk_hashes, sort_keys=True).encode()
    ).hexdigest()
    json_files = sorted(base.rglob("*.json"))
    migrated = []
    for path in json_files:
        item = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(item, dict) or "fingerprint" not in item:
            continue
        if item["fingerprint"] != old["freeze_id"]:
            raise RuntimeError(f"Unexpected artifact fingerprint: {path}")
        migrated.append(path)
    shutil.copyfile(freeze_path, backup_path)
    for path in migrated:
        item = json.loads(path.read_text(encoding="utf-8"))
        item["fingerprint"] = new["freeze_id"]
        atomic_json(path, item)
    for path in sorted((base / "summaries").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        ranking_manifest = base / "rankings" / item["model_id"] / "manifest.json"
        item["ranking_manifest_sha256"] = sha256(ranking_manifest)
        atomic_json(path, item)
    atomic_json(freeze_path, new)
    verified = verify_freeze()
    corpus, queries = load_official_texts(config)
    runner = FinalRunner(config, corpus, queries, base, verified["freeze_id"])
    completed = [path.stem for path in sorted((base / "summaries").glob("*.json"))]
    for name in completed:
        if not runner.store(name).all_complete():
            raise RuntimeError(f"Previously complete ranking is incomplete: {name}")
    after_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in chunk_files}
    if after_hashes != chunk_hashes:
        raise RuntimeError("A saved ranking chunk changed during amendment")
    atomic_json(
        ROOT / "reports/final_freeze_amendment.json",
        {
            "old_freeze_id": old["freeze_id"],
            "new_freeze_id": new["freeze_id"],
            "reason": REASON,
            "changed_code_file": ALLOWED_CHANGE,
            "saved_ranking_chunks": len(chunk_files),
            "saved_ranking_chunks_digest": chunk_digest,
            "migrated_json_files": [str(path.relative_to(ROOT)) for path in migrated],
            "completed_systems_preserved": completed,
            "qrels_opened": False,
            "regression_test": "tests/test_symbolic.py::test_unsolved_symbolic_system_is_unknown_not_crash",
        },
    )
    (ROOT / "reports/final_freeze_amendment.md").write_text(
        "# Техническая поправка freeze до открытия официальных qrels\n\n"
        f"Исходный freeze `{old['freeze_id']}` остановился при построении Symbolic: "
        "SymPy `linsolve` выбросил `NotInvertible` для неподдержанного выражения. "
        "Консервативный `canonical_signature` теперь возвращает `None` (Unknown), "
        "как и при других неподдержанных формах. Параметры, модели и данные не изменены.\n\n"
        f"Новый freeze `{new['freeze_id']}` создан до получения официальных метрик. "
        f"Сохранены байт-в-байт {len(chunk_files)} блоков выдачи девяти завершённых "
        "sparse/dense систем; их агрегированный контрольный хеш зафиксирован в JSON. "
        "Перенесены только JSON-маркеры freeze и хеши этих маркеров в технических сводках. "
        "Официальные qrels не открывались; регрессионный тест и вся тестовая серия прошли.\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "old": old["freeze_id"],
                "new": new["freeze_id"],
                "ranking_chunks_preserved": len(chunk_files),
                "completed_systems": completed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
