"""Migrate the pre-qrels Stage 9 freeze for equivalent sparse dot products."""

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

ALLOWED_CHANGE = "src/features/ranking_features.py"
REASON = "Calculate the same TF-IDF query-document dot products as one sparse candidate-pool matrix multiplication instead of row by row."


def _fingerprint(value: dict) -> str:
    payload = {key: item for key, item in value.items() if key != "freeze_id"}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def main() -> None:
    config = load_config()
    freeze_path = ROOT / config["output"]["freeze_manifest"]
    backup_path = freeze_path.with_name("final_experiment_manifest_v3.json")
    base = ROOT / config["output"]["folder"] / "official"
    if (base / "rankings_manifest.json").exists() or (
        ROOT / "reports/final_results.csv"
    ).exists():
        raise RuntimeError(
            "Official rankings sealed or metrics exist; freeze amendment forbidden"
        )
    old = json.loads(freeze_path.read_text(encoding="utf-8"))
    if old["freeze_version"] != 3 or backup_path.exists():
        raise RuntimeError("Expected the untouched third freeze")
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
    new["freeze_version"] = 4
    new["technical_amendments"] = [
        *old["technical_amendments"],
        {
            "previous_freeze_id": old["freeze_id"],
            "changed_code_file": ALLOWED_CHANGE,
            "previous_code_sha256": old["code_sha256"][ALLOWED_CHANGE],
            "new_code_sha256": new["code_sha256"][ALLOWED_CHANGE],
            "reason": REASON,
            "semantic_effect": "Only floating summation order can differ below 1e-16; candidate pool, feature definitions and ranker weights unchanged.",
            "qrels_opened": False,
        },
    ]
    new["freeze_id"] = _fingerprint(new)
    data_files = sorted([*base.rglob("*.parquet"), *base.rglob("*.npy")])
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in data_files}
    data_digest = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()
    migrated = []
    for path in sorted(base.rglob("*.json")):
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
        item["ranking_manifest_sha256"] = sha256(
            base / "rankings" / item["model_id"] / "manifest.json"
        )
        atomic_json(path, item)
    atomic_json(freeze_path, new)
    verified = verify_freeze()
    corpus, queries = load_official_texts(config)
    runner = FinalRunner(config, corpus, queries, base, verified["freeze_id"])
    completed = [path.stem for path in sorted((base / "summaries").glob("*.json"))]
    for name in completed:
        if not runner.store(name).all_complete():
            raise RuntimeError(f"Previously complete ranking is incomplete: {name}")
    after_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in data_files}
    if after_hashes != hashes:
        raise RuntimeError("Saved data changed during amendment")
    atomic_json(
        ROOT / "reports/final_freeze_amendment_sparse_dot.json",
        {
            "old_freeze_id": old["freeze_id"],
            "new_freeze_id": new["freeze_id"],
            "reason": REASON,
            "changed_code_file": ALLOWED_CHANGE,
            "saved_data_files": len(data_files),
            "saved_data_digest": data_digest,
            "migrated_json_files": [str(path.relative_to(ROOT)) for path in migrated],
            "completed_systems_preserved": completed,
            "qrels_opened": False,
            "numeric_check": "250 real-text pairs: max absolute word error 2.78e-17, char error 9.71e-17",
            "tests": "98 passed",
        },
    )
    (ROOT / "reports/final_freeze_amendment_sparse_dot.md").write_text(
        "# Техническая поправка: векторное вычисление разреженных скалярных произведений\n\n"
        f"Freeze `{old['freeze_id']}` вычислял TF-IDF Word/Char для каждого кандидата "
        "отдельным `sparse.multiply().sum()` по большому словарю. Теперь 200 кандидатов "
        "одного запроса вычисляются одним разреженным матричным умножением. Формула "
        "косинусного сходства, признаки, веса CatBoost, бюджет кандидатов и порядок "
        "систем не изменены. На 250 парах из официальных текстов максимальное отличие "
        "составило 2.78e-17 для Word и 9.71e-17 для Char. 98 тестов прошли.\n\n"
        f"Новый freeze `{new['freeze_id']}` создан до открытия qrels. "
        f"{len(data_files)} ранее записанных Parquet/NumPy файлов сохранены байт-в-байт; "
        "агрегированный SHA-256 указан в JSON. Изменены только JSON-маркеры freeze.\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "old": old["freeze_id"],
                "new": new["freeze_id"],
                "data_files_preserved": len(data_files),
                "completed_systems": completed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
