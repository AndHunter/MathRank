"""Capture release code behavior and recorded parameters without training."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.ranking_features import ALL_FEATURES  # noqa: E402
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever  # noqa: E402

OUT = ROOT / "article_followup"


def release_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "v1.0.1^{}"], cwd=ROOT, text=True
    ).strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name: str, value: dict | list) -> None:
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def tokenizer_examples() -> None:
    inputs = [
        ("quadratic", r"Find x: $x^2-5x+6=0$"),
        ("latex_leq", r"Solve $x\leq 3$"),
        ("unicode_leq_math", "Solve $x≤3$"),
        ("unicode_leq_plain", "Solve x≤3"),
        ("renamed_variable_x", r"Solve $x+2=5$"),
        ("renamed_variable_y", r"Solve $y+2=5$"),
        ("changed_number", r"Find x: $x^2-5x+7=0$"),
        ("changed_relation", r"Solve $x\geq 3$"),
        ("two_variables", r"Solve $a+b=4$ and $b-a<2$"),
        ("latex_parenthesized", r"Solve \(x\leq 3\)"),
        ("unclosed_math_span", r"Solve $x\leq 3"),
    ]
    methods = {
        "ordinary_bm25": BM25Retriever(1.2, 0.75),
        "math_bm25_raw": MathAwareBM25Retriever(
            1.2, 0.75, normalize_notation=False, canonicalize_variables=False
        ),
        "math_bm25_notation": MathAwareBM25Retriever(
            1.2, 0.75, normalize_notation=True, canonicalize_variables=False
        ),
        "math_bm25_variables": MathAwareBM25Retriever(
            1.2, 0.75, normalize_notation=True, canonicalize_variables=True
        ),
    }
    rows = []
    for label, expression in inputs:
        rows.append(
            {
                "case": label,
                "input": expression,
                "tokens": {
                    name: model.tokenize(expression) for name, model in methods.items()
                },
            }
        )
    write_json(
        "tokenizer_examples.json",
        {
            "release_commit": release_commit(),
            "calls": [
                "BM25Retriever(1.2, 0.75).tokenize(text)",
                "MathAwareBM25Retriever(1.2, 0.75, normalize_notation=False, canonicalize_variables=False).tokenize(text)",
                "MathAwareBM25Retriever(1.2, 0.75, normalize_notation=True, canonicalize_variables=False).tokenize(text)",
                "MathAwareBM25Retriever(1.2, 0.75, normalize_notation=True, canonicalize_variables=True).tokenize(text)",
            ],
            "code_sha256": {
                p: sha(ROOT / p)
                for p in (
                    "src/retrieval/bm25.py",
                    "src/preprocessing/math_tokenizer.py",
                    "src/preprocessing/text.py",
                )
            },
            "cases": rows,
        },
    )


def excerpt(path: str, start: int, end: int) -> str:
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    if end > len(lines):
        raise ValueError(f"Invalid excerpt range for {path}")
    commit = "ad18d18e606dc7fe269f344d3e1ad7022bfdb823"
    link = f"https://github.com/AndHunter/MathRank/blob/{commit}/{path}#L{start}-L{end}"
    return (
        f"[{path}]({link}) · v1.0.1 · строки {start}–{end} · SHA-256 `{sha(ROOT / path)}`\n\n```python\n"
        + "\n".join(lines[start - 1 : end])
        + "\n```\n"
    )


def implementation_excerpts() -> None:
    sections = [
        ("Обычный BM25", "src/retrieval/bm25.py", 30, 35),
        ("Настройка Math BM25", "src/retrieval/bm25.py", 79, 93),
        (
            "Выбор режимов в финальном запуске",
            "src/evaluation/final_runner.py",
            231,
            246,
        ),
        (
            "Математический лексер и алиасы",
            "src/preprocessing/math_tokenizer.py",
            9,
            29,
        ),
        (
            "Классификация математических токенов",
            "src/preprocessing/math_tokenizer.py",
            62,
            90,
        ),
        ("Префиксы и pooling E5", "src/models/encoder.py", 111, 130),
        ("Optimizer и scheduler E5", "src/training/trainer.py", 239, 246),
        ("Контрастивная функция потерь", "src/training/losses.py", 10, 34),
        ("FAISS exact flat index", "src/retrieval/vector_index.py", 54, 72),
        ("Tie-break RRF", "src/retrieval/fusion.py", 45, 58),
        ("CatBoost конфигурация", "src/ranking/catboost_ranker.py", 13, 41),
    ]
    text = [
        "# Реальные фрагменты реализации v1.0.1",
        "",
        "Фрагменты ниже автоматически скопированы из проверенного release commit. Полные вызовы и фактические списки токенов находятся в `tokenizer_examples.json`. Исходные манифесты не изменены.",
        "",
    ]
    for title, path, start, end in sections:
        text.extend([f"## {title}", "", excerpt(path, start, end)])
    text.extend(
        [
            "## Что делают правила на контрольных входах",
            "",
            "- Обычный BM25 ищет `\\b\\w+\\b` после casefold; знаки `^`, `-`, `=`, `≤` не становятся отдельными токенами.",
            "- Math raw выделяет математический span `$...$`, отдельно маркирует число, переменную, оператор, отношение, скобку и соседние bigrams `MB:`. В raw `\\leq` остаётся командой, а `≤` — символом/отношением согласно классификации.",
            "- Math notation применяет таблицу `ALIASES` только внутри math span: `\\leq` и `≤` переходят в `<=`; `\\geq` переходит в `>=`. Знак и число сохраняются, `<=` и `>=` не сливаются.",
            "- Math variables заменяет однобуквенные ASCII-переменные на `v0`, `v1` в порядке первого появления внутри одного текста. Это не символьное доказательство эквивалентности и может стереть различие имён.",
            "- Вне распознанного math span Unicode `≤` остаётся `M:PLAIN:≤`: таблица alias там не применяется. `\\( ... \\)` распознаётся, а незакрытый `$` не образует математический span. Проверить случаи `unicode_leq_plain`, `latex_parenthesized` и `unclosed_math_span` в JSON.",
            "- Запись `x^2-5x+6=0` не превращается автоматически в полностью разобранное выражение: лексер сохраняет последовательность токенов и биграмм, а не строит AST. Соседство `5x` зависит от фактического разбиения `MATH_LEX`.",
        ]
    )
    (OUT / "implementation_excerpts.md").write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )


def parameters() -> None:
    train = yaml.safe_load((ROOT / "configs/training.yaml").read_text(encoding="utf-8"))
    ranking = yaml.safe_load(
        (ROOT / "configs/ranking.yaml").read_text(encoding="utf-8")
    )
    frozen = json.loads(
        (ROOT / "reports/final_experiment_manifest.json").read_text(encoding="utf-8")
    )
    train_manifest = json.loads(
        (ROOT / "reports/finetuning_train_manifest.json").read_text(encoding="utf-8")
    )
    ranker = json.loads(
        (ROOT / "reports/ranking_train_manifest.json").read_text(encoding="utf-8")
    )
    final_search = frozen["parameters"]
    models = [r for r in ranker["models"] if r["loss"] == ranker["selected_loss"]]
    data = {
        "release": {
            "tag": "v1.0.1",
            "commit": release_commit(),
            "benchmark_revision": frozen["benchmark_revision"],
            "freeze_id": frozen["freeze_id"],
        },
        "e5": {
            "model_id": train["model"]["model_id"],
            "model_revision": train["model"]["revision"],
            "initial_weights_sha256": train_manifest["initial_weights_sha256"],
            "learning_rate": train["training"]["learning_rate"],
            "optimizer": train["training"]["optimizer"],
            "weight_decay": train["training"]["weight_decay"],
            "scheduler": "linear decay with warmup, from src/training/trainer.py",
            "warmup_fraction": train["training"]["warmup_fraction"],
            "warmup_steps_recorded": [
                r["warmup_steps"] for r in train_manifest["summaries"]
            ],
            "seed": train_manifest["seeds"],
            "epochs": train_manifest["epochs"],
            "updates_per_run": [
                r["total_updates"] for r in train_manifest["summaries"]
            ],
            "microbatch_size": train_manifest["microbatch_size"],
            "effective_batch_size": train_manifest["effective_batch_size"],
            "gradient_accumulation": train_manifest["effective_batch_size"]
            // train_manifest["microbatch_size"],
            "max_grad_norm": train["training"]["max_grad_norm"],
            "temperature": train_manifest["temperature"],
            "loss": "local InfoNCE: cross_entropy(cosine(query, [positive, negative_1, negative_2])/temperature, target=0); no cross-query negatives",
            "max_sequence_length": train["model"]["max_length"],
            "pooling": "attention-mask mean of last_hidden_state",
            "embedding_normalization": "L2 before cosine and indexing",
            "prefixes": {"query": "query: ", "document": "passage: "},
            "checkpoint_selection": "minimum internal validation loss at steps 28 or 56",
            "checkpoint_best_steps": {
                r["dataset_id"]: r["best_step"] for r in train_manifest["summaries"]
            },
            "stage8_encoder_selection": train["evaluation"]["selection_metric"],
            "train_groups": train_manifest["train_groups"],
            "validation_groups": train_manifest["validation_groups"],
            "training_device_recorded": train_manifest["device"],
            "inference_batch_size_frozen": final_search["dense"]["batch_size"],
            "weights_sha256": frozen["model_weights_sha256"],
            "sources": [
                "configs/training.yaml",
                "src/training/trainer.py",
                "src/training/losses.py",
                "reports/finetuning_train_manifest.json",
                "reports/final_experiment_manifest.json",
            ],
        },
        "catboost": {
            "loss_selected": ranker["selected_loss"],
            "loss_candidates": ranking["ranker"]["losses"],
            "iterations_configured": ranking["ranker"]["iterations"],
            "depth": ranking["ranker"]["depth"],
            "learning_rate": ranking["ranker"]["learning_rate"],
            "seed": ranking["seed"],
            "early_stopping_rounds": ranking["ranker"]["early_stopping_rounds"],
            "training_mode": "CatBoostRanker Pool grouped by query_id; 192 fit groups, 48 internal validation groups",
            "feature_names_with_math": list(ALL_FEATURES),
            "selected_models": [
                {
                    k: r[k]
                    for k in (
                        "variant",
                        "loss",
                        "best_iteration",
                        "validation_mrr@10",
                        "fit_groups",
                        "validation_groups",
                        "model_sha256",
                    )
                }
                for r in models
            ],
            "loss_selection_rule_recorded": ranker["loss_selection_rule"],
            "loss_selection_rule_code": "sum validation MRR@10 across all three feature variants (scripts/train_ranker.py)",
            "source": [
                "configs/ranking.yaml",
                "reports/ranking_train_manifest.json",
                "scripts/train_ranker.py",
                "src/ranking/catboost_ranker.py",
                "src/features/ranking_features.py",
            ],
        },
        "final_search": {
            "bm25_k1": final_search["retrieval"]["bm25_k1"],
            "bm25_b": final_search["retrieval"]["bm25_b"],
            "top_k": final_search["retrieval"]["top_k"],
            "dense_backend": final_search["retrieval"]["backend"],
            "dense_index_type": "faiss.IndexFlatIP, exact inner product on L2-normalized embeddings",
            "dense_document_chunk_size": final_search["retrieval"][
                "dense_document_chunk_size"
            ],
            "dense_search_block_size": final_search["retrieval"][
                "dense_search_block_size"
            ],
            "symbolic_candidate_limit": final_search["retrieval"][
                "symbolic_candidate_limit"
            ],
            "fusion_sources": final_search["hybrid"]["sources"],
            "source_k": final_search["hybrid"]["source_k"],
            "candidate_budget": final_search["hybrid"]["candidate_budget"],
            "rrf_k": final_search["hybrid"]["rrf_k"],
            "tie_break": "opaque SHA256 ID; RRF (-score,-source_count,min_rank,opaque_id); CatBoost (-score,opaque_id)",
            "source": [
                "reports/final_experiment_manifest.json",
                "src/retrieval/fusion.py",
                "src/evaluation/final_runner.py",
                "src/retrieval/vector_index.py",
            ],
        },
        "environment_recorded": {
            "cpu": frozen["hardware"]["cpu"],
            "logical_cpus": frozen["hardware"]["logical_cpus"],
            "ram_total_bytes": frozen["hardware"]["ram_total_bytes"],
            "gpu": frozen["hardware"]["accelerator"],
            "training_device": train_manifest["device"],
            "final_search_device_config": final_search["dense"]["device"],
            "final_search_device_exact_recorded": None,
            "final_search_device_inference": "likely XPU from non-null VRAM telemetry; not explicitly logged as device",
            "python_version": frozen["python_version"],
            "platform": frozen["platform"],
            "dependencies": frozen["dependency_versions"],
        },
        "not_recorded": [
            "exact final inference device per query/system (config says auto)",
            "GPU driver, clocks, power limits, and full concurrent memory footprint",
            "CatBoost low-level automatic parameters not present in the frozen training manifest",
            "per-seed training variance beyond the single recorded seed",
            "independent post-release annotated test results",
        ],
    }
    write_json("experiment_parameters.json", data)


def main() -> None:
    tag = release_commit()
    if tag != "ad18d18e606dc7fe269f344d3e1ad7022bfdb823":
        raise RuntimeError("Unexpected v1.0.1 release commit")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", tag, "HEAD"], cwd=ROOT, check=False
    ).returncode:
        raise RuntimeError("Diagnostic branch is not based on v1.0.1")
    release_paths = [
        "src",
        "configs/training.yaml",
        "configs/ranking.yaml",
        "scripts/train_ranker.py",
        "reports/finetuning_train_manifest.json",
        "reports/ranking_train_manifest.json",
        "reports/final_experiment_manifest.json",
        "reports/final_results.csv",
    ]
    if subprocess.run(
        ["git", "diff", "--quiet", tag, "--", *release_paths],
        cwd=ROOT,
        check=False,
    ).returncode:
        raise RuntimeError("Release implementation or manifests differ from v1.0.1")
    OUT.mkdir(exist_ok=True)
    tokenizer_examples()
    implementation_excerpts()
    parameters()
    print("captured tokenizer examples, release excerpts and recorded parameters")


if __name__ == "__main__":
    main()
