"""Stage 6 verified controlled dataset, train-only mining and audits."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.data.hard_negative_mining import (
    controlled_corpus,
    mine_controlled,
    mine_real_review_queue,
)
from src.data.negative_generation import select_cross_group_negatives
from src.data.pair_validation import duplicate_audit, require_label, validate_rows
from src.data.positive_generation import GENERATOR_VERSION, generate_groups
from src.features.equivalence import canonical_signature
from src.models.encoder import EncoderSpec
from src.preprocessing.math_parser import parse_problem


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
    return {
        "path": path.name,
        "rows": len(rows),
        "size": path.stat().st_size,
        "sha256": sha(path),
    }


def _dev_signatures() -> tuple[set[str], list[dict], set[str]]:
    signatures, text_rows, family_ids = set(), [], set()
    for folder in ["baseline_dev", "dense_dev"]:
        base = ROOT / "data/processed" / folder
        for file in ["queries.parquet", "corpus.parquet"]:
            for row in pq.read_table(base / file).to_pylist():
                signature = canonical_signature(parse_problem(row["text"]))
                if signature:
                    signatures.add(signature)
                text_rows.append(
                    {
                        "document": row["text"],
                        "group_id": row["family_id"],
                        "split": "existing_dev",
                    }
                )
                family_ids.add(row["family_id"])
    return signatures, text_rows, family_ids


def _pair(
    group,
    document: str,
    label: int,
    role: str,
    neg_kind: str,
    transformation: str,
    candidate_source_task_id: str | None = None,
    candidate_group_id: str | None = None,
    mined_by: str = "",
) -> dict:
    return {
        "query": group.query,
        "document": document,
        "label": label,
        "group_id": group.group_id,
        "source_task_id": group.source_task_id,
        "source_group_id": group.source_group_id,
        "candidate_source_task_id": candidate_source_task_id or group.source_task_id,
        "candidate_group_id": candidate_group_id or group.group_id,
        "template_family": group.template_family,
        "transformation_type": transformation,
        "negative_type": neg_kind,
        "role": role,
        "source": "controlled_generator",
        "verification_method": "symbolic_exact",
        "difficulty": neg_kind if label == 0 else "positive",
        "generator_version": GENERATOR_VERSION,
        "split": "train",
        "mined_by": mined_by,
        "semantic_signature": group.query_signature,
        "document_signature": canonical_signature(parse_problem(document)),
    }


def _make_pairs(groups, cross, mined):
    output = []
    hard_2_changes = {
        "square_sum": "power_change",
        "square_difference": "sign_change",
        "difference_squares": "sign_change",
        "binomial_product": "operator_change",
        "distributed_linear": "sign_change",
        "common_factor": "sign_change",
        "shifted_square": "sign_change",
        "bilinear_product": "sign_change",
    }
    for group in groups:
        chosen = cross[group.group_id]
        selected = mined[group.group_id]
        output.extend(
            [
                _pair(
                    group,
                    group.positive,
                    1,
                    "positive",
                    "",
                    "variable_rename_and_algebraic_form",
                ),
                _pair(
                    group,
                    chosen["easy_1"].positive,
                    0,
                    "easy_1",
                    "easy",
                    "different_template",
                    chosen["easy_1"].source_task_id,
                    chosen["easy_1"].group_id,
                ),
                _pair(
                    group,
                    chosen["easy_2"].positive,
                    0,
                    "easy_2",
                    "easy",
                    "different_template",
                    chosen["easy_2"].source_task_id,
                    chosen["easy_2"].group_id,
                ),
                _pair(
                    group,
                    chosen["medium"].positive,
                    0,
                    "medium",
                    "medium",
                    "same_template_different_expression",
                    chosen["medium"].source_task_id,
                    chosen["medium"].group_id,
                ),
                _pair(
                    group,
                    group.hard_1,
                    0,
                    "hard_generated_1",
                    "hard",
                    "coefficient_or_operator_change",
                ),
                _pair(
                    group,
                    group.hard_2,
                    0,
                    "hard_generated_2",
                    "hard",
                    hard_2_changes[group.template_family],
                ),
                _pair(
                    group,
                    selected["document"],
                    0,
                    "hard_mined",
                    "hard",
                    "retrieval_mined_exactly_checked",
                    selected["candidate_source_task_id"],
                    selected["candidate_group_id"],
                    ",".join(selected["mined_by"]),
                ),
            ]
        )
    return output


def _triplets(groups, pairs):
    by_group = defaultdict(dict)
    for row in pairs:
        by_group[row["group_id"]][row["role"]] = row
    output = []
    design = {
        "A_random": ("easy_1", "easy_2"),
        "B_hard": ("hard_generated_1", "hard_mined"),
        "C_mixed": ("easy_1", "hard_mined"),
    }
    for group in groups:
        roles = by_group[group.group_id]
        for dataset_id, negative_roles in design.items():
            for slot, role in enumerate(negative_roles):
                negative = roles[role]
                output.append(
                    {
                        "dataset_id": dataset_id,
                        "group_id": group.group_id,
                        "source_task_id": group.source_task_id,
                        "source_group_id": group.source_group_id,
                        "template_family": group.template_family,
                        "anchor": group.query,
                        "positive": group.positive,
                        "negative": negative["document"],
                        "negative_source_task_id": negative["candidate_source_task_id"],
                        "negative_group_id": negative["candidate_group_id"],
                        "negative_type": negative["negative_type"],
                        "positive_transformation": "variable_rename_and_algebraic_form",
                        "negative_transformation": negative["transformation_type"],
                        "source": "controlled_generator",
                        "verification_method": "symbolic_exact",
                        "generator_version": GENERATOR_VERSION,
                        "slot": slot,
                        "anchor_signature": group.query_signature,
                        "positive_signature": roles["positive"]["document_signature"],
                        "negative_signature": negative["document_signature"],
                        "false_negative_mask_key": group.query_signature,
                    }
                )
    return output


def _holdout_pairs(holdout):
    rows = []
    for group in holdout:
        for role, document, label in [
            ("positive", group.positive, 1),
            ("hard_1", group.hard_1, 0),
            ("hard_2", group.hard_2, 0),
        ]:
            row = _pair(
                group,
                document,
                label,
                role,
                "hard" if label == 0 else "",
                "reserved_template_transformation",
            )
            row["split"] = "holdout"
            require_label(row["query"], row["document"], label)
            rows.append(row)
    return rows


def _cosines(groups, pairs, controlled_docs, vectors):
    text_vectors = {
        doc.text: vectors["documents"][doc.doc_id] for doc in controlled_docs
    }
    group_index = {group.group_id: i for i, group in enumerate(groups)}
    scores = []
    for row in pairs:
        qvec = vectors["queries"][group_index[row["group_id"]]]
        vector = text_vectors.get(row["document"])
        if vector is None:
            raise ValueError("Missing E5 vector for controlled pair")
        scores.append(float(qvec @ vector))
    return scores


def _figures(pairs: pd.DataFrame, triplets: pd.DataFrame, output: Path):
    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    for role, frame in pairs.groupby("negative_type"):
        label = "positive" if role == "" else role
        ax.hist(frame.e5_cosine, bins=40, alpha=0.45, label=label, density=True)
    ax.set_xlabel("Frozen E5 cosine similarity")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "41_mining_cosine.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pairs[pairs.label == 0].negative_type.value_counts().plot.bar(ax=axes[0])
    axes[0].set_ylabel("Pairs")
    triplets.groupby(["dataset_id", "negative_type"]).size().unstack(
        fill_value=0
    ).plot.bar(stacked=True, ax=axes[1])
    axes[1].set_ylabel("Triplets")
    fig.tight_layout()
    fig.savefig(figures / "42_mining_balance.png", dpi=150)
    plt.close(fig)


def _reports(
    groups,
    holdout,
    pairs: pd.DataFrame,
    triplets: pd.DataFrame,
    mining_stats: dict,
    queue_stats: dict,
    validation: dict,
    duplicate_stats: dict,
    queue_rows: list[dict],
    controlled_duplicate_docs: int,
    elapsed: float,
):
    positive = pairs[pairs.label == 1]
    negatives = pairs[pairs.label == 0]
    group_scores = positive.set_index("group_id").e5_cosine
    hard = negatives[negatives.negative_type == "hard"].copy()
    hard["above_positive"] = hard.apply(
        lambda row: row.e5_cosine > group_scores[row.group_id], axis=1
    )
    type_table = (
        pairs.groupby(["template_family", "negative_type"]).size().unstack(fill_value=0)
    )
    transformation_table = (
        pairs.transformation_type.value_counts()
        .rename_axis("transformation_type")
        .reset_index(name="pairs")
    )
    distribution = (
        triplets.groupby(["dataset_id", "negative_type"]).size().unstack(fill_value=0)
    )
    wording_table = (
        pairs.assign(wording=pairs.document.str.split("$", n=1).str[0])
        .groupby(["label", "wording"])
        .size()
        .unstack(fill_value=0)
    )
    sample = pairs[pairs.group_id == pairs.group_id.iloc[0]][
        ["role", "query", "document", "label", "verification_method"]
    ]
    mining_lines = [
        "# Этап 6: поиск hard negatives",
        "",
        "Все четыре retriever применены к корпусу контролируемых задач, построенных только из train-источников. BM25, Math BM25, frozen E5 и Symbolic Retrieval извлекали top-20 для каждого из 1 000 запросов. Из кандидатов исключены собственная группа, точные дубликаты и эквиваленты; в supervised выбран только кандидат с доказанным `Non-equivalent`. Высокий ранг сам по себе меткой не является.",
        "",
        f"Контролируемый индекс: {mining_stats['controlled_documents']} документов; после объединения выдач получено {mining_stats['retrieval_candidates']} кандидатских строк; выбран {mining_stats['selected']} проверенный mined hard negative. На этапе построения индекса отброшено {controlled_duplicate_docs} точных дубликатов текстов.",
        "",
        f"Frozen E5: ревизия `{mining_stats['e5_revision']}`, устройство `{mining_stats['e5_device']}`. Доля hard negative с cosine выше positive: {hard.above_positive.mean():.1%} ({int(hard.above_positive.sum())}/{len(hard)}).",
        "",
        "![E5 cosine distributions](figures/41_mining_cosine.png)",
        "",
        f"Отдельно проиндексированы все {queue_stats['real_train_corpus']} реальные train-задачи MathNet. На {queue_stats['queries_sampled']} контролируемых запросах извлечены {queue_stats['queued_pairs']} кандидатов для ручной проверки. Все имеют статус `pending` и не входят в supervised-файлы. Символьное совпадение одной формулы не доказывает эквивалентность полного олимпиадного условия.",
        "",
        "Время построения индексов (секунды):",
        "",
        pd.DataFrame(
            [mining_stats["index_build_seconds"], queue_stats["index_build_seconds"]],
            index=["controlled", "real_mathnet"],
        )
        .round(2)
        .to_markdown(),
        "",
        "Построчные выдачи и очередь проверки: `data/processed/training/mining_candidates.parquet` и `manual_review_queue.parquet`.",
        "",
    ]
    (ROOT / "reports/mining_report.md").write_text(
        "\n".join(mining_lines), encoding="utf-8"
    )
    training_lines = [
        "# Этап 6: обучающий датасет",
        "",
        f"Сформировано {len(groups)} контролируемых train-групп и {len(holdout)} независимых holdout-групп новых шаблонов (`holdout_pairs.parquet`, {3 * len(holdout)} проверенных пар). Источники-seed взяты из 7 644 независимых train-задач MathNet, по одному исходному `group_id` на синтетическую группу. **Тексты олимпиадных задач не преобразованы и не получили автоматической метки.** Варианты созданы новым алгебраическим генератором.",
        "",
        f"Основной supervised-файл: {len(pairs)} пар — {len(positive)} положительных и {len(negatives)} отрицательных. Доля программно проверенных supervised-меток — 100%; эвристических и непроверенных меток в нём нет. {len(queue_rows)} непроверенных реальных пар вынесены в отдельную очередь ({len(queue_rows) / (len(pairs) + len(queue_rows)):.1%} от всех предложенных пар).",
        "",
        "## Сопоставимые наборы",
        "",
        distribution.to_markdown(),
        "",
        "Каждый набор содержит те же 1 000 исходных групп, те же положительные документы и ровно два negative на группу. A использует два случайных; B — изменённый математический объект и mined hard; C — один случайный и один mined hard. В файл triplets записаны ключи канонической сигнатуры для маскирования потенциальных false negatives при будущих in-batch шагах; энкодеру эти метаданные не передаются.",
        "",
        "![Balance](figures/42_mining_balance.png)",
        "",
        "## Разнообразие",
        "",
        type_table.to_markdown(),
        "",
        "### Типы преобразований",
        "",
        transformation_table.to_markdown(index=False),
        "",
        f"Уникальных исходных задач: {len(set(x.source_task_id for x in groups))}; исходных групп: {len(set(x.source_group_id for x in groups))}. Но математически здесь только 8 train-шаблонов; 1 000 параметризаций нельзя считать 1 000 независимыми типами задач. Holdout использует 2 иных бивариатных шаблона и непересекающиеся исходные группы.",
        "",
        "## Пример",
        "",
        sample.to_markdown(index=False),
        "",
        "## Проверки и утечки",
        "",
        f"Проверено {validation['pairs']} supervised-пар, конфликтующих меток 0; пересечение source ID с MathNet dev 0; совпадение канонических сигнатур с прежними dev 0. LSH-аудит проверил {duplicate_stats['candidate_pairs_checked']} пар-кандидатов: {duplicate_stats['cross_group_near_duplicate_pairs']} близких текстовых пар внутри контролируемого набора, {duplicate_stats['train_holdout_near_duplicate_pairs']} между train и holdout и {duplicate_stats['existing_dev_near_duplicate_pairs']} между контролируемым набором и прежними dev. Точные дубликаты исключены из индекса. Близость текста сама по себе не означает одинаковый математический смысл; используемые negative-пары дополнительно проверены символьно.",
        "",
        "Проверки не исключают скрытые переводы реальных MathNet-задач, а LSH-аудит близких текстов не является полным семантическим доказательством независимости. Контроль шаблонов показывает отсутствие точного совпадения классов генератора с восемью прежними dev-шаблонами, но они разделяют базовые операции над полиномами.",
        "",
        "## Побочные признаки",
        "",
        "Три смыслово эквивалентные формулировки инструкции распределены независимо от роли документа; служебных маркеров роли в тексте нет. Положительные и отрицательные документы получают разные факторизованные и раскрытые формы. Распределение начала инструкции по метке:",
        "",
        wording_table.to_markdown(),
        "",
        "Распределения длины и E5-cosine сохранены в `dataset_quality.json`; оставшийся риск — модель может распознать особенности восьми генераторных шаблонов и числовые диапазоны.",
        "",
        f"Весь пайплайн занял {elapsed:.1f} с. Полные SHA-256, seed, ревизии и размеры файлов записаны в `data/processed/training/manifest.json`.",
        "",
        "## Готовность к обучению",
        "",
        "Набор пригоден для контролируемого пилота эффекта hard negatives на этих алгебраических классах. В supervised представлены изменения коэффициента, знака, степени и оператора; изменения ОДЗ и множеств решений пока не представлены как отдельные train-классы. Для вывода о MathNet и общего дообучения E5 разнообразия недостаточно: нужны экспертно проверенные олимпиадные пары и новые независимые типы задач. Этап 6 не обучает модель.",
        "",
    ]
    (ROOT / "reports/training_dataset_report.md").write_text(
        "\n".join(training_lines), encoding="utf-8"
    )


def main():
    start = time.perf_counter()
    config_path = ROOT / "configs/mining.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["generator_version"] != GENERATOR_VERSION:
        raise ValueError("Generator version mismatch")
    np.random.seed(config["seed"])
    original_manifest = json.loads(
        (ROOT / "data/processed/manifest.json").read_text(encoding="utf-8")
    )
    for filename in ["mathnet_train.parquet", "mathnet_dev.parquet"]:
        entry = next(
            item for item in original_manifest["files"] if item["path"] == filename
        )
        if sha(ROOT / "data/processed" / filename) != entry["sha256"]:
            raise ValueError(f"Changed stage 2 data: {filename}")
    train_sources = pq.read_table(
        ROOT / "data/processed/mathnet_train.parquet",
        columns=["id", "group_id", "clean_text"],
    ).to_pylist()
    dev_sources = pq.read_table(
        ROOT / "data/processed/mathnet_dev.parquet", columns=["id", "group_id"]
    ).to_pylist()
    if len(train_sources) != 7644:
        raise ValueError("Unexpected MathNet independent train size")
    if {row["id"] for row in train_sources} & {row["id"] for row in dev_sources}:
        raise ValueError("MathNet train/dev task ID overlap")
    if {row["group_id"] for row in train_sources} & {
        row["group_id"] for row in dev_sources
    }:
        raise ValueError("MathNet train/dev source group overlap")
    groups, holdout = generate_groups(
        train_sources, config["train_groups"], config["holdout_groups"], config["seed"]
    )
    dev_signatures, dev_texts, dev_family_ids = _dev_signatures()
    if any(
        group.group_id in dev_family_ids or group.query_signature in dev_signatures
        for group in groups + holdout
    ):
        raise ValueError("Controlled group collides with existing dev")
    print("Generated controlled groups", len(groups), len(holdout), flush=True)
    cross = select_cross_group_negatives(groups, config["seed"])
    controlled_docs, duplicate_docs = controlled_corpus(groups)
    spec = EncoderSpec(**config["e5"])
    mined, candidates, mining_stats, vectors = mine_controlled(
        groups,
        controlled_docs,
        spec,
        ROOT / config["model_cache"],
        ROOT / config["embedding_cache"],
        config["retrieval_top_k"],
        config["symbolic_candidate_limit"],
    )
    print("Mined controlled negatives", len(mined), flush=True)
    pairs = _make_pairs(groups, cross, mined)
    for row in pairs:
        require_label(row["query"], row["document"], row["label"])
    validation = validate_rows(
        pairs,
        {row["id"] for row in train_sources},
        {row["id"] for row in dev_sources},
        dev_signatures,
    )
    cosines = _cosines(groups, pairs, controlled_docs, vectors)
    for row, cosine in zip(pairs, cosines, strict=True):
        row["e5_cosine"] = cosine
    triplets = _triplets(groups, pairs)
    holdout_rows = _holdout_pairs(holdout)
    print("Validated supervised pairs", len(pairs), flush=True)
    # Real Olympiad candidates are diagnostic only and never enter supervised files.
    queue, queue_stats = mine_real_review_queue(
        groups,
        train_sources,
        spec,
        ROOT / config["model_cache"],
        ROOT / config["embedding_cache"],
        config["real_manual_queue_queries"],
        config["real_manual_queue_top_k"],
        config["symbolic_candidate_limit"],
    )
    print("Queued real MathNet candidates", len(queue), flush=True)
    unique_texts = {}
    for group in groups + holdout:
        for text in (group.query, group.positive, group.hard_1, group.hard_2):
            unique_texts.setdefault(
                text,
                {"document": text, "group_id": group.group_id, "split": group.split},
            )
    audit_rows = list(unique_texts.values()) + dev_texts
    duplicate_stats = duplicate_audit(audit_rows)
    # Exact overlap with independent dev is prohibited.
    train_texts = set(unique_texts)
    if train_texts & {x["document"] for x in dev_texts}:
        raise ValueError("Exact generated/dev text overlap")
    output = ROOT / config["output"]
    files = []
    files.append(write_parquet(output / "groups.parquet", [asdict(x) for x in groups]))
    files.append(
        write_parquet(output / "holdout_groups.parquet", [asdict(x) for x in holdout])
    )
    files.append(write_parquet(output / "holdout_pairs.parquet", holdout_rows))
    files.append(write_parquet(output / "pairs.parquet", pairs))
    files.append(write_parquet(output / "triplets.parquet", triplets))
    files.append(write_parquet(output / "mining_candidates.parquet", candidates))
    files.append(write_parquet(output / "manual_review_queue.parquet", queue))
    files.append(
        write_parquet(
            output / "batch_mask_keys.parquet",
            [
                {
                    "group_id": group.group_id,
                    "source_group_id": group.source_group_id,
                    "semantic_signature": group.query_signature,
                    "template_family": group.template_family,
                }
                for group in groups
            ],
        )
    )
    pairs_frame, triplets_frame = pd.DataFrame(pairs), pd.DataFrame(triplets)
    _figures(pairs_frame, triplets_frame, output)
    length_stats = (
        pairs_frame.groupby(["label", "negative_type"])
        .agg(
            query_chars=("query", lambda x: float(np.mean([len(y) for y in x]))),
            document_chars=("document", lambda x: float(np.mean([len(y) for y in x]))),
            cosine_mean=("e5_cosine", "mean"),
            cosine_p50=("e5_cosine", "median"),
        )
        .reset_index()
        .to_dict("records")
    )
    quality = {
        "length_and_cosine": length_stats,
        "wording_by_label": pairs_frame.assign(
            wording=pairs_frame.document.str.split("$", n=1).str[0]
        )
        .groupby(["label", "wording"])
        .size()
        .rename("count")
        .reset_index()
        .to_dict("records"),
        "pair_verification": validation,
        "duplicate_audit": duplicate_stats,
        "controlled_mining": mining_stats,
        "real_manual_queue": queue_stats,
        "supervised_programmatically_verified_rate": 1.0,
        "manual_review_share_of_all_proposed_pairs": len(queue)
        / (len(pairs) + len(queue)),
        "source_train_tasks": len(train_sources),
        "source_dev_tasks": len(dev_sources),
        "train_templates": sorted(set(x.template_family for x in groups)),
        "holdout_templates": sorted(set(x.template_family for x in holdout)),
    }
    (output / "dataset_quality.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    files.append(
        {
            "path": "dataset_quality.json",
            "size": (output / "dataset_quality.json").stat().st_size,
            "sha256": sha(output / "dataset_quality.json"),
        }
    )
    elapsed = time.perf_counter() - start
    _reports(
        groups,
        holdout,
        pairs_frame,
        triplets_frame,
        mining_stats,
        queue_stats,
        validation,
        duplicate_stats,
        queue,
        duplicate_docs,
        elapsed,
    )
    manifest = {
        "format_version": 1,
        "seed": config["seed"],
        "generator_version": GENERATOR_VERSION,
        "config_sha256": sha(config_path),
        "stage2_manifest_sha256": sha(ROOT / "data/processed/manifest.json"),
        "source_train_sha256": sha(ROOT / "data/processed/mathnet_train.parquet"),
        "source_dev_sha256": sha(ROOT / "data/processed/mathnet_dev.parquet"),
        "previous_dev_manifests": {
            folder: sha(ROOT / "data/processed" / folder / "manifest.json")
            for folder in ["baseline_dev", "dense_dev"]
        },
        "e5": config["e5"],
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "sympy",
                "numpy",
                "pyarrow",
                "scikit-learn",
                "torch",
                "transformers",
            ]
        },
        "code_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "src/data/positive_generation.py",
                ROOT / "src/data/negative_generation.py",
                ROOT / "src/data/hard_negative_mining.py",
                ROOT / "src/data/pair_validation.py",
                ROOT / "src/features/equivalence.py",
                ROOT / "src/preprocessing/math_parser.py",
                ROOT / "src/retrieval/bm25.py",
                ROOT / "src/retrieval/symbolic.py",
                ROOT / "src/retrieval/dense.py",
                ROOT / "src/retrieval/vector_index.py",
                ROOT / "src/models/encoder.py",
                ROOT / "scripts/build_mining_notebook.py",
                Path(__file__),
            ]
        },
        "files": files,
        "reports": {
            name: sha(ROOT / "reports" / name)
            for name in [
                "mining_report.md",
                "training_dataset_report.md",
                "figures/41_mining_cosine.png",
                "figures/42_mining_balance.png",
            ]
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "Finished",
        len(groups),
        "train groups,",
        len(pairs),
        "pairs,",
        len(triplets),
        "triplets; elapsed",
        round(elapsed, 1),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
