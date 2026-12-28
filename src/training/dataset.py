"""Integrity-checked A/B/C examples and source-group internal validation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TrainingExample:
    group_id: str
    source_group_id: str
    source_task_id: str
    template_family: str
    anchor: str
    positive: str
    negative_1: str
    negative_2: str
    signature: str


class ContrastiveDataset(Dataset):
    def __init__(self, examples: list[TrainingExample]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index: int) -> TrainingExample:
        return self.examples[index]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_experiments(folder: Path) -> tuple[dict[str, list[TrainingExample]], dict]:
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = folder / item["path"]
        if path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Stage 6 data checksum mismatch: {path}")
    rows = pq.read_table(folder / "triplets.parquet").to_pylist()
    grouped = defaultdict(list)
    for row in rows:
        if (
            row["verification_method"] != "symbolic_exact"
            or row["source"] != "controlled_generator"
        ):
            raise ValueError("Unverified or real Olympiad pair in supervised triplets")
        if (
            row["anchor_signature"] != row["positive_signature"]
            or row["anchor_signature"] == row["negative_signature"]
        ):
            raise ValueError("Invalid semantic signature in triplet")
        grouped[(row["dataset_id"], row["group_id"])].append(row)
    experiments = defaultdict(list)
    for (dataset_id, group_id), items in grouped.items():
        if len(items) != 2 or {item["slot"] for item in items} != {0, 1}:
            raise ValueError("Expected exactly two verified negatives per group")
        items.sort(key=lambda item: item["slot"])
        first, second = items
        for field in [
            "anchor",
            "positive",
            "source_task_id",
            "source_group_id",
            "template_family",
            "anchor_signature",
        ]:
            if first[field] != second[field]:
                raise ValueError(f"Inconsistent group field: {field}")
        if (
            first["negative"] == second["negative"]
            or first["negative"] == first["positive"]
            or second["negative"] == first["positive"]
        ):
            raise ValueError("Duplicate positive or negative within group")
        experiments[dataset_id].append(
            TrainingExample(
                group_id,
                first["source_group_id"],
                first["source_task_id"],
                first["template_family"],
                first["anchor"],
                first["positive"],
                first["negative"],
                second["negative"],
                first["anchor_signature"],
            )
        )
    expected_ids = {"A_random", "B_hard", "C_mixed"}
    if set(experiments) != expected_ids:
        raise ValueError("Missing A/B/C experiment")
    anchors = {}
    for dataset_id, examples in experiments.items():
        examples.sort(key=lambda item: item.group_id)
        anchors[dataset_id] = {
            item.group_id: (item.anchor, item.positive, item.source_group_id)
            for item in examples
        }
        if len(anchors[dataset_id]) != len(examples):
            raise ValueError("Duplicate training group")
    if (
        anchors["A_random"] != anchors["B_hard"]
        or anchors["A_random"] != anchors["C_mixed"]
    ):
        raise ValueError("A/B/C anchors or positives differ")
    return dict(experiments), manifest


def internal_split(
    examples: list[TrainingExample], seed: int, validation_per_template: int = 13
) -> tuple[list[str], list[str]]:
    by_template = defaultdict(list)
    for item in examples:
        by_template[item.template_family].append(item)
    validation = set()
    for family, members in by_template.items():
        if len(members) <= validation_per_template:
            raise ValueError(f"Template too small: {family}")
        ordered = sorted(
            members,
            key=lambda x: hashlib.sha256(
                f"{seed}|{x.source_group_id}".encode()
            ).hexdigest(),
        )
        validation.update(item.group_id for item in ordered[:validation_per_template])
    all_ids = {item.group_id for item in examples}
    train = sorted(all_ids - validation)
    dev = sorted(validation)
    if not train or not dev or set(train) & set(dev):
        raise ValueError("Invalid internal split")
    return train, dev


def subset_checksum(examples: list[TrainingExample], selected_ids: list[str]) -> str:
    selected = set(selected_ids)
    payload = [item.__dict__ for item in examples if item.group_id in selected]
    payload.sort(key=lambda item: item["group_id"])
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
