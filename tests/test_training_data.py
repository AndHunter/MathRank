"""Stage 6 controlled labels, split separation and audit invariants."""

import pytest

from src.data.negative_generation import select_cross_group_negatives
from src.data.pair_validation import duplicate_audit, require_label, validate_rows
from src.data.positive_generation import HOLDOUT_TEMPLATES, TRAIN_TEMPLATES, make_group
from src.features.equivalence import Verdict, check_equivalence
from src.preprocessing.math_parser import parse_problem


@pytest.mark.parametrize("kind", TRAIN_TEMPLATES + HOLDOUT_TEMPLATES)
def test_generated_group_labels(kind):
    group = make_group("source_1", "source_group_1", kind, 20261225)
    query = parse_problem(group.query)
    assert (
        check_equivalence(query, parse_problem(group.positive)).verdict
        == Verdict.EQUIVALENT
    )
    assert (
        check_equivalence(query, parse_problem(group.hard_1)).verdict
        == Verdict.NON_EQUIVALENT
    )
    assert (
        check_equivalence(query, parse_problem(group.hard_2)).verdict
        == Verdict.NON_EQUIVALENT
    )
    assert group.source_task_id == "source_1"


def test_cross_group_negative_verification():
    groups = [
        make_group(
            f"source_{i}", f"family_{i}", TRAIN_TEMPLATES[i % 2], 20261225, nonce=i
        )
        for i in range(8)
    ]
    selected = select_cross_group_negatives(groups, 20261225)
    assert len(selected) == 8
    for group in groups:
        assert (
            selected[group.group_id]["medium"].template_family == group.template_family
        )
        assert (
            selected[group.group_id]["easy_1"].template_family != group.template_family
        )


def test_unproved_pair_cannot_enter_supervised():
    with pytest.raises(ValueError):
        require_label(r"$\sum_{i=1}^{n}i$", "$n(n+1)/2$", 1)


def test_duplicate_audit_flags_cross_split():
    rows = [
        {"document": "Simplify $x^2+2xy+y^2$.", "group_id": "a", "split": "train"},
        {"document": "Simplify $x^2+2xy+y^2$.", "group_id": "b", "split": "dev"},
        {"document": "Solve $x=3$.", "group_id": "c", "split": "train"},
    ]
    audit = duplicate_audit(rows)
    assert audit["exact_duplicate_document_texts"] == 1
    assert audit["cross_split_near_duplicate_pairs"] >= 1


def test_validation_rejects_dev_source():
    group = make_group("source_1", "source_group_1", TRAIN_TEMPLATES[0], 20261225)
    row = {
        "query": group.query,
        "document": group.positive,
        "label": 1,
        "group_id": group.group_id,
        "source_task_id": "source_1",
        "verification_method": "symbolic_exact",
    }
    with pytest.raises(ValueError, match="overlap"):
        validate_rows([row], {"source_1"}, {"source_1"}, set())
