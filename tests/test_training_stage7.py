"""Contrastive loss and dataset isolation checks for Stage 7."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.training.dataset import internal_split, load_experiments
from src.training.losses import local_info_nce


def test_info_nce_prefers_verified_positive_and_has_gradients():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    good = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]]],
        requires_grad=True,
    )
    bad = good.detach().clone()
    bad[:, [0, 1]] = bad[:, [1, 0]]
    good_loss, cosine = local_info_nce(query, good, 0.05)
    bad_loss, _ = local_info_nce(query, bad, 0.05)
    assert good_loss < bad_loss
    assert cosine.shape == (2, 3)
    good_loss.backward()
    assert torch.isfinite(query.grad).all() and torch.isfinite(good.grad).all()
    assert good.grad.abs().sum() > 0


def test_no_unverified_in_batch_negatives():
    query = torch.tensor([[1.0, 0.2], [0.2, 1.0]], requires_grad=True)
    docs = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]]]
    )
    first, _ = local_info_nce(query, docs)
    first_grad = torch.autograd.grad(first, query, retain_graph=True)[0][0]
    changed = docs.clone()
    changed[1] = torch.flip(changed[1], dims=[0])
    second, _ = local_info_nce(query, changed)
    second_grad = torch.autograd.grad(second, query)[0][0]
    assert torch.allclose(first_grad, second_grad, atol=1e-7)


@pytest.mark.parametrize("temperature", [0, -0.1, 1.1])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        local_info_nce(torch.ones(1, 2), torch.ones(1, 3, 2), temperature)


def test_stable_extreme_logits():
    query = torch.tensor([[1.0, 0.0]], requires_grad=True)
    docs = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]])
    loss, _ = local_info_nce(query, docs, 0.001)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(query.grad).all()


def test_equal_split_and_verified_anchors():
    folder = Path(__file__).resolve().parents[1] / "data/processed/training"
    if not (folder / "groups.parquet").exists():
        pytest.skip("Stage 7 training Parquet is not included in the repository")
    experiments, _ = load_experiments(folder)
    a = experiments["A_random"]
    train, validation = internal_split(a, 20261225, 13)
    assert len(train) == 896 and len(validation) == 104
    assert set(train).isdisjoint(validation)
    for name in ["B_hard", "C_mixed"]:
        other_train, other_validation = internal_split(experiments[name], 20261225, 13)
        assert other_train == train and other_validation == validation
        assert {x.group_id: (x.anchor, x.positive) for x in experiments[name]} == {
            x.group_id: (x.anchor, x.positive) for x in a
        }
