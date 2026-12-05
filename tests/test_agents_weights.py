import pytest
import torch

from src.agents import scores_to_weights


@pytest.mark.parametrize("n_assets", [3, 10])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scores_to_weights_preserves_shape_and_normalizes_assets(n_assets, batched, dtype):
    scores = torch.linspace(-1, 1, n_assets, dtype=dtype)
    if batched:
        scores = torch.stack([scores, -scores])

    weights = scores_to_weights(scores)

    assert weights.shape == scores.shape
    assert weights.dtype == scores.dtype
    assert weights.device == scores.device
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    totals = weights.sum(dim=-1)
    torch.testing.assert_close(totals, torch.ones_like(totals))
    exponentials = scores.exp()
    torch.testing.assert_close(weights, exponentials / exponentials.sum(dim=-1, keepdim=True))


@pytest.mark.parametrize("n_assets", [3, 10])
def test_scores_to_weights_is_stable_for_large_scores(n_assets):
    scores = torch.arange(n_assets, dtype=torch.float32)
    offsets = torch.tensor([[10_000.0], [-10_000.0]])
    weights = scores_to_weights(scores + offsets)

    expected = scores.exp() / scores.exp().sum()
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2))
    torch.testing.assert_close(weights, expected.expand_as(weights))


@pytest.mark.parametrize("n_assets", [3, 10])
@pytest.mark.parametrize("batched", [False, True])
def test_scores_to_weights_backpropagates_to_scores(n_assets, batched):
    scores = torch.zeros((2, n_assets) if batched else n_assets, requires_grad=True)

    scores_to_weights(scores)[..., 0].sum().backward()

    expected = torch.full_like(scores, -1 / n_assets**2)
    expected[..., 0] = (n_assets - 1) / n_assets**2
    assert scores.grad is not None
    torch.testing.assert_close(scores.grad, expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_scores_to_weights_rejects_non_finite_input(value):
    with pytest.raises(ValueError, match="finite"):
        scores_to_weights(torch.tensor([[0.0, 1.0], [1.0, value]]))
