import pytest
import torch
from torch import nn

from src.agents import StockPolicy


@pytest.fixture(params=[(3, 8, 4), (10, 21, 7)], ids=["3-assets", "10-assets"])
def policy_and_batch(request):
    policy = StockPolicy(*request.param, seed=42)
    generator = torch.Generator().manual_seed(17)
    batch = torch.randn(6, policy.observation_dim, generator=generator)
    return policy, batch


def test_single_and_batch_scores_follow_agent_order(policy_and_batch):
    policy, batch = policy_and_batch

    single_scores = policy(batch[0])
    batch_scores = policy(batch)

    assert isinstance(policy.agents, nn.ModuleList)
    assert len(policy.agents) == policy.n_assets
    assert single_scores.shape == (policy.n_assets,)
    assert batch_scores.shape == (len(batch), policy.n_assets)
    assert torch.isfinite(single_scores).all()
    assert torch.isfinite(batch_scores).all()
    torch.testing.assert_close(single_scores, batch_scores[0])
    for index, agent in enumerate(policy.agents):
        torch.testing.assert_close(batch_scores[:, index], agent(batch).squeeze(-1))
    parameters = list(policy.parameters())
    assert len({p.data_ptr() for p in parameters}) == 4 * policy.n_assets


def test_fake_loss_updates_every_agent(policy_and_batch):
    policy, batch = policy_and_batch
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)
    before = {
        name: parameter.detach().clone() for name, parameter in policy.named_parameters()
    }

    optimizer.zero_grad(set_to_none=True)
    fake_loss = (policy(batch) - 0.5).square().mean()
    fake_loss.backward()
    for agent in policy.agents:
        for parameter in agent.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()

    optimizer.step()
    for index, agent in enumerate(policy.agents):
        assert any(
            not torch.equal(parameter, before[f"agents.{index}.{name}"])
            for name, parameter in agent.named_parameters()
        )


def test_checkpoint_restores_config_dtype_and_eval_scores(policy_and_batch, tmp_path):
    policy, batch = policy_and_batch
    policy.double().eval()
    batch = batch.double()

    checkpoint = tmp_path / "policy.pt"
    policy.save(checkpoint)
    restored = StockPolicy.load(checkpoint, map_location="cpu").eval()

    assert restored.n_assets == policy.n_assets
    assert restored.observation_dim == policy.observation_dim
    assert restored.hidden_dim == policy.hidden_dim
    assert next(restored.parameters()).dtype == torch.float64
    with torch.no_grad():
        assert torch.equal(restored(batch), policy(batch))
        assert torch.equal(restored(batch[0]), policy(batch[0]))
