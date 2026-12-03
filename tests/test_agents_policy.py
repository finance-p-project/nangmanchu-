import pytest
import torch
from torch import nn

from src.agents import StockPolicy


@pytest.fixture(params=[(3, 123, 4), (10, 410, 7)], ids=["3-assets", "10-assets"])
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
    torch.testing.assert_close(policy.mean(batch), batch_scores)
    torch.testing.assert_close(policy.mean(batch[0]), single_scores)
    for index, agent in enumerate(policy.agents):
        torch.testing.assert_close(batch_scores[:, index], agent(batch).squeeze(-1))
    parameters = list(policy.agents.parameters())
    assert len({p.data_ptr() for p in parameters}) == 4 * policy.n_assets


def test_fake_loss_updates_every_agent(policy_and_batch):
    policy, batch = policy_and_batch
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)
    before = {
        name: parameter.detach().clone()
        for name, parameter in policy.named_parameters()
        if name != "log_std"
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


def test_sample_keeps_agent_axis_and_reinforce_gradients(policy_and_batch):
    policy, batch = policy_and_batch
    with torch.no_grad():
        policy.log_std.copy_(torch.linspace(-0.5, 0.5, policy.n_assets))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9)
        for observation, shape in (
            (batch[0], (policy.n_assets,)),
            (batch, (len(batch), policy.n_assets)),
        ):
            scores, log_prob = policy.sample(observation)
            assert scores.shape == log_prob.shape == shape
            assert not scores.requires_grad
            assert log_prob.requires_grad
            assert torch.isfinite(scores).all() and torch.isfinite(log_prob).all()
            expected = torch.distributions.Normal(
                policy.mean(observation), policy.log_std.exp()
            ).log_prob(scores)
            torch.testing.assert_close(log_prob, expected)

    # Only agent 0's log probability is used here.
    (-log_prob[:, 0].mean()).backward(retain_graph=True)
    assert policy.log_std.grad[0] != 0
    assert torch.count_nonzero(policy.log_std.grad[1:]) == 0
    for agent in policy.agents[1:]:
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in agent.parameters())

    policy.zero_grad(set_to_none=True)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)
    before = policy.log_std.detach().clone()
    advantages = torch.linspace(0.5, 1.5, policy.n_assets).expand_as(log_prob)
    (-(log_prob * advantages).mean()).backward()
    for agent in policy.agents:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.parameters())
        assert torch.count_nonzero(agent[-1].bias.grad) > 0
    assert torch.isfinite(policy.log_std.grad).all()
    assert torch.count_nonzero(policy.log_std.grad) == policy.n_assets
    optimizer.step()
    assert torch.all(policy.log_std != before)


def test_checkpoint_restores_config_dtype_and_eval_scores(policy_and_batch, tmp_path):
    policy, batch = policy_and_batch
    policy.double().eval()
    batch = batch.double()
    tickers = [f"TICKER{i}" for i in range(policy.n_assets)]
    with torch.no_grad():
        policy.log_std.fill_(-0.25)

    checkpoint = tmp_path / "policy.pt"
    policy.save(checkpoint, tickers=tickers)
    restored = StockPolicy.load(checkpoint, map_location="cpu", expected_tickers=tickers).eval()

    assert restored.n_assets == policy.n_assets
    assert restored.observation_dim == policy.observation_dim
    assert restored.hidden_dim == policy.hidden_dim
    assert restored.tickers == tuple(tickers)
    assert next(restored.parameters()).dtype == torch.float64
    assert torch.equal(restored.log_std, policy.log_std)
    with torch.no_grad():
        assert torch.equal(restored.mean(batch), policy.mean(batch))
        assert torch.equal(restored.mean(batch[0]), policy.mean(batch[0]))

    with pytest.raises(ValueError, match="does not match expected"):
        StockPolicy.load(checkpoint, expected_tickers=tickers[::-1])
    with pytest.raises(ValueError, match="does not match the model"):
        restored.save(checkpoint, tickers=tickers[::-1])
    restored.save(checkpoint)
    assert StockPolicy.load(checkpoint).tickers == tuple(tickers)


@pytest.mark.parametrize("tickers", [None, "ABC", ["A", "B"], ["A", "A", "C"], ["A", "", "C"]])
def test_checkpoint_rejects_invalid_ticker_order(tmp_path, tickers):
    policy = StockPolicy(3, 8, 4)
    with pytest.raises(ValueError):
        policy.save(tmp_path / "policy.pt", tickers=tickers)


def test_legacy_checkpoint_preserves_mean_but_has_no_order_to_verify(tmp_path):
    policy = StockPolicy(3, 8, 4, seed=42).double()
    config = {"n_assets": 3, "observation_dim": 8, "hidden_dim": 4}
    legacy_state = {name: value for name, value in policy.state_dict().items() if name != "log_std"}
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"config": config, "state_dict": legacy_state}, checkpoint)
    observation = torch.randn(8, dtype=torch.float64)

    restored = StockPolicy.load(checkpoint)
    assert restored.tickers is None
    assert torch.equal(restored.log_std, torch.zeros(3, dtype=torch.float64))
    assert torch.equal(restored.mean(observation), policy.mean(observation))
    with pytest.raises(ValueError, match="no ticker order"):
        StockPolicy.load(checkpoint, expected_tickers=["A", "B", "C"])
