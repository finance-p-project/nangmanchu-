import pytest
import torch
from torch.distributions import Normal

from src.agents import StockPolicy


@pytest.mark.parametrize("batched", [False, True])
def test_sampling_clamps_log_std_and_preserves_gradient_paths(batched):
    policy = StockPolicy(5, 4, 3, log_std_init=[-1, -0.5, 0, 0.5, 1],
                         log_std_min=-1, log_std_max=1, seed=42)
    torch.testing.assert_close(policy.log_std, torch.tensor([-1., -0.5, 0., 0.5, 1.]))
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-2., -1., 0., 1., 2.]))
    obs = torch.ones((3, 4) if batched else (4,))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        scores, log_prob = policy.sample(obs)
        torch.random.default_generator.manual_seed(17)
        expected = Normal(policy.mean(obs), torch.tensor([-1., -1., 0., 1., 1.]).exp())
        torch.testing.assert_close(scores, expected.sample())
    assert scores.shape == log_prob.shape == ((3, 5) if batched else (5,))
    assert torch.isfinite(scores).all() and torch.isfinite(log_prob).all()
    torch.testing.assert_close(log_prob, expected.log_prob(scores))
    (-log_prob.mean()).backward()
    gradient = policy.log_std.grad
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[[0, 1, 3, 4]]) == 0
    assert gradient[2] != 0
    for agent in policy.agents:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.parameters())
        assert torch.count_nonzero(agent[-1].bias.grad) == 1


def test_checkpoint_restores_settings_and_trained_values(tmp_path):
    policy = StockPolicy(3, 4, 3, log_std_init=-0.5, log_std_max=0.5, seed=42)
    torch.testing.assert_close(policy.log_std, torch.full((3,), -0.5))
    with torch.no_grad():
        policy.log_std.add_(0.25)
    tickers = ["A", "B", "C"]
    path = tmp_path / "policy.pt"
    policy.save(path, tickers=tickers)
    restored = StockPolicy.load(path, expected_tickers=tickers)
    assert restored.log_std_init == (-0.5,) * 3
    assert restored.log_std_min is None
    assert restored.log_std_max == 0.5
    assert torch.equal(restored.log_std, policy.log_std)
    obs = torch.ones(4)
    assert torch.equal(restored.mean(obs), policy.mean(obs))


def test_version_one_checkpoint_has_unbounded_exploration(tmp_path):
    policy = StockPolicy(3, 4, 3, seed=42)
    with torch.no_grad():
        policy.log_std.fill_(0.25)
    tickers = ["A", "B", "C"]
    path = tmp_path / "v1.pt"
    torch.save({
        "format_version": 1,
        "tickers": tickers,
        "config": {"n_assets": 3, "observation_dim": 4, "hidden_dim": 3},
        "state_dict": policy.state_dict(),
    }, path)
    restored = StockPolicy.load(path, expected_tickers=tickers)
    assert restored.log_std_init == (0.0,) * 3
    assert restored.log_std_min is restored.log_std_max is None
    assert torch.equal(restored.log_std, policy.log_std)
    assert torch.equal(restored.mean(torch.ones(4)), policy.mean(torch.ones(4)))


@pytest.mark.parametrize(("settings", "message"), [
    ({"log_std_init": [0, 1]}, "contain 3 values"),
    ({"log_std_init": "0"}, "finite real"),
    ({"log_std_init": True}, "finite real"),
    ({"log_std_init": [0, float("nan"), 0]}, "finite real"),
    ({"log_std_min": float("-inf")}, "finite real"),
    ({"log_std_max": float("inf")}, "finite real"),
    ({"log_std_min": 1, "log_std_max": -1}, "less than"),
    ({"log_std_min": 0, "log_std_max": 0}, "less than"),
    ({"log_std_init": -2, "log_std_min": -1}, "within"),
    ({"log_std_init": [0, 2, 0], "log_std_max": 1}, "within"),
    ({"log_std_max": 1000}, "finite, positive variance"),
])
def test_invalid_exploration_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        StockPolicy(3, 4, 3, **settings)
