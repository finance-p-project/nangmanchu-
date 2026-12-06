from unittest.mock import patch

import pytest
import torch
from torch.distributions import Normal

from src.agents import StockPolicy


@pytest.mark.parametrize("batched", [False, True])
def test_sampling_uses_projected_log_std_and_preserves_gradient_paths(batched):
    policy = StockPolicy(5, 4, 3, log_std_init=[-1, -0.5, 0, 0.5, 1],
                         log_std_min=-1, log_std_max=1, seed=42)
    torch.testing.assert_close(policy.log_std, torch.tensor([-1., -0.5, 0., 0.5, 1.]))
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-2., -1., 0., 1., 2.]))
    policy.project_log_std_()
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
    assert torch.count_nonzero(gradient) == policy.n_assets
    for agent in policy.agents:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in agent.parameters())
        assert torch.count_nonzero(agent[-1].bias.grad) == 1


@pytest.mark.parametrize(("bounds", "expected"), [
    ({}, [-2., 0., 2.]),
    ({"log_std_min": -1}, [-1., 0., 2.]),
    ({"log_std_max": 1}, [-2., 0., 1.]),
])
def test_projection_leaves_unbounded_directions_unchanged(bounds, expected):
    policy = StockPolicy(3, 2, 2, **bounds)
    parameter = policy.log_std
    with torch.no_grad():
        parameter.copy_(torch.tensor([-2., 0., 2.]))
    policy.project_log_std_()
    assert policy.log_std is parameter and parameter.is_leaf and parameter.requires_grad
    torch.testing.assert_close(parameter, torch.tensor(expected))


def test_projection_without_bounds_does_not_mutate_parameter():
    policy = StockPolicy(3, 2, 2, log_std_init=[-2, 0, 2])
    parameter = policy.log_std
    loss = parameter.square().sum()
    policy.project_log_std_()
    loss.backward()
    torch.testing.assert_close(parameter.grad, torch.tensor([-4., 0., 4.]))


@pytest.mark.parametrize("optimizer_type", [torch.optim.SGD, torch.optim.Adam])
@pytest.mark.parametrize("side", [-1, 1])
def test_reversed_signal_returns_log_std_to_interior(optimizer_type, side):
    policy = StockPolicy(1, 2, 2, log_std_min=-1, log_std_max=1, seed=42).double()
    parameter = policy.log_std
    optimizer = optimizer_type([parameter], lr=0.15)
    obs = torch.zeros(2, dtype=torch.float64)

    def fixed_sample(distribution):
        return (distribution.loc + 2 * distribution.scale).detach()

    def step(advantage):
        optimizer.zero_grad(set_to_none=True)
        with patch.object(Normal, "sample", fixed_sample):
            _, log_prob = policy.sample(obs)
        (-advantage * log_prob.mean()).backward()
        gradient = parameter.grad.item()
        optimizer.step()
        policy.project_log_std_()
        assert policy.log_std is optimizer.param_groups[0]["params"][0] is parameter
        assert -1 <= parameter.item() <= 1
        return gradient

    for _ in range(20):
        step(side)
        if side * parameter.item() == 1:
            break
    else:
        pytest.fail("The outward signal did not reach the boundary")

    state = optimizer.state.get(parameter)
    for recovery_steps in range(1, 21):
        assert side * step(-side) > 0
        if side * parameter.item() < 0.98:
            break
    else:
        pytest.fail("The reversed signal did not restore interior exploration")
    if optimizer_type is torch.optim.SGD:
        assert recovery_steps == 1
    else:
        assert state is not None and optimizer.state[parameter] is state


def test_checkpoint_restores_settings_and_trained_values(tmp_path):
    policy = StockPolicy(3, 4, 3, log_std_init=-0.5, log_std_max=0.5, seed=42)
    torch.testing.assert_close(policy.log_std, torch.full((3,), -0.5))
    with torch.no_grad():
        policy.log_std.add_(1.25)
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
    # Pre-projection checkpoints could contain a raw value outside the bounds.
    restored.project_log_std_()
    torch.testing.assert_close(restored.log_std, torch.full((3,), 0.5))
    restored.save(path)
    checkpoint = torch.load(path, weights_only=True)
    saved_log_std = checkpoint["state_dict"]["log_std"]
    assert torch.equal(saved_log_std, restored.log_std)
    scores, log_prob = restored.sample(obs)
    expected = Normal(restored.mean(obs), saved_log_std.exp()).log_prob(scores)
    torch.testing.assert_close(log_prob, expected)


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
