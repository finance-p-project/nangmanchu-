import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.agents import StockPolicy
from src.env import PortfolioEnv
from src.training import (
    TrainSettings,
    agent_rewards,
    discounted_returns,
    rollout,
    run_paths,
    standardize_per_agent,
    train,
)
from src.training.demo import demo_market
from src.training.trainer import is_better, reinforce_loss

TRADING = {
    "initial_cash": 10_000_000,
    "cost_one_way": 0.002,
    "rebalance": "weekly",
    "rebalance_weekday": 2,
    "decision_price": "prev_close",
    "execution_price": "next_open",
    "long_only": True,
    "allow_cash": False,
}
N_ASSETS = 3


def make_settings(mode, **overrides):
    values = dict(
        mode=mode, seed=0, hidden_dim=4, learning_rate=0.05, gamma=0.0, iterations=40,
        episodes_per_update=2, episode_days=60, eval_every=10,
    )
    values.update(overrides)
    return TrainSettings(**values)


@pytest.fixture(scope="module")
def market():
    return demo_market(N_ASSETS, "2021-01-01", "2022-06-30", seed=1, drift=0.004)


@pytest.fixture
def env_factory(market):
    return lambda rows: PortfolioEnv(market, TRADING, period_indices=rows)


def run(market, env_factory, mode, **overrides):
    policy = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=0)
    rows = np.arange(len(market.dates))
    log, validation, best = train(
        policy, env_factory, rows[:300], make_settings(mode, **overrides),
        tickers=market.tickers, valid_rows=rows[300:],
    )
    return policy, log, validation, best


def test_reward_modes_differ_only_in_what_each_agent_receives():
    contributions = np.array([[0.01, -0.02, 0.03], [0.0, 0.01, -0.01]])

    individual = agent_rewards(contributions, "individual")
    shared = agent_rewards(contributions, "shared")

    np.testing.assert_array_equal(individual, contributions)
    np.testing.assert_allclose(shared, [[0.02] * 3, [0.0] * 3], atol=1e-15)
    np.testing.assert_allclose(individual.sum(axis=1), shared[:, 0])
    np.testing.assert_allclose(agent_rewards(contributions[0], "shared"), [0.02] * 3)
    individual[0, 0] = 99
    assert contributions[0, 0] == 0.01
    with pytest.raises(ValueError):
        agent_rewards(contributions, "central")
    with pytest.raises(ValueError):
        agent_rewards([[np.nan, 0.0]], "shared")


def test_discounted_returns_and_standardization():
    rewards = np.array([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]])

    np.testing.assert_array_equal(discounted_returns(rewards, 0.0), rewards)
    np.testing.assert_allclose(discounted_returns(rewards, 0.5)[:, 0], [3.0, 4.0, 4.0])
    np.testing.assert_allclose(discounted_returns(rewards, 1.0)[:, 0], [7.0, 6.0, 4.0])
    with pytest.raises(ValueError):
        discounted_returns(rewards, 1.5)

    scaled = standardize_per_agent(rewards)
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled[:, 0].std(), 1)
    np.testing.assert_array_equal(scaled[:, 1], 0)  # A constant column stays finite.


def test_rollout_matches_environment_accounting(market, env_factory):
    policy = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=0)
    rows = np.arange(40, 100)

    explored = rollout(env_factory(rows), policy, explore=True)
    steps = len(explored.infos)
    assert steps > 5
    assert explored.log_prob.shape == explored.contributions.shape == (steps, N_ASSETS)
    assert explored.log_prob.requires_grad
    np.testing.assert_allclose(explored.weights.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(
        explored.contributions.sum(axis=1), [info["net_return"] for info in explored.infos]
    )
    final_equity = explored.infos[-1]["end_equity"]
    assert explored.total_return == pytest.approx(final_equity / TRADING["initial_cash"] - 1)
    assert explored.daily_equity.iloc[0] == TRADING["initial_cash"]
    assert explored.daily_equity.iloc[-1] == pytest.approx(final_equity)
    assert 0 <= explored.max_drawdown < 1

    policy.eval()
    first = rollout(env_factory(rows), policy, explore=False)
    second = rollout(env_factory(rows), policy, explore=False)
    assert first.log_prob is None
    np.testing.assert_array_equal(first.weights, second.weights)


def test_each_agent_is_updated_only_by_its_own_reward(market, env_factory):
    policy = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=0)
    episode = rollout(env_factory(np.arange(40, 100)), policy, explore=True)
    episode.contributions[:, 1:] = 0.0  # Agents 1 and 2 receive a constant individual reward.

    reinforce_loss([episode], "individual", 0.0).backward(retain_graph=True)
    assert torch.count_nonzero(policy.agents[0][0].weight.grad) > 0
    assert policy.log_std.grad[0] != 0
    assert torch.count_nonzero(policy.log_std.grad[1:]) == 0
    for agent in policy.agents[1:]:
        assert all(torch.count_nonzero(p.grad) == 0 for p in agent.parameters())

    # The shared reward reaches every agent from the same contributions.
    policy.zero_grad(set_to_none=True)
    reinforce_loss([episode], "shared", 0.0).backward()
    assert torch.count_nonzero(policy.log_std.grad) == N_ASSETS


@pytest.mark.parametrize("mode", ["shared", "individual"])
def test_training_moves_weight_to_the_rising_asset(market, env_factory, mode):
    policy, log, validation, best = run(market, env_factory, mode)

    assert log["weight_mean_0"].tail(5).mean() > 0.6
    assert log["weight_mean_0"].tail(5).mean() > log["weight_mean_0"].iloc[0] + 0.2
    policy.eval()
    learned = rollout(env_factory(np.arange(300, len(market.dates))), policy, explore=False)
    assert learned.weights[:, 0].mean() > 0.6
    assert np.isfinite(log.to_numpy()).all()
    assert validation["iteration"].tolist() == [10, 20, 30, 40]
    top = validation.sort_values(["val_cumulative_return", "val_mdd", "iteration"],
                                 ascending=[False, True, True]).iloc[0]
    assert best["iteration"] == top["iteration"]


def test_same_seed_reproduces_and_modes_share_the_first_trajectory(market, env_factory):
    first = run(market, env_factory, "shared", iterations=3)[1]
    again = run(market, env_factory, "shared", iterations=3)[1]
    individual = run(market, env_factory, "individual", iterations=3)[1]

    pd.testing.assert_frame_equal(first, again)
    # Before the first update both modes act identically: same policy, windows and noise.
    weights = [f"weight_mean_{i}" for i in range(N_ASSETS)]
    pd.testing.assert_series_equal(first.loc[0, ["episode_return", *weights]],
                                   individual.loc[0, ["episode_return", *weights]])
    assert first.loc[0, "reward_mean_agent_0"] != individual.loc[0, "reward_mean_agent_0"]
    other_seed = run(market, env_factory, "shared", iterations=3, seed=1)[1]
    assert first.loc[0, "episode_return"] != other_seed.loc[0, "episode_return"]


def test_outputs_follow_the_agreed_layout(market, env_factory, tmp_path):
    run_dir, checkpoint_dir = run_paths(
        "individual", 3, results_dir=tmp_path / "results", checkpoint_dir=tmp_path / "checkpoints"
    )
    assert run_dir == tmp_path / "results" / "train" / "individual" / "seed3"
    assert checkpoint_dir == tmp_path / "checkpoints" / "individual" / "seed3"

    policy = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=3)
    rows = np.arange(len(market.dates))
    settings = make_settings("individual", seed=3, iterations=4, eval_every=2)
    log, validation, best = train(
        policy, env_factory, rows[:300], settings, tickers=market.tickers, valid_rows=rows[300:],
        run_dir=run_dir, checkpoint_dir=checkpoint_dir, config_snapshot={"source": "test"},
    )

    saved = pd.read_csv(run_dir / "log.csv")
    assert list(saved.columns) == [
        "iteration", "episode_return",
        *(f"reward_mean_agent_{i}" for i in range(N_ASSETS)),
        *(f"weight_mean_{i}" for i in range(N_ASSETS)),
        "policy_loss", "grad_norm",
    ]
    assert saved["iteration"].tolist() == [1, 2, 3, 4]
    saved_validation = pd.read_csv(run_dir / "validation.csv")
    assert list(saved_validation.columns) == ["iteration", "val_cumulative_return", "val_mdd"]
    assert saved_validation["iteration"].tolist() == [2, 4]
    saved_config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_config["run"]["mode"] == "individual"
    assert saved_config["tickers"] == list(market.tickers)
    assert saved_config["model_selection"]["selected_iteration"] == best["iteration"]
    assert "val_cumulative_return" in saved_config["model_selection"]["rule"]

    final = StockPolicy.load(checkpoint_dir / "final.pt", expected_tickers=market.tickers)
    observation = torch.rand(N_ASSETS)
    with torch.no_grad():
        assert torch.equal(final.mean(observation), policy.mean(observation))
    StockPolicy.load(checkpoint_dir / "best.pt", expected_tickers=market.tickers)
    with pytest.raises(ValueError):
        StockPolicy.load(checkpoint_dir / "final.pt", expected_tickers=market.tickers[::-1])


def test_model_selection_and_settings_validation():
    def row(iteration, value, mdd):
        return {"iteration": iteration, "val_cumulative_return": value, "val_mdd": mdd}

    best = row(10, 0.10, 0.05)
    assert is_better(best, None)
    assert is_better(row(20, 0.11, 0.30), best)
    assert is_better(row(20, 0.10, 0.04), best)
    assert not is_better(row(20, 0.10, 0.05), best)
    assert not is_better(row(20, 0.09, 0.01), best)

    for bad in ({"mode": "central"}, {"gamma": 1.5}, {"episode_days": 5}, {"iterations": 0}):
        with pytest.raises(ValueError):
            make_settings(**{"mode": "shared", **bad})
    training = {
        "algorithm": "reinforce", "advantage_normalization": "per_agent_batch", "hidden_dim": 8,
        "learning_rate": 0.01, "gamma": 0.0, "iterations": 300, "episodes_per_update": 4,
        "episode_days": None, "eval_every": 10,
    }
    settings = TrainSettings.from_config(training, mode="shared", seed=2, iterations=5)
    assert (settings.iterations, settings.episode_days, settings.seed) == (5, None, 2)
    with pytest.raises(ValueError):
        TrainSettings.from_config({**training, "algorithm": "TBD"}, mode="shared", seed=0)


def test_log_std_bounds_hold_before_sampling_and_after_every_update(market, env_factory):
    bounds = dict(log_std_min=-0.5, log_std_max=0.25)
    rows = np.arange(len(market.dates))
    settings = make_settings("individual", iterations=5, learning_rate=0.5)

    # A resumed policy whose stored log_std is outside the bounds is projected first.
    policy = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=0, **bounds)
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([3.0, -3.0, 0.0]))
    seen = []
    sample = policy.sample

    def recording_sample(observation):
        seen.append(policy.log_std.detach().clone())
        return sample(observation)

    policy.sample = recording_sample
    train(policy, env_factory, rows[:300], settings, tickers=market.tickers)

    assert torch.equal(seen[0], torch.tensor([0.25, -0.5, 0.0]))
    for values in seen:
        assert values.min() >= -0.5 and values.max() <= 0.25
    assert policy.log_std.min() >= -0.5 and policy.log_std.max() <= 0.25

    # Without bounds the same run leaves log_std alone (projection is a no-op).
    free = StockPolicy(N_ASSETS, N_ASSETS, 4, seed=0)
    with torch.no_grad():
        free.log_std.copy_(torch.tensor([3.0, -3.0, 0.0]))
    train(free, env_factory, rows[:300], make_settings("individual", iterations=1), tickers=market.tickers)
    assert free.log_std[0] > 0.25
