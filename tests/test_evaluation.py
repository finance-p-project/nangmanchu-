
"""Tests for the portfolio evaluation module."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.env import PortfolioEnv
from src.agents import StockPolicy
from src.evaluation.backtest import backtest
from src.evaluation.metrics import evaluate_backtest
from src.evaluation.runner import (
    backtest_policy,
    backtest_checkpoint,
)


def make_env():
    market = SimpleNamespace(
        dates=pd.to_datetime([
            "2025-01-03",
            "2025-01-06",
            "2025-01-07",
            "2025-01-14",
            "2025-01-15",
        ]),
        tickers=("B", "C", "A"),
        open=np.array([
            [100, 100, 100],
            [100, 100, 100],
            [104, 96, 100],
            [110, 90, 100],
            [120, 83, 100],
        ], dtype=float),
        close=np.array([
            [100, 100, 100],
            [102, 97, 100],
            [105, 95, 100],
            [112, 88, 100],
            [121, 81, 100],
        ], dtype=float),
    )

    trading = {
        "initial_cash": 303,
        "cost_one_way": 0.01,
        "rebalance": "weekly",
        "rebalance_weekday": 0,
        "decision_price": "prev_close",
        "execution_price": "next_open",
        "long_only": True,
        "allow_cash": False,
    }

    return PortfolioEnv(market, trading)


def equal_strategy(obs):
    return np.full(3, 1 / 3)


def test_equal_weight_backtest():
    env = make_env()

    initial, equity, trades = backtest(
        env, equal_strategy
    )

    metrics = evaluate_backtest(
        initial, equity, trades
    )

    assert initial == 303
    assert len(equity) == 4
    assert len(trades) == 2

    assert metrics["final_value"] == pytest.approx(
        299.799331
    )

    assert metrics["cumulative_return"] == pytest.approx(
        equity.iloc[-1] / 303 - 1
    )

    assert metrics["mdd"] == pytest.approx(
        4 / 303
    )

    assert metrics["mean_hhi"] == pytest.approx(
        1 / 3
    )

    assert metrics["cost"] == pytest.approx(
        3.200669
    )

    assert metrics["turnover"] == pytest.approx(
        1.056989
    )


def test_cash_before_first_trade():
    env = make_env()

    initial, equity, trades = backtest(
        env,
        equal_strategy,
        period_dates=env.dates,
    )

    assert len(equity) == 5
    assert equity.iloc[0] == initial
    assert equity.iloc[1] == pytest.approx(299)

    pd.testing.assert_index_equal(
        equity.index,
        env.dates,
    )


def test_policy_is_deterministic():
    policy = StockPolicy(
        3, 3, 4, seed=0
    )

    first = backtest_policy(make_env(), policy)
    second = backtest_policy(make_env(), policy)

    pd.testing.assert_series_equal(
        first[1], second[1]
    )

    pd.testing.assert_frame_equal(
        first[2], second[2]
    )


def test_checkpoint_backtest(tmp_path):
    env = make_env()

    policy = StockPolicy(
        3, 3, 4, seed=0
    )

    path = tmp_path / "model.pt"

    policy.save(
        path,
        tickers=env.tickers,
    )

    original = backtest_policy(env, policy)

    restored = backtest_checkpoint(
        make_env(),
        path,
    )

    pd.testing.assert_series_equal(
        original[1], restored[1]
    )

    pd.testing.assert_frame_equal(
        original[2], restored[2]
    )




def test_run_experiments(tmp_path):
    from src.evaluation.runner import (
        run_experiments,
        summarize_experiments,
    )

    modes = ["individual", "shared"]
    seeds = [0, 1]

    # Create temporary checkpoints.
    for mode in modes:
        for seed in seeds:
            folder = tmp_path / mode / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)

            policy = StockPolicy(3, 3, 4, seed=seed)

            policy.save(
                folder / "best.pt",
                tickers=make_env().tickers,
            )

    # Run all strategies.
    results, equity_paths, trade_histories = run_experiments(
        make_env,
        modes,
        seeds,
        checkpoint_dir=tmp_path,
        period_dates=make_env().dates,
    )

    assert len(results) == 5
    assert len(equity_paths) == 5
    assert len(trade_histories) == 5

    assert set(results["strategy"]) == {
        "equal_weight",
        "individual",
        "shared",
    }

    assert equity_paths["equal_weight"].iloc[0] == 303

    # Check aggregation across seeds.
    summary = summarize_experiments(results)

    assert len(summary) == 3

    individual = results[
        results["strategy"] == "individual"
    ]["cumulative_return"]

    assert summary.loc[
        "individual", ("cumulative_return", "mean")
    ] == pytest.approx(individual.mean())

    assert summary.loc[
        "individual", ("cumulative_return", "std")
    ] == pytest.approx(individual.std())

    assert np.isnan(
        summary.loc[
            "equal_weight", ("cumulative_return", "std")
        ]
    )


def test_missing_checkpoint(tmp_path):
    from src.evaluation.runner import run_experiments

    with pytest.raises(FileNotFoundError):
        run_experiments(
            make_env,
            ["individual"],
            [0],
            checkpoint_dir=tmp_path,
        )




def test_save_results_and_plots(tmp_path):
    from src.evaluation import (
        run_experiments,
        save_experiment_results,
    )

    import matplotlib
    matplotlib.use("Agg")

    from src.evaluation.plots import (
        plot_equity_paths,
        plot_drawdown_paths,
        plot_weights,
    )

    env = make_env()

    results, equity_paths, trade_histories = run_experiments(
        make_env,
        modes=[],
        seeds=[],
        period_dates=env.dates,
    )

    output_dir = tmp_path / "evaluation"

    save_experiment_results(
        results,
        equity_paths,
        trade_histories,
        output_dir,
    )

    for filename in [
        "seed_results.csv",
        "summary.csv",
        "equity_paths.csv",
        "trade_histories.csv",
    ]:
        path = output_dir / filename

        assert path.is_file()
        assert path.stat().st_size > 0

    saved_results = pd.read_csv(
        output_dir / "seed_results.csv"
    )

    assert len(saved_results) == 1
    assert saved_results.iloc[0]["strategy"] == "equal_weight"

    paths = [
        plot_equity_paths(
            equity_paths,
            env.initial_cash,
            output_dir,
        ),
        plot_drawdown_paths(
            equity_paths,
            env.initial_cash,
            output_dir,
        ),
        plot_weights(
            trade_histories["equal_weight"],
            env.tickers,
            output_dir,
            "equal_weight",
        ),
    ]

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0




def test_policy_training_state_restored():
    policy = StockPolicy(3, 3, 4, seed=0)

    # Restore training mode after evaluation.
    policy.train()

    backtest_policy(make_env(), policy)

    assert policy.training is True

    # Preserve eval mode if already in eval mode.
    policy.eval()

    backtest_policy(make_env(), policy)

    assert policy.training is False


def test_policy_training_state_restored_on_error(monkeypatch):
    policy = StockPolicy(3, 3, 4, seed=0)
    policy.train()

    def failing_mean(obs):
        assert policy.training is False
        raise RuntimeError("Evaluation failed")

    monkeypatch.setattr(policy, "mean", failing_mean)

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        backtest_policy(make_env(), policy)

    assert policy.training is True


def test_policy_ticker_order_mismatch():
    policy = StockPolicy(3, 3, 4, seed=0)

    env = make_env()

    policy.tickers = tuple(reversed(env.tickers))

    with pytest.raises(ValueError, match="ticker order"):
        backtest_policy(env, policy)


def test_policy_ticker_order_match():
    policy = StockPolicy(3, 3, 4, seed=0)

    env = make_env()

    policy.tickers = tuple(env.tickers)

    initial, equity, trades = backtest_policy(env, policy)

    assert initial == 303
    assert len(equity) == 4
    assert len(trades) == 2
