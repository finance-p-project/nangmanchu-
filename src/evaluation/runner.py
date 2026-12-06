
"""Policy and checkpoint evaluation."""

import numpy as np
import torch

from src.agents import StockPolicy, scores_to_weights

from .backtest import backtest
from .metrics import evaluate_backtest


def make_policy_strategy(policy):
    """Create a deterministic strategy for a policy in eval mode."""

    parameter = next(policy.parameters())

    def strategy(obs):
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(obs),
                dtype=parameter.dtype,
                device=parameter.device,
            )

            scores = policy.mean(tensor)
            weights = scores_to_weights(scores)

        return weights.cpu().numpy().astype(float)

    return strategy


def backtest_policy(env, policy, *, period_dates=None):
    """Backtest a policy and restore its original training state."""

    # Validate ticker order when available.
    if policy.tickers is not None:
        if tuple(policy.tickers) != tuple(env.tickers):
            raise ValueError(
                "Policy ticker order does not match environment tickers."
            )

    # Preserve the original training state.
    was_training = policy.training

    try:
        policy.eval()

        strategy = make_policy_strategy(policy)

        return backtest(
            env,
            strategy,
            period_dates=period_dates,
        )

    finally:
        policy.train(was_training)



def backtest_checkpoint(
    env,
    checkpoint_path,
    *,
    period_dates=None,
):
    """Load a checkpoint and run a deterministic backtest."""

    policy = StockPolicy.load(
        checkpoint_path,
        expected_tickers=env.tickers,
    )

    return backtest_policy(
        env,
        policy,
        period_dates=period_dates,
    )


def evaluate_checkpoint(
    env,
    checkpoint_path,
    *,
    period_dates=None,
):
    """Evaluate a saved model and return metrics and records."""

    initial_value, daily_equity, trades = backtest_checkpoint(
        env,
        checkpoint_path,
        period_dates=period_dates,
    )

    metrics = evaluate_backtest(
        initial_value,
        daily_equity,
        trades,
    )

    return metrics, daily_equity, trades




def run_experiments(
    env_factory,
    modes,
    seeds,
    *,
    checkpoint_dir="checkpoints",
    checkpoint_name="best.pt",
    period_dates=None,
):
    """Evaluate the equal-weight baseline and saved policies."""

    from pathlib import Path

    import pandas as pd
    from src.strategies import equal_weights

    results = []
    equity_paths = {}
    trade_histories = {}

    # Equal-weight baseline
    env = env_factory()

    initial, equity, trades = backtest(
        env,
        lambda obs: equal_weights(len(env.tickers)),
        period_dates=period_dates,
    )

    metrics = evaluate_backtest(
        initial, equity, trades
    )

    results.append({
        "strategy": "equal_weight",
        "seed": None,
        **metrics,
    })

    equity_paths["equal_weight"] = equity
    trade_histories["equal_weight"] = trades

    # Trained policies
    for mode in modes:
        for seed in seeds:
            path = (
                Path(checkpoint_dir)
                / mode
                / f"seed{seed}"
                / checkpoint_name
            )

            if not path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found: {path}"
                )

            metrics, equity, trades = evaluate_checkpoint(
                env_factory(),
                path,
                period_dates=period_dates,
            )

            results.append({
                "strategy": mode,
                "seed": seed,
                **metrics,
            })

            key = f"{mode}_seed{seed}"
            equity_paths[key] = equity
            trade_histories[key] = trades

    return (
        pd.DataFrame(results),
        equity_paths,
        trade_histories,
    )


def summarize_experiments(results):
    """Summarize performance across seeds."""

    metric_columns = [
        "cumulative_return",
        "final_value",
        "mdd",
        "annual_vol",
        "sharpe_zero_rf",
        "turnover",
        "cost",
        "mean_hhi",
    ]

    return results.groupby("strategy")[
        metric_columns
    ].agg(["mean", "std"])




def save_experiment_results(
    results,
    equity_paths,
    trade_histories,
    output_dir,
):
    """Save evaluation results and detailed records."""

    from pathlib import Path
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Individual experiment results
    results.to_csv(
        output_dir / "seed_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Mean and standard deviation
    summary = summarize_experiments(results)

    summary.to_csv(
        output_dir / "summary.csv",
        encoding="utf-8-sig",
    )

    # Daily portfolio values
    equity_table = pd.DataFrame(equity_paths)
    equity_table.index.name = "date"

    equity_table.to_csv(
        output_dir / "equity_paths.csv",
        encoding="utf-8-sig",
    )

    # Rebalancing records
    trade_tables = []

    for name, trades in trade_histories.items():
        table = trades.copy()
        table.insert(0, "experiment", name)
        trade_tables.append(table)

    pd.concat(
        trade_tables,
        ignore_index=True,
    ).to_csv(
        output_dir / "trade_histories.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return output_dir
