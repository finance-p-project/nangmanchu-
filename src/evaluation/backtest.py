
"""Common backtest for validation and final evaluation."""

import numpy as np
import pandas as pd


def backtest(env, strategy, *, period_dates=None):
    """Run a strategy using the common portfolio environment."""
    obs = env.reset()
    done = False

    daily_records = []
    trade_records = []
    initial_value = None

    while not done:
        weights = np.asarray(strategy(obs), dtype=float)
        obs, contributions, done, info = env.step(weights)

        if initial_value is None:
            initial_value = float(info["start_equity"])

        daily_records.append(info["daily_equity"])

        target_weights = np.asarray(
            info["target_weights"], dtype=float
        )

        trade_value = np.abs(info["trade_values"]).sum()
        turnover = trade_value / info["start_equity"]
        hhi = np.sum(target_weights ** 2)

        trade_records.append({
            "date": info["execution_date"],
            "start_equity": info["start_equity"],
            "end_equity": info["end_equity"],
            "net_return": info["net_return"],
            "cost": info["cost"],
            "trade_value": trade_value,
            "turnover": turnover,
            "hhi": hhi,
            **{
                f"weight_{i}": weight
                for i, weight in enumerate(target_weights)
            },
        })

    daily_equity = pd.concat(daily_records)

    if not daily_equity.index.is_unique:
        raise ValueError("Duplicate dates in daily equity")

    if not daily_equity.index.is_monotonic_increasing:
        raise ValueError("Daily equity dates must be ascending")

    if period_dates is not None:
        dates = pd.DatetimeIndex(period_dates).normalize()

        if dates.empty or not dates.is_unique:
            raise ValueError("Invalid evaluation dates")

        if not dates.is_monotonic_increasing:
            raise ValueError("Evaluation dates must be ascending")

        first_date = daily_equity.index[0]
        expected_dates = dates[dates >= first_date]

        if not expected_dates.equals(daily_equity.index):
            raise ValueError("Daily equity does not match evaluation dates")

        cash_dates = dates[dates < first_date]

        cash_equity = pd.Series(
            initial_value,
            index=cash_dates,
            dtype=float,
        )

        daily_equity = pd.concat(
            [cash_equity, daily_equity]
        )

    daily_equity.name = "portfolio_value"
    trades = pd.DataFrame(trade_records)

    return initial_value, daily_equity, trades
