
"""Portfolio performance metrics."""

import numpy as np


def evaluate_backtest(initial_value, daily_equity, trades):
    """Calculate performance metrics from backtest results."""

    values = np.concatenate([
        [float(initial_value)],
        daily_equity.to_numpy(dtype=float)
    ])

    if not np.isfinite(values).all():
        raise ValueError("Equity values must be finite")

    if (values <= 0).any():
        raise ValueError("Equity values must be positive")

    if len(values) < 2:
        raise ValueError("Daily equity must not be empty")

    # Daily returns
    returns = values[1:] / values[:-1] - 1

    # Cumulative return
    cumulative_return = values[-1] / values[0] - 1

    # Maximum drawdown
    peak = np.maximum.accumulate(values)
    drawdown = (peak - values) / peak
    mdd = np.max(drawdown)

    # Annualized volatility
    std = (
        np.std(returns, ddof=1)
        if len(returns) > 1
        else np.nan
    )

    annual_vol = std * np.sqrt(252)

    # Sharpe ratio with zero risk-free rate
    sharpe = (
        np.mean(returns) / std * np.sqrt(252)
        if std > 0
        else np.nan
    )

    return {
        "cumulative_return": float(cumulative_return),
        "final_value": float(values[-1]),
        "mdd": float(mdd),
        "annual_vol": float(annual_vol),
        "sharpe_zero_rf": float(sharpe),
        "turnover": float(trades["turnover"].sum()),
        "cost": float(trades["cost"].sum()),
        "mean_hhi": float(trades["hhi"].mean()),
    }
