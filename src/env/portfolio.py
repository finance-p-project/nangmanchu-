"""Weekly, long-only portfolio simulation with self-financing trades."""

from numbers import Integral

import numpy as np
import pandas as pd


_WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI")


def _investable_equity(equity, current_values, weights, cost_rate):
    """Solve equity_after_trade + fees(equity_after_trade) = equity."""
    if cost_rate == 0:
        return equity

    # The left side increases strictly for cost_rate < 1 and weights summing to one.
    low, high = 0.0, equity
    for _ in range(60):
        middle = (low + high) / 2
        fees = cost_rate * np.abs(middle * weights - current_values).sum()
        if middle + fees > equity:
            high = middle
        else:
            low = middle
    return (low + high) / 2


class PortfolioEnv:
    """Advance from one scheduled execution open to the next open or final close.

    Market arrays use (trading day, ticker) order, as in PR #8's MarketData.
    Pass Observations.at as observation_at to use its previous-close features.
    Without that callback, observations are the previous-close portfolio weights.
    """

    def __init__(
        self,
        market,
        trading,
        *,
        period_indices=None,
        observation_at=None,
        rebalance_weekday=None,
    ):
        self.dates = pd.DatetimeIndex(market.dates).normalize()
        self.tickers = tuple(market.tickers)
        self.open = np.asarray(market.open, dtype=float)
        self.close = np.asarray(market.close, dtype=float)
        shape = (len(self.dates), len(self.tickers))
        if not all(shape) or len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Provide trading dates and distinct tickers")
        if self.dates.hasnans or not self.dates.is_monotonic_increasing or not self.dates.is_unique:
            raise ValueError("Trading dates must be unique and ascending")
        for prices in (self.open, self.close):
            if prices.shape != shape or not np.isfinite(prices).all() or (prices <= 0).any():
                raise ValueError("Open and close must contain a positive price per date and ticker")

        self.initial_cash = float(trading["initial_cash"])
        self.cost_rate = float(trading["cost_one_way"])
        if not np.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")
        if not 0 <= self.cost_rate < 1:
            raise ValueError("cost_one_way must be in [0, 1)")
        if (
            trading["rebalance"] != "weekly"
            or trading["decision_price"] != "prev_close"
            or trading["execution_price"] != "next_open"
            or not trading["long_only"]
            or trading["allow_cash"]
        ):
            raise ValueError("Use weekly, long-only, fully invested trading at the next open")

        weekday = trading["rebalance_weekday"] if rebalance_weekday is None else rebalance_weekday
        if isinstance(weekday, bool) or not isinstance(weekday, Integral) or not 0 <= weekday <= 4:
            raise ValueError("Set rebalance_weekday to 0 (Monday) through 4 (Friday)")

        rows = np.arange(len(self.dates)) if period_indices is None else np.asarray(period_indices)
        if (
            rows.ndim != 1 or rows.size == 0 or rows.dtype.kind not in "iu"
            or rows[0] < 0 or rows[0] >= len(self.dates) or rows[-1] >= len(self.dates)
            or (np.diff(rows) != 1).any()
        ):
            raise ValueError("period_indices must be a nonempty contiguous sequence of market rows")

        self._last_row = int(rows[-1])
        scheduled = pd.date_range(self.dates[0], self.dates[-1], freq=f"W-{_WEEKDAYS[weekday]}")
        execution_rows = np.unique(self.dates.searchsorted(scheduled))
        self._execution_rows = execution_rows[
            (execution_rows >= rows[0]) & (execution_rows <= self._last_row)
        ]
        if not self._execution_rows.size:
            raise ValueError("The period contains no scheduled rebalance")
        self._observation_at = observation_at
        self._cursor = None

    def reset(self):
        """Start with cash and return the observation for the first rebalance."""
        shares = np.zeros(len(self.tickers))
        obs = self._observe(int(self._execution_rows[0]), shares)
        self._shares = shares
        self._cursor = 0
        return obs

    def step(self, weights):
        """Return (next observation, net asset contributions, done, details)."""
        if self._cursor is None or self._cursor == len(self._execution_rows):
            raise RuntimeError("Call reset() before stepping a new episode")
        weights = np.asarray(weights, dtype=float)
        if (
            weights.shape != (len(self.tickers),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-6)
        ):
            raise ValueError("Provide one nonnegative target weight per ticker, summing to 1")
        weights = weights / weights.sum()

        row = int(self._execution_rows[self._cursor])
        opening = self.open[row]
        current_values = self._shares * opening
        starting_equity = self.initial_cash if self._cursor == 0 else float(current_values.sum())
        investable = _investable_equity(starting_equity, current_values, weights, self.cost_rate)
        target_values = weights * investable
        signed_trades = target_values - current_values
        fees = self.cost_rate * np.abs(signed_trades)
        shares = target_values / opening

        next_cursor = self._cursor + 1
        done = next_cursor == len(self._execution_rows)
        end_row = self._last_row if done else int(self._execution_rows[next_cursor])
        end_mark = self.close[end_row] if done else self.open[end_row]
        close_stop = end_row + int(done)
        ending_equity = float(shares @ end_mark)
        contributions = (shares * (end_mark - opening) - fees) / starting_equity
        obs = None if done else self._observe(end_row, shares)
        info = {
            "execution_date": self.dates[row],
            "end_date": self.dates[end_row],
            "end_price": "close" if done else "open",
            "tickers": self.tickers,
            "start_equity": starting_equity,
            "end_equity": ending_equity,
            "net_return": ending_equity / starting_equity - 1,
            "target_weights": weights,
            "trade_values": signed_trades,
            "cost_by_asset": fees,
            "cost": float(fees.sum()),
            "daily_equity": pd.Series(
                self.close[row:close_stop] @ shares,
                index=self.dates[row:close_stop],
                name="equity",
            ),
        }
        self._shares = shares
        self._cursor = next_cursor
        return obs, contributions, done, info

    def _observe(self, execution_row, shares):
        previous_values = shares * self.close[execution_row - 1] if execution_row else shares
        equity = previous_values.sum()
        previous_weights = previous_values / equity if equity else np.zeros_like(shares)
        if self._observation_at is None:
            return previous_weights
        return self._observation_at(execution_row, previous_weights)
