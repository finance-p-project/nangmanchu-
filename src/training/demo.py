"""Synthetic market for checking the training loop before real data is connected."""

from types import SimpleNamespace

import numpy as np
import pandas as pd


def demo_market(n_assets, start, end, seed, *, drift=0.002, volatility=0.01):
    """Business-day prices where only the first asset has a positive daily drift.

    The right answer is known in advance: a working learner should move weight to
    asset 0. Returns the (dates, tickers, open, close) fields PortfolioEnv reads.
    """
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    shape = (len(dates), n_assets)
    drifts = np.zeros(n_assets)
    drifts[0] = drift
    close = 100 * np.exp(np.cumsum(drifts + rng.normal(0, volatility, shape), axis=0))
    previous_close = np.vstack([np.full((1, n_assets), 100.0), close[:-1]])
    return SimpleNamespace(
        dates=dates,
        tickers=tuple(f"D{i + 1:02}" for i in range(n_assets)),
        open=previous_close * np.exp(rng.normal(0, volatility / 5, shape)),
        close=close,
    )
