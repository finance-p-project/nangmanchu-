"""Optional Yahoo download, KRX ranking input, and synthetic market data."""

import re

import numpy as np
import pandas as pd


def rank_tickers(path, count):
    """Select from a fixed-date KOSPI common-stock ranking supplied by the caller."""
    ranking = pd.read_csv(path, dtype={"ticker": str, "market_cap": str})
    if not {"ticker", "market_cap"} <= set(ranking):
        raise ValueError("Ranking CSV requires ticker and market_cap")
    ranking["ticker"] = ranking["ticker"].str.strip()
    if not ranking["ticker"].str.fullmatch(r"[0-9]{6}", na=False).all():
        raise ValueError("Ranking tickers must be six-digit KRX codes")
    if ranking["ticker"].duplicated().any() or len(ranking) < count:
        raise ValueError(f"Ranking must contain at least {count} unique tickers")
    capitalization = pd.to_numeric(ranking["market_cap"].str.replace(",", "", regex=False))
    if not (np.isfinite(capitalization) & (capitalization > 0)).all():
        raise ValueError("Market caps must be finite and positive")
    ranking["market_cap"] = capitalization
    selected = ranking.sort_values(["market_cap", "ticker"], ascending=[False, True]).head(count)
    return tuple(selected["ticker"])


def yahoo_prices(tickers, start, end):
    try:
        import yfinance as yf
    except ImportError as error:
        raise ValueError("Yahoo download requires yfinance. Install it with pip install yfinance") from error

    frames = []
    for ticker in tickers:
        symbol = f"{ticker}.KS" if re.fullmatch(r"[0-9]{6}", ticker) else ticker
        history = yf.Ticker(symbol).history(
            start=start.date().isoformat(),
            end=(end + pd.Timedelta(days=1)).date().isoformat(),
            auto_adjust=True,
            actions=False,
            keepna=True,
            raise_errors=True,
        )
        if history.empty:
            raise ValueError(f"No Yahoo Finance prices for {symbol}")
        frames.append(pd.DataFrame({
            "date": history.index.tz_localize(None),
            "ticker": ticker,
            "open": history["Open"].to_numpy(),
            "close": history["Close"].to_numpy(),
            "volume": history["Volume"].to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True)


def demo_prices(tickers, start, end, seed):
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    shape = (len(dates), len(tickers))
    market = rng.normal(0.0003, 0.010, (len(dates), 1))
    close = 100 * np.exp(np.cumsum(market + rng.normal(0, 0.016, shape), axis=0))
    return pd.DataFrame({
        "date": dates.repeat(len(tickers)),
        "ticker": np.tile(tickers, len(dates)),
        "open": (close * np.exp(rng.normal(0, 0.003, shape))).ravel(),
        "close": close.ravel(),
        "volume": rng.lognormal(12, 0.5, shape).ravel(),
    })
