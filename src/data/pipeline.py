"""Shared market arrays and observations for portfolio experiments."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
FIELDS = ("open", "close", "volume")
PERIODS = ("train", "valid", "test")


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def read_prices(path):
    return pd.read_csv(path, dtype={"ticker": str}, float_precision="round_trip")


@dataclass(frozen=True)
class MarketData:
    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    open: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    @classmethod
    def from_frame(cls, prices, *, count, tickers=()):
        columns = ["date", "ticker", *FIELDS]
        if missing := set(columns) - set(prices):
            raise ValueError(f"Missing price columns: {sorted(missing)}")
        prices = prices.loc[:, columns].copy()
        prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
        prices["ticker"] = prices["ticker"].astype("string").str.strip()
        if prices["date"].isna().any() or prices["ticker"].fillna("").eq("").any():
            raise ValueError("Date and ticker are required for every price row")
        if prices.duplicated(["date", "ticker"]).any():
            raise ValueError("Duplicate date/ticker rows")

        available = set(prices["ticker"])
        order = tuple(tickers) or tuple(prices["ticker"].unique())
        if len(order) != count or len(set(order)) != count:
            raise ValueError(f"Expected {count} distinct tickers")
        if missing_tickers := set(order) - available:
            raise ValueError(f"Missing prices for tickers: {sorted(missing_tickers)}")

        prices = prices[prices["ticker"].isin(order)]
        panels = prices.pivot(index="date", columns="ticker", values=list(FIELDS)).sort_index()
        arrays = [panels[field].reindex(columns=order).to_numpy(dtype=float) for field in FIELDS]
        opens, closes, volume = arrays
        for field, values in zip(FIELDS, arrays):
            invalid = values < 0 if field == "volume" else values <= 0
            bad = np.argwhere(~np.isfinite(values) | invalid)
            if bad.size:
                day, asset = bad[0]
                raise ValueError(f"Missing or invalid {field}: {panels.index[day].date()} {order[asset]}")

        halted = volume == 0
        if halted[0].any():
            raise ValueError("A first-row trading halt has no preceding close")
        marked_closes = pd.DataFrame(closes).mask(halted).ffill().to_numpy()
        opens = np.where(halted, marked_closes, opens)
        return cls(panels.index, order, opens, marked_closes, volume)

    @property
    def tradable(self):
        """Per-day, per-ticker execution mask in the market array order."""
        return self.volume > 0

    def to_frame(self):
        return pd.DataFrame({
            "date": self.dates.repeat(len(self.tickers)),
            "ticker": np.tile(self.tickers, len(self.dates)),
            **{field: getattr(self, field).ravel() for field in FIELDS},
        })


class Observations:
    def __init__(self, market, config, *, periods=PERIODS):
        """``periods`` limits the checked periods, e.g. ("train", "valid") for training."""
        self.market = market
        self.lookback = int(config["features"]["lookback_days"])
        if self.lookback < 1 or config["features"]["normalization"] != "train_only":
            raise ValueError("Expected a positive lookback and train_only normalization")
        periods = tuple(periods)
        if "train" not in periods or periods != tuple(name for name in PERIODS if name in periods):
            raise ValueError(f"periods must include train and follow the order {PERIODS}")

        self.indices = {}
        previous_end = None
        for name in periods:
            start, end = map(pd.Timestamp, config["periods"][name])
            if start > end or (previous_end is not None and start <= previous_end):
                raise ValueError("Periods must be ordered and nonoverlapping")
            indices = np.flatnonzero((market.dates >= start) & (market.dates <= end))
            if indices.size == 0:
                raise ValueError(f"No market rows in {name} period")
            if indices[0] <= self.lookback:
                raise ValueError(f"Need {self.lookback + 1} prior trading rows before {name}")
            self.indices[name] = indices
            previous_end = end

        # Carry forward the last traded volume to avoid halt/reopening spikes.
        tradable = market.tradable
        traded_volume = pd.DataFrame(market.volume).where(tradable).ffill().to_numpy()
        changes = np.stack([
            np.diff(np.log(market.close), axis=0),
            np.diff(np.log1p(traded_volume), axis=0),
        ], axis=-1)
        # Each change is dated by the later close. Row zero has no prior close.
        train = changes[self.indices["train"] - 1]
        self.mean = train.mean(axis=0)
        self.scale = train.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        normalized = np.clip((changes - self.mean) / self.scale, -8, 8)
        normalized[..., 1][~tradable[1:]] = 0.0
        self.features = np.concatenate([
            np.full((1, *self.mean.shape), np.nan),
            normalized,
        ])

    @property
    def size(self):
        return (self.lookback * self.features.shape[-1] + 1) * len(self.market.tickers)

    def at(self, execution_index, previous_weights):
        """Flatten (lookback, ticker, feature), then append previous-close weights."""
        if not self.lookback < execution_index < len(self.market.dates):
            raise IndexError("Execution row is out of range or lacks prior history")
        weights = np.asarray(previous_weights, dtype=float)
        if weights.shape != (len(self.market.tickers),) or not np.isfinite(weights).all():
            raise ValueError("Provide one finite previous-close weight per ticker")
        history = self.features[execution_index - self.lookback:execution_index]
        return np.concatenate([history.ravel(), weights])
