from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.data import MarketData, Observations, load_config, read_prices
from src.data.snapshot import metadata_path, save_snapshot, verify_snapshot
from src.data.sources import demo_prices


@pytest.fixture
def sample():
    prices = demo_prices(("005930", "035420"), "2023-12-20", "2024-02-14", 0)
    config = load_config()
    config["features"]["lookback_days"] = 3
    config["periods"] = {
        "train": ["2024-01-01", "2024-01-12"],
        "valid": ["2024-01-15", "2024-01-26"],
        "test": ["2024-01-29", "2024-02-14"],
    }
    return prices, config


def test_csv_round_trip_preserves_codes_order_and_values(sample, tmp_path):
    prices, _ = sample
    original_path = tmp_path / "original.csv"
    prices.to_csv(original_path, index=False)
    order = ("035420", "005930")
    market = MarketData.from_frame(read_prices(original_path), count=2, tickers=order)
    output = tmp_path / "prepared.csv"
    market.to_frame().to_csv(output, index=False)
    restored = MarketData.from_frame(read_prices(output), count=2)
    assert restored.tickers == order
    assert market.dates.equals(restored.dates)
    for field in ("open", "close", "volume", "tradable"):
        np.testing.assert_array_equal(getattr(restored, field), getattr(market, field))


@pytest.mark.parametrize("problem", ["missing", "duplicate", "negative", "first_halt", "halt_missing_price"])
def test_invalid_prices_are_rejected(sample, problem):
    prices, _ = sample
    if problem == "missing":
        prices = prices.drop(0)
        message = "Missing or invalid"
    elif problem == "duplicate":
        prices = pd.concat([prices, prices.iloc[:1]])
        message = "Duplicate"
    elif problem == "halt_missing_price":
        prices.loc[2, ["open", "close", "volume"]] = [np.nan, np.nan, 0]
        message = "invalid open"
    else:
        prices.loc[0, "volume"] = -1 if problem == "negative" else 0
        message = "invalid volume" if problem == "negative" else "preceding close"
    with pytest.raises(ValueError, match=message):
        MarketData.from_frame(prices, count=2)


def test_multiple_halt_days_hold_close_and_zero_volume_signal(sample):
    prices, config = sample
    dates = pd.to_datetime(["2024-01-15", "2024-01-16"])
    mask = prices.date.isin(dates) & prices.ticker.eq("005930")
    prices.loc[mask, "volume"] = 0
    market = MarketData.from_frame(prices, count=2)
    features = Observations(market, config)
    rows = market.dates.get_indexer(dates)
    previous_close = market.close[rows[0] - 1, 0]
    np.testing.assert_array_equal(market.close[rows, 0], previous_close)
    np.testing.assert_array_equal(market.open[rows, 0], previous_close)
    assert not market.tradable[rows, 0].any()
    assert market.tradable[rows, 1].all()
    np.testing.assert_array_equal(features.features[rows, 0, 1], 0)
    reopen = rows[-1] + 1
    volume_change = np.log1p(market.volume[reopen, 0]) - np.log1p(market.volume[rows[0] - 1, 0])
    assert features.features[reopen, 0, 1] == pytest.approx(
        np.clip((volume_change - features.mean[0, 1]) / features.scale[0, 1], -8, 8)
    )


def test_observations_ignore_execution_day_and_fit_only_on_train(sample):
    prices, config = sample
    market = MarketData.from_frame(prices, count=2)
    original = Observations(market, config)
    execution = original.indices["valid"][0]
    future = prices.date >= market.dates[execution]
    prices.loc[future, ["open", "close", "volume"]] *= 2
    updated = Observations(MarketData.from_frame(prices, count=2), config)
    weights = [0.4, 0.6]
    np.testing.assert_array_equal(original.mean, updated.mean)
    np.testing.assert_array_equal(original.scale, updated.scale)
    np.testing.assert_array_equal(original.at(execution, weights), updated.at(execution, weights))
    expected_return = np.log(market.close[execution - 1] / market.close[execution - 2])
    expected = np.clip((expected_return - original.mean[:, 0]) / original.scale[:, 0], -8, 8)
    np.testing.assert_allclose(original.at(execution, weights)[-6:-2:2], expected)
    np.testing.assert_array_equal(original.at(execution, weights)[-2:], weights)


def test_snapshot_cannot_be_overwritten_and_detects_changes(sample, tmp_path):
    prices, config = sample
    market = MarketData.from_frame(prices, count=2)
    path = tmp_path / "snapshot.csv"
    options = {
        "downloaded_at": datetime(2026, 12, 3, tzinfo=timezone.utc),
        "data_config": config["data"],
        "tickers": market.tickers,
    }
    save_snapshot(market.to_frame(), path, **options)
    verify_snapshot(path)
    recorded = metadata_path(path).read_bytes()
    with pytest.raises(FileExistsError):
        save_snapshot(market.to_frame(), path, **options)
    assert metadata_path(path).read_bytes() == recorded
    with path.open("a") as original:
        original.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_snapshot(path)


def test_observations_can_check_only_the_training_periods(sample):
    prices, config = sample
    # Prices that stop at the validation end have no test rows.
    market = MarketData.from_frame(prices[pd.to_datetime(prices["date"]) <= "2024-01-26"], count=2)
    with pytest.raises(ValueError, match="test"):
        Observations(market, config)
    observations = Observations(market, config, periods=("train", "valid"))
    assert set(observations.indices) == {"train", "valid"}
    full = Observations(MarketData.from_frame(prices, count=2), config)
    np.testing.assert_array_equal(observations.indices["valid"], full.indices["valid"])
    for periods in (("valid",), ("valid", "train")):
        with pytest.raises(ValueError):
            Observations(market, config, periods=periods)
