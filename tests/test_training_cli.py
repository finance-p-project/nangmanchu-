import sys

import pandas as pd
import pytest
import yaml

from src.agents import StockPolicy
from src.data.pipeline import DEFAULT_CONFIG
from src.data.sources import demo_prices
from src.training.__main__ import load_market, main

TICKERS = ["005930", "000660", "005380", "005490"]


@pytest.fixture
def setup(tmp_path):
    prices = demo_prices(TICKERS, "2020-11-02", "2021-12-31", seed=0)
    prices_path = tmp_path / "market.csv"
    prices.to_csv(prices_path, index=False)

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["universe"]["tickers"] = TICKERS
    config["periods"] = {
        "train": ["2021-01-01", "2021-08-31"],
        "valid": ["2021-09-01", "2021-10-31"],
        "test": ["2021-11-01", "2021-12-31"],
    }
    config["trading"]["rebalance_weekday"] = 2
    config["training"].update(n_agents=4, pilot_n_assets=2, episode_days=40, eval_every=2)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return tmp_path, prices_path, config_path


def test_load_market_uses_the_configured_order(setup):
    _, prices_path, _ = setup
    market = load_market(prices_path, 2, ["005380", "005930", "000660"])
    assert market.tickers == ("005380", "005930")
    # Without a configured list the CSV order is used, keeping leading zeros.
    assert load_market(prices_path, 4, []).tickers == tuple(TICKERS)
    with pytest.raises(ValueError):
        load_market(prices_path, 3, ["005930", "000660"])


def test_real_price_run_writes_the_agreed_outputs(setup, monkeypatch, capsys):
    tmp_path, prices_path, config_path = setup
    monkeypatch.setattr(sys, "argv", [
        "train", "--prices", str(prices_path), "--config", str(config_path),
        "--pilot", "--mode", "individual", "--seed", "1", "--iterations", "4",
        "--results-dir", str(tmp_path / "results"), "--checkpoint-dir", str(tmp_path / "checkpoints"),
    ])
    main()

    run_dir = tmp_path / "results" / "train" / "individual" / "seed1"
    assert pd.read_csv(run_dir / "validation.csv")["iteration"].tolist() == [2, 4]
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["tickers"] == TICKERS[:2]
    assert saved["trading"]["rebalance_weekday"] == 2
    policy = StockPolicy.load(
        tmp_path / "checkpoints" / "individual" / "seed1" / "best.pt", expected_tickers=TICKERS[:2]
    )
    # 20 days x 2 features x 2 tickers, plus the previous weights.
    assert policy.observation_dim == 20 * 2 * 2 + 2
    assert "tickers=005930,000660" in capsys.readouterr().out


def test_unset_rebalance_weekday_is_reported(setup, monkeypatch):
    tmp_path, prices_path, config_path = setup
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["trading"]["rebalance_weekday"] = "TBD"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "train", "--prices", str(prices_path), "--config", str(config_path),
        "--mode", "shared", "--seed", "0", "--results-dir", str(tmp_path / "r"),
    ])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1


def run_individual(tmp_path, prices_path, config_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train", "--prices", str(prices_path), "--config", str(config_path),
        "--pilot", "--mode", "individual", "--seed", "0", "--iterations", "2",
        "--results-dir", str(tmp_path / "results"), "--checkpoint-dir", str(tmp_path / "checkpoints"),
    ])
    main()
    return pd.read_csv(tmp_path / "results" / "train" / "individual" / "seed0" / "validation.csv")


def test_training_reads_prices_only_through_the_validation_end(setup, monkeypatch):
    tmp_path, prices_path, config_path = setup
    expected = run_individual(tmp_path / "full", prices_path, config_path, monkeypatch)
    prices = pd.read_csv(prices_path, dtype={"ticker": str})

    # A CSV that stops at the validation end has no test rows.
    short_path = tmp_path / "short.csv"
    prices[prices["date"] <= "2021-10-31"].to_csv(short_path, index=False)
    short = run_individual(tmp_path / "short", short_path, config_path, monkeypatch)

    # A missing open inside the test period is left to the evaluation data check.
    gap_path = tmp_path / "gap.csv"
    gap = prices.copy()
    gap.loc[gap["date"] == "2021-12-15", "open"] = float("nan")
    gap.to_csv(gap_path, index=False)
    with pytest.raises(ValueError):
        load_market(gap_path, 2, TICKERS)
    with_gap = run_individual(tmp_path / "gap", gap_path, config_path, monkeypatch)

    pd.testing.assert_frame_equal(short, expected)
    pd.testing.assert_frame_equal(with_gap, expected)
