"""Train the per-stock agents on real prices or on the synthetic demo market.

Real prices come from a CSV prepared by the data module (python -m src.data).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents import StockPolicy
from src.data import MarketData, Observations, load_config, read_prices
from src.data.snapshot import verify_snapshot
from src.env import PortfolioEnv

from .demo import demo_market
from .rewards import MODES
from .trainer import TrainSettings, run_paths, train

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


TRAINING_PERIODS = ("train", "valid")


def load_market(path, n_assets, configured_tickers, *, end=None):
    """Read a data-module CSV in the configured ticker order (first n_assets).

    The checksum covers the whole file. With ``end`` only rows up to that date are
    checked and kept, so later evaluation prices cannot stop a training run.
    """
    verify_snapshot(path)
    prices = read_prices(path)
    if end is not None:
        prices = prices[pd.to_datetime(prices["date"]) <= pd.Timestamp(end)]
    tickers = tuple(str(ticker) for ticker in configured_tickers or ())
    if not tickers:
        # Fall back to the CSV order, as MarketData does without a ticker list.
        tickers = tuple(prices["ticker"].astype(str).str.strip().unique())
    if len(tickers) < n_assets:
        raise ValueError(f"Need {n_assets} tickers, found {len(tickers)}")
    return MarketData.from_frame(prices, count=n_assets, tickers=tickers[:n_assets])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prices", type=Path, help="Price CSV from python -m src.data")
    source.add_argument("--demo", action="store_true", help="Use the synthetic market")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pilot", action="store_true", help="Use the configured pilot asset count")
    parser.add_argument("--iterations", type=int, help="Override training.iterations")
    parser.add_argument("--rebalance-weekday", type=int, help="0=Mon ... 4=Fri; overrides the config")
    parser.add_argument("--results-dir", type=Path, help="Default: results (demo: results/demo)")
    parser.add_argument("--checkpoint-dir", type=Path, help="Default: checkpoints (demo: checkpoints/demo)")
    args = parser.parse_args()

    config = load_config(args.config)
    training, periods = config["training"], config["periods"]
    settings = TrainSettings.from_config(
        training, mode=args.mode, seed=args.seed, iterations=args.iterations
    )
    n_assets = training["pilot_n_assets"] if args.pilot else training["n_agents"]
    prefix = Path("demo") if args.demo else Path()
    results_dir = args.results_dir or Path("results") / prefix
    checkpoint_dir = args.checkpoint_dir or Path("checkpoints") / prefix

    if args.demo:
        # Without the data module the observation is the previous-close weight vector.
        market = demo_market(n_assets, periods["train"][0], periods["valid"][1], seed=0)
        rows = {
            name: np.flatnonzero(
                (market.dates >= pd.Timestamp(periods[name][0]))
                & (market.dates <= pd.Timestamp(periods[name][1]))
            )
            for name in ("train", "valid")
        }
        observation_at, observation_dim = None, n_assets
        snapshot = {"source": "demo"}
    else:
        try:
            # Training needs the lookback rows before train through the end of valid.
            market = load_market(
                args.prices, n_assets, config["universe"]["tickers"], end=periods["valid"][1]
            )
            observations = Observations(market, config, periods=TRAINING_PERIODS)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"Could not prepare market data: {error}\n")
        rows = observations.indices
        observation_at, observation_dim = observations.at, observations.size
        snapshot = {"source": "prices", "prices": args.prices.as_posix(), "periods": periods}

    weekday = config["trading"]["rebalance_weekday"]
    if args.rebalance_weekday is not None:
        weekday = args.rebalance_weekday

    def env_factory(period_rows):
        return PortfolioEnv(
            market,
            config["trading"],
            period_indices=period_rows,
            observation_at=observation_at,
            rebalance_weekday=weekday,
        )

    try:
        env_factory(rows["valid"])
    except ValueError as error:
        parser.exit(1, f"Could not build the trading environment: {error}\n")

    policy = StockPolicy(n_assets, observation_dim, settings.hidden_dim, seed=args.seed)
    run_dir, run_checkpoint_dir = run_paths(
        args.mode, args.seed, results_dir=results_dir, checkpoint_dir=checkpoint_dir
    )
    log, _, best = train(
        policy,
        env_factory,
        rows["train"],
        settings,
        tickers=market.tickers,
        valid_rows=rows["valid"],
        run_dir=run_dir,
        checkpoint_dir=run_checkpoint_dir,
        config_snapshot={
            **snapshot,
            "trading": {**config["trading"], "rebalance_weekday": weekday},
        },
    )

    tail = log.tail(max(1, len(log) // 10))
    weights = tail[[f"weight_mean_{i}" for i in range(n_assets)]].mean().round(3).tolist()
    print(f"mode={args.mode} seed={args.seed} tickers={','.join(market.tickers)} iterations={len(log)}")
    print(f"mean target weights over the last {len(tail)} iterations: {weights}")
    if best is not None:
        print(f"best validation: iteration {best['iteration']}, "
              f"return {best['val_cumulative_return']:.4f}, mdd {best['val_mdd']:.4f}")
    print(f"log: {run_dir / 'log.csv'}")
    print(f"checkpoints: {run_checkpoint_dir}")


if __name__ == "__main__":
    main()
