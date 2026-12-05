"""Train the per-stock agents on the synthetic demo market.

Real prices are connected through the data module once it is merged; see
src/training/README.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.agents import StockPolicy
from src.env import PortfolioEnv

from .demo import demo_market
from .rewards import MODES
from .trainer import TrainSettings, run_paths, train

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True,
                        help="Use the synthetic market (the only source until #8 is merged)")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pilot", action="store_true", help="Use the configured pilot asset count")
    parser.add_argument("--iterations", type=int, help="Override training.iterations")
    parser.add_argument("--rebalance-weekday", type=int, help="0=Mon ... 4=Fri; overrides the config")
    parser.add_argument("--results-dir", type=Path, default=Path("results/demo"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/demo"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    training, periods = config["training"], config["periods"]
    settings = TrainSettings.from_config(
        training, mode=args.mode, seed=args.seed, iterations=args.iterations
    )
    n_assets = training["pilot_n_assets"] if args.pilot else training["n_agents"]

    market = demo_market(n_assets, periods["train"][0], periods["valid"][1], seed=0)
    rows = {
        name: np.flatnonzero(
            (market.dates >= pd.Timestamp(periods[name][0]))
            & (market.dates <= pd.Timestamp(periods[name][1]))
        )
        for name in ("train", "valid")
    }

    def env_factory(period_rows):
        return PortfolioEnv(
            market,
            config["trading"],
            period_indices=period_rows,
            rebalance_weekday=args.rebalance_weekday,
        )

    # Without the data module the observation is the previous-close weight vector.
    policy = StockPolicy(n_assets, n_assets, settings.hidden_dim, seed=args.seed)
    run_dir, checkpoint_dir = run_paths(
        args.mode, args.seed, results_dir=args.results_dir, checkpoint_dir=args.checkpoint_dir
    )
    log, validation = train(
        policy,
        env_factory,
        rows["train"],
        settings,
        tickers=market.tickers,
        valid_rows=rows["valid"],
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        config_snapshot={"source": "demo", "trading": config["trading"]},
    )

    tail = log.tail(max(1, len(log) // 10))
    weights = tail[[f"weight_mean_{i}" for i in range(n_assets)]].mean().round(3).tolist()
    print(f"mode={args.mode} seed={args.seed} assets={n_assets} iterations={len(log)}")
    print(f"mean target weights over the last {len(tail)} iterations: {weights}")
    if len(validation):
        chosen = validation[validation["selected"]].iloc[0]
        print(f"best validation: iteration {int(chosen['iteration'])}, "
              f"return {chosen['cumulative_return']:.4f}, mdd {chosen['mdd']:.4f}")
    print(f"log: {run_dir / 'log.csv'}")
    print(f"checkpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()
