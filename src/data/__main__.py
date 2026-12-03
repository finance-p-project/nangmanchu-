"""Prepare a validated price CSV and check model inputs."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .pipeline import DEFAULT_CONFIG, MarketData, Observations, load_config, read_prices
from .snapshot import metadata_path, save_snapshot, verify_snapshot
from .sources import demo_prices, rank_tickers, yahoo_prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--csv", type=Path)
    source.add_argument("--rank-csv", type=Path)
    source.add_argument("--yahoo", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pilot", action="store_true", help="Use the configured pilot asset count")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    downloading = args.yahoo or args.rank_csv is not None
    try:
        config = load_config(args.config)
        key = "pilot_n_assets" if args.pilot else "n_agents"
        count = config["training"][key]
        tickers = tuple(config["universe"]["tickers"])
        if args.pilot:
            tickers = tickers[:count]

        training_start = pd.Timestamp(config["periods"]["train"][0])
        start = training_start - pd.offsets.BDay(2 * (config["features"]["lookback_days"] + 1))
        end = pd.Timestamp(config["periods"]["test"][1])

        if args.demo:
            tickers = tuple(f"S{i + 1:02}" for i in range(count))
            prices = demo_prices(tickers, start, end, config["training"]["seeds"][0])
        elif args.csv:
            verify_snapshot(args.csv)
            prices = read_prices(args.csv)
        else:
            if args.rank_csv:
                ranked = rank_tickers(args.rank_csv, count)
                if tickers and ranked != tickers:
                    raise ValueError("Ranking conflicts with the configured ticker order")
                tickers = ranked
            if len(tickers) != count:
                raise ValueError(f"Configure {count} tickers or supply a KRX ranking CSV")
            data_config = config["data"]
            if (data_config["source"], data_config["price_adjustment"], data_config["include_dividends"]) != (
                "yahoo_finance", "splits_and_dividends", True
            ):
                raise ValueError("Yahoo download requires the dividend-adjusted Yahoo data configuration")
            if args.out.exists() or metadata_path(args.out).exists():
                raise ValueError("A snapshot already exists at this path. Choose a new output path")
            prices = yahoo_prices(tickers, start, end)
            downloaded_at = datetime.now(ZoneInfo("Asia/Seoul"))

        market = MarketData.from_frame(prices, count=count, tickers=tickers)
        observations = Observations(market, config)
        if metadata_path(args.out).exists():
            raise ValueError("A snapshot already exists at this path. Choose a new output path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if downloading:
            save_snapshot(
                market.to_frame(), args.out, downloaded_at=downloaded_at,
                data_config=data_config, tickers=market.tickers,
            )
        else:
            market.to_frame().to_csv(args.out, index=False)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")

    print(f"Ticker order: {', '.join(market.tickers)}")
    for split, indices in observations.indices.items():
        first = observations.at(indices[0], np.zeros(count))
        print(f"{split}: {len(indices)} rows, observation shape {first.shape}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
