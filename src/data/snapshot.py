"""Freeze a prepared Yahoo data file with its collection metadata."""

import json
from contextlib import ExitStack
from hashlib import sha256


def metadata_path(path):
    return path.with_suffix(path.suffix + ".json")


def verify_snapshot(path):
    metadata = metadata_path(path)
    if metadata.exists():
        recorded = json.loads(metadata.read_text(encoding="utf-8"))
        if sha256(path.read_bytes()).hexdigest() != recorded["csv_sha256"]:
            raise ValueError(f"CSV checksum does not match snapshot metadata: {path}")


def save_snapshot(prices, path, *, downloaded_at, data_config, tickers):
    metadata = metadata_path(path)
    created = []
    try:
        # Reserve both names and clean up only files created by this invocation.
        with ExitStack() as files:
            csv_file = files.enter_context(path.open("x", encoding="utf-8", newline=""))
            created.append(path)
            metadata_file = files.enter_context(metadata.open("x", encoding="utf-8"))
            created.append(metadata)

            prices.to_csv(csv_file, index=False)
            csv_file.flush()
            json.dump({
                "downloaded_at": downloaded_at.isoformat(),
                "source": data_config["source"],
                "price_adjustment": data_config["price_adjustment"],
                "include_dividends": data_config["include_dividends"],
                "tickers": list(tickers),
                "first_date": prices["date"].min().date().isoformat(),
                "last_date": prices["date"].max().date().isoformat(),
                "csv_sha256": sha256(path.read_bytes()).hexdigest(),
            }, metadata_file, indent=2)
            metadata_file.write("\n")
    except Exception:
        for created_path in created:
            created_path.unlink(missing_ok=True)
        raise
