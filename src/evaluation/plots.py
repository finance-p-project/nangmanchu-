
"""Visualization of portfolio evaluation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_equity_paths(
    equity_paths,
    initial_value,
    output_dir,
):
    """Plot portfolio values normalized to 100."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    for name, equity in equity_paths.items():
        normalized = equity / initial_value * 100

        ax.plot(
            equity.index,
            normalized,
            label=name,
            linewidth=2 if name == "equal_weight" else 1,
        )

    ax.axhline(100, linestyle="--", color="gray")
    ax.set_title("Portfolio Performance")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (Initial = 100)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = output_dir / "equity_paths.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return path


def plot_drawdown_paths(
    equity_paths,
    initial_value,
    output_dir,
):
    """Plot percentage drawdown from previous peaks."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    for name, equity in equity_paths.items():
        values = np.concatenate([
            [initial_value],
            equity.to_numpy(dtype=float),
        ])

        peaks = np.maximum.accumulate(values)
        drawdown = (values / peaks - 1) * 100

        ax.plot(
            equity.index,
            drawdown[1:],
            label=name,
        )

    ax.set_title("Portfolio Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = output_dir / "drawdown_paths.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return path


def plot_weights(
    trades,
    tickers,
    output_dir,
    name,
):
    """Plot target weights at rebalancing dates."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        f"weight_{i}"
        for i in range(len(tickers))
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.stackplot(
        trades["date"],
        *trades[columns].to_numpy().T,
        labels=tickers,
    )

    ax.set_title(f"Target Portfolio Weights: {name}")
    ax.set_xlabel("Rebalancing Date")
    ax.set_ylabel("Target Weight")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

    fig.tight_layout()

    path = output_dir / f"weights_{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    return path
