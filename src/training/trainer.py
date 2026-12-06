"""REINFORCE training loop for the per-stock agents.

Both strategies run exactly this code. They differ only in the ``mode`` handed to
``agent_rewards``; the environment, policy, sampling, episode windows, update rule and
advantage scaling are identical.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.agents import scores_to_weights
from src.evaluation import backtest_policy, evaluate_backtest

from .rewards import MODES, agent_rewards, discounted_returns, standardize_per_agent

MIN_EPISODE_DAYS = 10  # Two trading weeks always contain a scheduled rebalance.
VALIDATION_COLUMNS = ["iteration", "val_cumulative_return", "val_mdd"]
SELECTION_RULE = "max val_cumulative_return, then min val_mdd, then earliest iteration"


@dataclass(frozen=True)
class TrainSettings:
    mode: str
    seed: int
    hidden_dim: int
    learning_rate: float
    gamma: float
    iterations: int
    episodes_per_update: int
    episode_days: int | None
    eval_every: int

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 <= self.gamma <= 1 or self.learning_rate <= 0:
            raise ValueError("Use gamma in [0, 1] and a positive learning_rate")
        if min(self.hidden_dim, self.iterations, self.episodes_per_update, self.eval_every) < 1:
            raise ValueError("hidden_dim, iterations, episodes_per_update and eval_every must be >= 1")
        if self.episode_days is not None and self.episode_days < MIN_EPISODE_DAYS:
            raise ValueError(f"episode_days must be null or at least {MIN_EPISODE_DAYS}")

    @classmethod
    def from_config(cls, training, *, mode, seed, **overrides):
        """Read the ``training`` section of configs/default.yaml."""
        if training["algorithm"] != "reinforce":
            raise ValueError("This trainer implements training.algorithm: reinforce")
        if training["advantage_normalization"] != "per_agent_batch":
            raise ValueError("This trainer implements advantage_normalization: per_agent_batch")
        names = ("hidden_dim", "learning_rate", "gamma", "iterations",
                 "episodes_per_update", "episode_days", "eval_every")
        values = {name: training[name] for name in names}
        values.update({name: value for name, value in overrides.items() if value is not None})
        return cls(mode=mode, seed=seed, **values)


@dataclass
class Rollout:
    log_prob: torch.Tensor | None  # (steps, n_assets), attached to the policy graph
    contributions: np.ndarray      # (steps, n_assets)
    weights: np.ndarray            # (steps, n_assets)
    infos: list

    @property
    def total_return(self):
        """Net-of-cost portfolio return over the whole episode."""
        return float(np.prod([1 + info["net_return"] for info in self.infos]) - 1)

    @property
    def daily_equity(self):
        """Initial equity followed by each day's closing equity, for drawdown."""
        start = pd.Series([self.infos[0]["start_equity"]], index=["start"])
        return pd.concat([start, *(info["daily_equity"] for info in self.infos)])

    @property
    def max_drawdown(self):
        equity = self.daily_equity.to_numpy(dtype=float)
        return float((1 - equity / np.maximum.accumulate(equity)).max())


def rollout(env, policy, *, explore):
    """Run one episode. Sample scores when exploring, otherwise use the mean scores."""
    parameter = next(policy.parameters())
    log_probs, contributions, weights, infos = [], [], [], []
    observation, done = env.reset(), False
    while not done:
        tensor = torch.as_tensor(np.asarray(observation), dtype=parameter.dtype, device=parameter.device)
        if explore:
            scores, log_prob = policy.sample(tensor)
            log_probs.append(log_prob)
        else:
            with torch.no_grad():
                scores = policy.mean(tensor)
        target = scores_to_weights(scores).detach().cpu().numpy().astype(float)
        observation, step_contributions, done, info = env.step(target)
        contributions.append(step_contributions)
        weights.append(target)
        infos.append(info)
    return Rollout(
        torch.stack(log_probs) if explore else None,
        np.stack(contributions),
        np.stack(weights),
        infos,
    )


def reinforce_loss(rollouts, mode, gamma):
    """-mean(log_prob * advantage), with one advantage column per agent."""
    log_prob = torch.cat([episode.log_prob for episode in rollouts])
    returns = np.concatenate([
        discounted_returns(agent_rewards(episode.contributions, mode), gamma)
        for episode in rollouts
    ])
    advantage = torch.as_tensor(
        standardize_per_agent(returns), dtype=log_prob.dtype, device=log_prob.device
    )
    return -(log_prob * advantage).mean()


def is_better(candidate, best):
    """Higher validation return wins, then lower drawdown, then the earlier iteration."""
    if best is None:
        return True
    return (candidate["val_cumulative_return"], -candidate["val_mdd"]) > (
        best["val_cumulative_return"], -best["val_mdd"]
    )


def _write_yaml(path, content):
    path.write_text(yaml.safe_dump(content, allow_unicode=True, sort_keys=False), encoding="utf-8")


def run_paths(mode, seed, *, results_dir="results", checkpoint_dir="checkpoints"):
    """Agreed locations: results/train/{mode}/seed{n} and checkpoints/{mode}/seed{n}."""
    name = Path(mode) / f"seed{seed}"
    return Path(results_dir) / "train" / name, Path(checkpoint_dir) / name


def train(
    policy,
    env_factory,
    train_rows,
    settings,
    *,
    tickers,
    valid_rows=None,
    run_dir=None,
    checkpoint_dir=None,
    config_snapshot=None,
):
    """Train ``policy`` in place and return ``(log, validation, best)``.

    ``best`` is the selected validation row as a dict, or None without validation.

    env_factory(rows) must build a fresh environment over the contiguous market ``rows``.
    Episode windows come from a NumPy generator seeded with ``settings.seed``, so both
    reward modes see the same windows in the same order.
    """
    train_rows = np.asarray(train_rows)
    days = settings.episode_days
    if days is not None and days > len(train_rows):
        raise ValueError("episode_days exceeds the training period")
    n_assets = len(tickers)

    torch.manual_seed(settings.seed)
    windows = np.random.default_rng(settings.seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings.learning_rate)
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        snapshot = {"run": asdict(settings), "tickers": list(tickers), **(config_snapshot or {})}
        _write_yaml(run_dir / "config.yaml", snapshot)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log, validation, best = [], [], None
    for iteration in range(1, settings.iterations + 1):
        policy.train()
        episodes = []
        for _ in range(settings.episodes_per_update):
            rows = train_rows
            if days is not None:
                start = int(windows.integers(0, len(train_rows) - days + 1))
                rows = train_rows[start:start + days]
            episodes.append(rollout(env_factory(rows), policy, explore=True))

        loss = reinforce_loss(episodes, settings.mode, settings.gamma)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"))
        optimizer.step()

        rewards = np.concatenate([agent_rewards(e.contributions, settings.mode) for e in episodes])
        weights = np.concatenate([e.weights for e in episodes])
        log.append({
            "iteration": iteration,
            "episode_return": float(np.mean([e.total_return for e in episodes])),
            **{f"reward_mean_agent_{i}": rewards[:, i].mean() for i in range(n_assets)},
            **{f"weight_mean_{i}": weights[:, i].mean() for i in range(n_assets)},
            "policy_loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
        })

        last = iteration == settings.iterations
        if valid_rows is not None and (iteration % settings.eval_every == 0 or last):
            # Same backtest and metrics as the final evaluation (#7); restores train mode.
            # period_dates records the days before the first rebalance as initial cash.
            valid_env = env_factory(np.asarray(valid_rows))
            metrics = evaluate_backtest(*backtest_policy(
                valid_env, policy, period_dates=valid_env.dates[np.asarray(valid_rows)]
            ))
            result = {
                "iteration": iteration,
                "val_cumulative_return": metrics["cumulative_return"],
                "val_mdd": metrics["mdd"],
            }
            validation.append(result)
            if is_better(result, best):
                best = result
                if checkpoint_dir is not None:
                    policy.save(checkpoint_dir / "best.pt", tickers=tickers)

    if checkpoint_dir is not None:
        policy.save(checkpoint_dir / "final.pt", tickers=tickers)
    log = pd.DataFrame(log)
    validation = pd.DataFrame(validation, columns=VALIDATION_COLUMNS)
    if run_dir is not None:
        log.to_csv(run_dir / "log.csv", index=False)
        if valid_rows is not None:
            validation.to_csv(run_dir / "validation.csv", index=False)
            snapshot["model_selection"] = {"rule": SELECTION_RULE, "selected_iteration": best["iteration"]}
            _write_yaml(run_dir / "config.yaml", snapshot)
    return log, validation, best
