"""PyTorch policy for one raw investment score per stock."""

from collections.abc import Sequence
from contextlib import nullcontext
from math import isfinite
from numbers import Real
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.distributions import Normal


CHECKPOINT_VERSION = 2


def _finite_real(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real numbers.")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must contain finite real numbers.") from error
    if not isfinite(result):
        raise ValueError(f"{name} must contain finite real numbers.")
    return result


class StockPolicy(nn.Module):
    """Independent one-hidden-layer MLPs sharing the same observation."""

    def __init__(
        self,
        n_assets: int,
        observation_dim: int,
        hidden_dim: int,
        *,
        seed: int | None = None,
        log_std_init: float | Sequence[float] = 0.0,
        log_std_min: float | None = None,
        log_std_max: float | None = None,
    ) -> None:
        super().__init__()
        dimensions = (n_assets, observation_dim, hidden_dim)
        if any(type(dim) is not int or dim <= 0 for dim in dimensions):
            raise ValueError("Model dimensions must be positive integers.")

        self.n_assets, self.observation_dim, self.hidden_dim = dimensions
        initial = (
            log_std_init
            if isinstance(log_std_init, Sequence) and not isinstance(log_std_init, (str, bytes))
            else (log_std_init,) * n_assets
        )
        if len(initial) != n_assets:
            raise ValueError(f"log_std_init must be a scalar or contain {n_assets} values.")
        self.log_std_init = tuple(_finite_real(value, "log_std_init") for value in initial)
        self.log_std_min = None if log_std_min is None else _finite_real(log_std_min, "log_std_min")
        self.log_std_max = None if log_std_max is None else _finite_real(log_std_max, "log_std_max")
        if (
            self.log_std_min is not None
            and self.log_std_max is not None
            and self.log_std_min >= self.log_std_max
        ):
            raise ValueError("log_std_min must be less than log_std_max.")
        if (
            (self.log_std_min is not None and min(self.log_std_init) < self.log_std_min)
            or (self.log_std_max is not None and max(self.log_std_init) > self.log_std_max)
        ):
            raise ValueError("log_std_init must be within the configured bounds.")
        configured_values = [*self.log_std_init]
        configured_values.extend(
            bound for bound in (self.log_std_min, self.log_std_max) if bound is not None
        )
        variance = torch.tensor(configured_values, device="cpu").exp().square()
        if not (torch.isfinite(variance) & (variance > 0)).all():
            raise ValueError("Exploration settings must give finite, positive variance in the model dtype.")

        self.tickers: tuple[str, ...] | None = None
        rng_context = torch.random.fork_rng(devices=[]) if seed is not None else nullcontext()
        with rng_context:
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
            self.agents = nn.ModuleList(
                nn.Sequential(
                    nn.Linear(observation_dim, hidden_dim, device="cpu"),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1, device="cpu"),
                )
                for _ in range(n_assets)
            )
        self.log_std = nn.Parameter(self.agents[0][0].weight.new_tensor(self.log_std_init))

    def forward(self, observation: Tensor) -> Tensor:
        """Map (obs_dim,) or (batch, obs_dim) to (..., n_assets)."""
        if observation.ndim not in (1, 2) or observation.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected shape ({self.observation_dim},) "
                f"or (batch, {self.observation_dim})."
            )
        if not observation.is_floating_point() or not torch.isfinite(observation).all():
            raise ValueError("Expected finite floating-point observations.")

        scores = torch.cat([agent(observation) for agent in self.agents], dim=-1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Policy produced non-finite scores.")
        return scores

    def mean(self, observation: Tensor) -> Tensor:
        """Return deterministic scores in agent order."""
        return self(observation)

    def sample(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        """Return sampled scores and their per-agent log probabilities."""
        means = self.mean(observation)
        log_std = self.log_std
        # Use constant branches at the limits to define the boundary gradient.
        if self.log_std_min is not None:
            log_std = torch.where(log_std <= self.log_std_min, self.log_std_min, log_std)
        if self.log_std_max is not None:
            log_std = torch.where(log_std >= self.log_std_max, self.log_std_max, log_std)
        std = log_std.exp()
        variance = std.square()
        if not (torch.isfinite(variance) & (variance > 0)).all():
            raise FloatingPointError("Policy variances must be finite and positive.")
        distribution = Normal(means, std)
        scores = distribution.sample()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Policy sampled non-finite scores.")
        log_prob = distribution.log_prob(scores)
        if not torch.isfinite(log_prob).all():
            raise FloatingPointError("Policy produced non-finite log probabilities.")
        return scores, log_prob

    def _validate_tickers(self, tickers: Sequence[str] | None) -> tuple[str, ...]:
        if tickers is None or isinstance(tickers, (str, bytes)) or not isinstance(tickers, Sequence):
            raise ValueError("Provide tickers as an ordered sequence.")
        order = tuple(tickers)
        if len(order) != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} tickers.")
        if any(not isinstance(ticker, str) or not ticker or ticker.strip() != ticker for ticker in order):
            raise ValueError("Tickers must be non-empty strings without surrounding whitespace.")
        if len(set(order)) != len(order):
            raise ValueError("Tickers must be unique.")
        return order

    def save(self, path: str | Path, *, tickers: Sequence[str] | None = None) -> None:
        """Save the model, using the supplied or previously restored ticker order."""
        order = self._validate_tickers(self.tickers if tickers is None else tickers)
        if self.tickers is not None and order != self.tickers:
            raise ValueError("Ticker order does not match the model's checkpoint order.")
        torch.save(
            {
                "format_version": CHECKPOINT_VERSION,
                "tickers": list(order),
                "config": {
                    "n_assets": self.n_assets,
                    "observation_dim": self.observation_dim,
                    "hidden_dim": self.hidden_dim,
                    "log_std_init": list(self.log_std_init),
                    "log_std_min": self.log_std_min,
                    "log_std_max": self.log_std_max,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )
        self.tickers = order

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        expected_tickers: Sequence[str] | None = None,
    ) -> "StockPolicy":
        """Restore parameters and optionally verify order against environment tickers."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        policy = cls(**checkpoint["config"], seed=0)
        state_dict = checkpoint["state_dict"]
        if "format_version" not in checkpoint:
            if expected_tickers is not None:
                raise ValueError("Legacy checkpoint has no ticker order to verify.")
            state_dict.setdefault(
                "log_std", state_dict["agents.0.0.weight"].new_zeros(policy.n_assets)
            )
        else:
            if checkpoint["format_version"] not in (1, CHECKPOINT_VERSION):
                raise ValueError("Unsupported policy checkpoint version.")
            policy.tickers = policy._validate_tickers(checkpoint.get("tickers"))
            if expected_tickers is not None:
                expected = policy._validate_tickers(expected_tickers)
                if expected != policy.tickers:
                    raise ValueError("Checkpoint ticker order does not match expected tickers.")
        policy.load_state_dict(state_dict, assign=True)
        return policy
