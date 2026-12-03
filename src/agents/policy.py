"""PyTorch policy for one raw investment score per stock."""

from contextlib import nullcontext
from pathlib import Path

import torch
from torch import Tensor, nn


class StockPolicy(nn.Module):
    """Independent one-hidden-layer MLPs sharing the same observation."""

    def __init__(
        self,
        n_assets: int,
        observation_dim: int,
        hidden_dim: int,
        *,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        dimensions = (n_assets, observation_dim, hidden_dim)
        if any(type(dim) is not int or dim <= 0 for dim in dimensions):
            raise ValueError("Model dimensions must be positive integers.")

        self.n_assets, self.observation_dim, self.hidden_dim = dimensions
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

    def save(self, path: str | Path) -> None:
        """Save the model configuration and state_dict."""
        torch.save(
            {
                "config": {
                    "n_assets": self.n_assets,
                    "observation_dim": self.observation_dim,
                    "hidden_dim": self.hidden_dim,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> "StockPolicy":
        """Restore the saved parameters on map_location, retaining their dtype."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        policy = cls(**checkpoint["config"], seed=0)
        policy.load_state_dict(checkpoint["state_dict"], assign=True)
        return policy
