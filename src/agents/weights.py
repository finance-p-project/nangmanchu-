"""Shared conversion from investment scores to portfolio weights."""

import torch
from torch import Tensor


def scores_to_weights(scores: Tensor) -> Tensor:
    """Apply softmax once over the last axis of a vector or batch of scores."""
    if not isinstance(scores, Tensor) or not scores.is_floating_point():
        raise TypeError("scores must be a floating-point PyTorch Tensor.")
    if scores.ndim not in (1, 2) or scores.shape[-1] == 0:
        raise ValueError(
            "scores must have shape (n_assets,) or (batch_size, n_assets) with n_assets > 0."
        )
    if not torch.isfinite(scores).all():
        raise ValueError("scores must be finite; NaN and infinity are not allowed.")
    return torch.softmax(scores, dim=-1)
