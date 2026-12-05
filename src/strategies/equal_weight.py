"""Equal-weight baseline using the same target-weight input as learned strategies."""

from numbers import Integral

import numpy as np


def equal_weights(n_assets):
    """Return one equal target weight per asset."""
    if isinstance(n_assets, bool) or not isinstance(n_assets, Integral) or n_assets <= 0:
        raise ValueError("n_assets must be a positive integer")
    return np.full(n_assets, 1.0 / n_assets)
