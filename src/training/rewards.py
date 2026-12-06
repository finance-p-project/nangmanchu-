"""Reward construction shared by the individual- and shared-reward strategies."""

import numpy as np

MODES = ("individual", "shared")


def agent_rewards(contributions, mode):
    """Turn per-asset contributions c_i into one reward per agent.

    individual: agent i receives c_i.
    shared:     every agent receives sum_j c_j, the net portfolio return.

    Accepts one step ``(n_assets,)`` or a trajectory ``(steps, n_assets)``. This is the
    only place where the two strategies differ.
    """
    values = np.asarray(contributions, dtype=float)
    if values.ndim not in (1, 2) or values.shape[-1] == 0 or not np.isfinite(values).all():
        raise ValueError("contributions must be finite with shape (n_assets,) or (steps, n_assets)")
    if mode == "individual":
        return values.copy()
    if mode == "shared":
        return np.broadcast_to(values.sum(axis=-1, keepdims=True), values.shape).copy()
    raise ValueError(f"mode must be one of {MODES}")


def discounted_returns(rewards, gamma):
    """Return G_t = r_t + gamma * G_{t+1} along the first axis of ``(steps, n_assets)``."""
    rewards = np.asarray(rewards, dtype=float)
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape (steps, n_assets)")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    returns = np.empty_like(rewards)
    running = np.zeros(rewards.shape[1])
    for step in range(len(rewards) - 1, -1, -1):
        running = rewards[step] + gamma * running
        returns[step] = running
    return returns


def standardize_per_agent(values):
    """Center and scale each agent's column with the same rule in both reward modes.

    This reduces the reward-scale gap between modes (shared rewards are sums over
    agents); it does not make the actual parameter updates equal in size.
    """
    values = np.asarray(values, dtype=float)
    scale = values.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (values - values.mean(axis=0)) / scale
