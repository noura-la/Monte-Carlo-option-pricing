"""Geometric Brownian motion under the risk-neutral measure.

    dS_t = r S_t dt + sigma S_t dW_t

has the exact solution

    S_t = S_0 exp((r - sigma^2 / 2) t + sigma W_t),

so a European payoff only needs S_T, which we sample exactly in a single
step from W_T = sqrt(T) Z with Z ~ N(0, 1). There is no time-discretisation
error.
"""

from __future__ import annotations

import numpy as np


def terminal_prices(S0: float, r: float, sigma: float, T: float, z: np.ndarray) -> np.ndarray:
    """Map standard normal draws z to exact samples of S_T."""
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def simulate_paths(S0: float, r: float, sigma: float, T: float, n_steps: int,
                   n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Full paths on a uniform grid, shape (n_paths, n_steps + 1).

    Uses the exact log-increments, so the path is exact at each grid point.
    Only needed for path-dependent payoffs and for plotting.
    """
    dt = T / n_steps
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return S0 * np.exp(log_paths)
