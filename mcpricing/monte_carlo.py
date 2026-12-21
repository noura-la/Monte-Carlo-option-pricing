"""Monte Carlo pricing of European options, with optional antithetic variates.

Plain estimator, n i.i.d. paths:
    V ≈ e^{-rT} (1/n) Σ f(S_T(Z_i)),       SE = s / sqrt(n)

Antithetic estimator, n/2 pairs (Z_i, -Z_i), so it does the same n payoff
evaluations:
    Y_i = e^{-rT} (f(S_T(Z_i)) + f(S_T(-Z_i))) / 2
    V ≈ (1/(n/2)) Σ Y_i,                    SE = s_Y / sqrt(n/2)

Var(Y_i) = (Var f + Cov(f(Z), f(-Z))) / 2. Because the call payoff is monotone
in Z, the covariance is negative, so the antithetic estimator has lower variance
than the plain one for the same n.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from .gbm import terminal_prices

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - Z_95 * self.std_error, self.price + Z_95 * self.std_error


def _payoff(S_T: np.ndarray, K: float, kind: str) -> np.ndarray:
    if kind == "call":
        return np.maximum(S_T - K, 0.0)
    if kind == "put":
        return np.maximum(K - S_T, 0.0)
    raise ValueError(f"unknown option kind {kind!r}")


def price_european(S0: float, K: float, r: float, sigma: float, T: float,
                   n_paths: int, kind: Literal["call", "put"] = "call",
                   antithetic: bool = False,
                   rng: Optional[np.random.Generator] = None) -> MCResult:
    """Monte Carlo price of a European option with its standard error.

    n_paths is the number of simulated terminal prices (the budget). With
    antithetic=True they come as n_paths // 2 mirrored pairs.
    """
    if n_paths < 2:
        raise ValueError("need at least 2 paths")
    rng = rng if rng is not None else np.random.default_rng()
    discount = np.exp(-r * T)

    if antithetic:
        n_pairs = n_paths // 2
        z = rng.standard_normal(n_pairs)
        samples = 0.5 * discount * (_payoff(terminal_prices(S0, r, sigma, T, z), K, kind)
                                    + _payoff(terminal_prices(S0, r, sigma, T, -z), K, kind))
        n_used = 2 * n_pairs
    else:
        z = rng.standard_normal(n_paths)
        samples = discount * _payoff(terminal_prices(S0, r, sigma, T, z), K, kind)
        n_used = n_paths

    std_error = samples.std(ddof=1) / np.sqrt(samples.size)
    return MCResult(float(samples.mean()), float(std_error), n_used)


def price_european_call(S0: float, K: float, r: float, sigma: float, T: float,
                        n_paths: int, antithetic: bool = False,
                        rng: Optional[np.random.Generator] = None) -> MCResult:
    return price_european(S0, K, r, sigma, T, n_paths, "call", antithetic, rng)
