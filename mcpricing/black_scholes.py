"""Closed-form Black–Scholes prices for European options (no dividends)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S0: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    if S0 <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        raise ValueError("S0, K, sigma and T must be positive")
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """C = S0 N(d1) - K e^{-rT} N(d2)."""
    d1, d2 = _d1_d2(S0, K, r, sigma, T)
    return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def bs_put(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """P = K e^{-rT} N(-d2) - S0 N(-d1)."""
    d1, d2 = _d1_d2(S0, K, r, sigma, T)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1))
