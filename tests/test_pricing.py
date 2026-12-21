import numpy as np
import pytest

from mcpricing import (bs_call, bs_put, price_european, price_european_call,
                       simulate_paths, terminal_prices)

S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0


# ---------------------------------------------------------------- Black-Scholes
def test_bs_textbook_values():
    # Hull, the standard at-the-money example
    assert bs_call(S0, K, r, sigma, T) == pytest.approx(10.4506, abs=1e-4)
    assert bs_put(S0, K, r, sigma, T) == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("strike", [60, 90, 100, 110, 150])
def test_put_call_parity(strike):
    lhs = bs_call(S0, strike, r, sigma, T) - bs_put(S0, strike, r, sigma, T)
    assert lhs == pytest.approx(S0 - strike * np.exp(-r * T), abs=1e-10)


def test_bs_limits():
    # sigma -> 0: price tends to discounted intrinsic value of the forward
    assert bs_call(S0, 90, r, 1e-8, T) == pytest.approx(S0 - 90 * np.exp(-r * T), abs=1e-6)
    # deep out of the money is worth ~0, deep in the money ~ forward intrinsic
    assert bs_call(S0, 1000, r, sigma, T) < 1e-10
    assert bs_call(S0, 1, r, sigma, T) == pytest.approx(S0 - np.exp(-r * T), abs=1e-8)


def test_bs_rejects_bad_input():
    with pytest.raises(ValueError):
        bs_call(S0, K, r, 0.0, T)


# -------------------------------------------------------------------------- GBM
def test_terminal_distribution_moments():
    z = np.random.default_rng(0).standard_normal(1_000_000)
    s = terminal_prices(S0, r, sigma, T, z)
    # Risk-neutral: E[S_T] = S0 e^{rT}, and log S_T is normal with variance sigma^2 T
    assert s.mean() == pytest.approx(S0 * np.exp(r * T), rel=2e-3)
    assert np.log(s).var() == pytest.approx(sigma**2 * T, rel=5e-3)


def test_paths_shape_and_terminal_law():
    paths = simulate_paths(S0, r, sigma, T, 50, 200_000, np.random.default_rng(1))
    assert paths.shape == (200_000, 51)
    assert np.all(paths[:, 0] == S0) and np.all(paths > 0)
    assert paths[:, -1].mean() == pytest.approx(S0 * np.exp(r * T), rel=5e-3)
    # discounted price is a martingale at every grid point
    t = np.linspace(0, T, 51)
    np.testing.assert_allclose(paths.mean(axis=0) * np.exp(-r * t), S0, rtol=5e-3)


# ------------------------------------------------------------------ Monte Carlo
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("strike", [80, 100, 120])
def test_mc_matches_black_scholes(strike, antithetic):
    res = price_european_call(S0, strike, r, sigma, T, 400_000, antithetic,
                              np.random.default_rng(strike))
    exact = bs_call(S0, strike, r, sigma, T)
    assert abs(res.price - exact) < 4 * res.std_error
    lo, hi = res.ci95
    assert lo < res.price < hi


def test_mc_put():
    res = price_european(S0, K, r, sigma, T, 400_000, "put", rng=np.random.default_rng(3))
    assert abs(res.price - bs_put(S0, K, r, sigma, T)) < 4 * res.std_error


def test_ci_coverage():
    # About 95% of independent 95% confidence intervals should contain the true price.
    rng = np.random.default_rng(7)
    exact = bs_call(S0, K, r, sigma, T)
    hits = sum(lo < exact < hi for lo, hi in
               (price_european_call(S0, K, r, sigma, T, 2_000, rng=rng).ci95 for _ in range(2_000)))
    assert 0.93 < hits / 2_000 < 0.97


def test_standard_error_scales_as_inverse_sqrt_n():
    rng = np.random.default_rng(11)
    se = [price_european_call(S0, K, r, sigma, T, n, rng=rng).std_error
          for n in (10_000, 40_000, 160_000, 640_000)]
    ratios = np.array(se[1:]) / np.array(se[:-1])
    np.testing.assert_allclose(ratios, 0.5, rtol=0.03)  # 4x paths -> half the error


def test_antithetic_reduces_error_at_equal_budget():
    rng = np.random.default_rng(5)
    plain = price_european_call(S0, K, r, sigma, T, 1_000_000, rng=rng)
    anti = price_european_call(S0, K, r, sigma, T, 1_000_000, antithetic=True, rng=rng)
    assert anti.n_paths == plain.n_paths
    assert anti.std_error < 0.75 * plain.std_error


def test_reproducible_with_seed():
    a = price_european_call(S0, K, r, sigma, T, 1000, rng=np.random.default_rng(42))
    b = price_european_call(S0, K, r, sigma, T, 1000, rng=np.random.default_rng(42))
    assert a == b


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        price_european_call(S0, K, r, sigma, T, 1)
    with pytest.raises(ValueError):
        price_european(S0, K, r, sigma, T, 100, "digital")
