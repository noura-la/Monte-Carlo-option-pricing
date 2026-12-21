"""Convergence study: error vs. number of paths, and antithetic variance reduction.

Writes figures/convergence.png, figures/antithetic.png, figures/paths.png and
prints the numbers quoted in the README.

    python scripts/convergence.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcpricing import bs_call, price_european_call, simulate_paths  # noqa: E402

S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0
SEED = 2026
FIG = ROOT / "figures"

# Static light-mode figure, palette slots 1 and 2
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2, "figure.dpi": 150,
})


def rmse_study(rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """RMSE against Black–Scholes over independent repetitions, per path count."""
    exact = bs_call(S0, K, r, sigma, T)
    ns = np.unique(np.logspace(2, 6, 17).astype(int))
    reps = 200
    out = {}
    for anti in (False, True):
        out["antithetic" if anti else "plain"] = np.array([
            np.sqrt(np.mean([(price_european_call(S0, K, r, sigma, T, n, anti, rng).price - exact) ** 2
                             for _ in range(reps)]))
            for n in ns
        ])
    return ns, out


def slope(ns: np.ndarray, err: np.ndarray) -> float:
    return float(np.polyfit(np.log(ns), np.log(err), 1)[0])


def plot_convergence(ns, rmse) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ref = rmse["plain"][0] * np.sqrt(ns[0] / ns)
    ax.plot(ns, ref, color=MUTED, lw=1.2, ls="--")
    ax.plot(ns, rmse["plain"], color=BLUE, marker="o", ms=4)
    ax.plot(ns, rmse["antithetic"], color=ORANGE, marker="o", ms=4)
    ax.set(xscale="log", yscale="log", xlabel="number of simulated paths n",
           ylabel="RMSE vs. Black–Scholes")
    x = ns[-1] * 1.15
    ax.text(x, rmse["plain"][-1] * 1.45, f"plain\nslope {slope(ns, rmse['plain']):.3f}",
            color=TEXT, va="center")
    ax.text(x, rmse["antithetic"][-1] / 1.45, f"antithetic\nslope {slope(ns, rmse['antithetic']):.3f}",
            color=TEXT, va="center")
    ax.text(ns[1], ref[1] * 1.25, r"$\propto 1/\sqrt{n}$", color=MUTED)
    ax.set_xlim(ns[0] * 0.8, ns[-1] * 6)
    ax.set_ylim(rmse["antithetic"][-1] / 2.6, None)
    ax.set_title("Monte Carlo error falls as 1/√n (ATM call, 200 repetitions per n)",
                 color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png")
    plt.close(fig)


def antithetic_study(rng: np.random.Generator) -> list[tuple[int, float, float, float]]:
    """SE of plain vs antithetic at the same budget, across strikes."""
    n = 1_000_000
    rows = []
    for strike in (70, 80, 90, 100, 110, 120, 130):
        p = price_european_call(S0, strike, r, sigma, T, n, False, rng)
        a = price_european_call(S0, strike, r, sigma, T, n, True, rng)
        rows.append((strike, p.std_error, a.std_error, 1 - a.std_error / p.std_error))
    return rows


def plot_antithetic(rows) -> None:
    strikes = [r_[0] for r_ in rows]
    red = [100 * r_[3] for r_ in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([str(s) for s in strikes], red, color=BLUE, width=0.6)
    for b, v in zip(bars, red):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", color=TEXT)
    ax.set(xlabel="strike K  (S0 = 100)", ylabel="reduction in standard error (%)",
           ylim=(0, max(red) * 1.18))
    ax.grid(axis="x", visible=False)
    ax.set_title("Antithetic variates: standard-error reduction at an equal budget of 10⁶ paths",
                 color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "antithetic.png")
    plt.close(fig)


def plot_paths(rng: np.random.Generator) -> None:
    paths = simulate_paths(S0, r, sigma, T, 252, 60, rng)
    t = np.linspace(0, T, 253)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(t, paths.T, color=BLUE, lw=0.8, alpha=0.35)
    ax.plot(t, S0 * np.exp(r * t), color=TEXT, lw=2)
    ax.text(T * 1.01, S0 * np.exp(r * T), r"$E[S_t]=S_0e^{rt}$", color=TEXT, va="center")
    ax.set(xlabel="time (years)", ylabel="price", xlim=(0, T * 1.2),
           xticks=np.linspace(0, T, 6))
    ax.set_title("60 simulated GBM paths  (S0 = 100, r = 5%, σ = 20%, daily steps)",
                 color=TEXT, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "paths.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    exact = bs_call(S0, K, r, sigma, T)
    print(f"Black–Scholes ATM call: {exact:.4f}\n")
    print(f"{'n':>9} {'MC price':>9} {'SE':>8} {'|error|':>8} {'error/SE':>8}")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        res = price_european_call(S0, K, r, sigma, T, n, rng=rng)
        print(f"{n:>9,} {res.price:>9.4f} {res.std_error:>8.4f} "
              f"{abs(res.price - exact):>8.4f} {abs(res.price - exact) / res.std_error:>8.2f}")

    ns, rmse = rmse_study(rng)
    print(f"\nlog-log slope of RMSE vs n: plain {slope(ns, rmse['plain']):.3f}, "
          f"antithetic {slope(ns, rmse['antithetic']):.3f} (theory -0.5)")
    plot_convergence(ns, rmse)

    rows = antithetic_study(rng)
    print(f"\n{'K':>5} {'SE plain':>9} {'SE anti':>9} {'SE cut':>7} {'var cut':>8}")
    for strike, sp, sa, red in rows:
        print(f"{strike:>5} {sp:>9.5f} {sa:>9.5f} {100 * red:>6.1f}% {100 * (1 - (sa / sp) ** 2):>7.1f}%")
    plot_antithetic(rows)

    plot_paths(rng)
    print(f"\nfigures written to {FIG}")


if __name__ == "__main__":
    main()
