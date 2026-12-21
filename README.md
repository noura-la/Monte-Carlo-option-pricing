# Monte Carlo Option Pricing

Prices European options by simulating geometric Brownian motion, checks the
results against the Black–Scholes closed form, and measures two things:
how fast the Monte Carlo error falls as the number of paths grows, and how much
antithetic variates reduce it.

## Model

Under the risk-neutral measure the stock follows

$$dS_t = r S_t\,dt + \sigma S_t\,dW_t \quad\Longrightarrow\quad S_T = S_0 \exp\!\Big(\big(r - \tfrac{\sigma^2}{2}\big)T + \sigma\sqrt{T}\,Z\Big),\ Z\sim\mathcal N(0,1)$$

and the price of a payoff $f(S_T)$ is $V = e^{-rT}\,\mathbb E[f(S_T)]$.

Because $S_T$ can be sampled **exactly** in one step, a European option needs no time
grid, so the only error is statistical. `simulate_paths` builds full paths
(also exact at each grid point) for plotting and for path-dependent payoffs.

**Estimator.** $\hat V_n = e^{-rT}\frac1n\sum_i f(S_T^{(i)})$, with standard error $s/\sqrt n$
and a 95% confidence interval $\hat V_n \pm 1.96\,\mathrm{SE}$.

**Antithetic variates.** Draw $n/2$ normals and use each one twice, as $Z$ and $-Z$:

$$Y_i = \tfrac12 e^{-rT}\big(f(S_T(Z_i)) + f(S_T(-Z_i))\big), \qquad \operatorname{Var} Y_i = \tfrac12\big(\operatorname{Var} f + \operatorname{Cov}(f(Z), f(-Z))\big).$$

The call payoff increases with $Z$, so the covariance is negative and the variance
goes down. The comparison uses an **equal budget**: both estimators evaluate exactly $n$ payoffs.

## Results

Parameters: $S_0 = 100,\ K = 100,\ r = 5\%,\ \sigma = 20\%,\ T = 1$. The Black–Scholes price is **10.4506**.

| n | MC price | SE | \|error\| | error / SE |
|---:|---:|---:|---:|---:|
| 1,000 | 10.9689 | 0.4855 | 0.5183 | 1.07 |
| 10,000 | 10.4088 | 0.1446 | 0.0418 | 0.29 |
| 100,000 | 10.4221 | 0.0464 | 0.0284 | 0.61 |
| 1,000,000 | 10.4507 | 0.0147 | 0.0001 | 0.01 |

### Convergence is $1/\sqrt n$

![convergence](figures/convergence.png)

The chart shows the RMSE against Black–Scholes over 200 independent runs for
each $n$, from $10^2$ to $10^6$. On a log-log scale the fitted slope is **−0.506**
(plain) and **−0.493** (antithetic), where theory predicts −0.5. To halve the error you need 4× the paths;
for one more correct digit you need 100× the paths. Antithetic variates lower the constant in front of
$1/\sqrt n$; they do not change the rate.

### Antithetic variates: the gain depends on moneyness

![antithetic](figures/antithetic.png)

| K | SE plain | SE antithetic | SE reduction | variance reduction |
|---:|---:|---:|---:|---:|
| 70 | 0.01996 | 0.00479 | 76.0% | 94.2% |
| 80 | 0.01916 | 0.00649 | 66.1% | 88.5% |
| 90 | 0.01741 | 0.00874 | 49.8% | 74.8% |
| **100** | **0.01471** | **0.01040** | **29.3%** | **50.0%** |
| 110 | 0.01164 | 0.00996 | 14.4% | 26.7% |
| 120 | 0.00864 | 0.00803 | 7.1% | 13.6% |
| 130 | 0.00618 | 0.00596 | 3.7% | 7.2% |

These are at $n = 10^6$. Why does the gain depend on the strike? Deep in the money, the payoff $S_T - K$ is
almost linear in $S_T$. Then $f(Z)$ and $f(-Z)$ are close to perfectly anti-correlated, and their
average cancels most of the noise. Deep out of the money, both payoffs of a pair are usually zero,
so there is little to cancel. At the money, the variance is halved, which is a 29% lower SE,
the same as running 2× as many plain paths.

![paths](figures/paths.png)

## Tests

```bash
pip install numpy scipy pytest matplotlib
python -m pytest -q        # 22 tests, ~1 s
```

- Black–Scholes against textbook values (10.4506 / 5.5735), put–call parity, the
  limiting cases σ → 0 and deep in or out of the money.
- GBM: $\mathbb E[S_T] = S_0e^{rT}$, $\operatorname{Var}\log S_T = \sigma^2T$, and the
  discounted price is a martingale at every grid point.
- MC is within 4 SE of Black–Scholes for calls at three strikes (plain and antithetic) and for a put.
- **CI coverage**: about 95% of 2,000 independent 95% intervals contain the true price.
- SE halves each time $n$ is multiplied by 4. With the same budget, the antithetic SE is lower than the plain SE.
- The same seed gives the same result.

## Run it

```bash
python scripts/convergence.py   # prints the tables above, regenerates figures/ (~25 s)
```

```python
import numpy as np
from mcpricing import bs_call, price_european_call

res = price_european_call(100, 100, 0.05, 0.2, 1.0, n_paths=1_000_000,
                          antithetic=True, rng=np.random.default_rng(0))
print(res.price, res.std_error, res.ci95, bs_call(100, 100, 0.05, 0.2, 1.0))
```

## Layout

```
mcpricing/black_scholes.py   closed-form call/put
mcpricing/gbm.py             exact GBM terminal sampling and path simulation
mcpricing/monte_carlo.py     MC estimator, antithetic variates, SE and CI
scripts/convergence.py       convergence study and figures
tests/test_pricing.py        validation tests
```

## Possible extensions

- Control variates using $S_T$ (its expectation $S_0e^{rT}$ is known), which should beat antithetic variates at the money
- Path-dependent options (Asian, barrier) where no closed form exists, using `simulate_paths`
- Greeks by pathwise differentiation and the likelihood-ratio method
- Quasi-Monte Carlo (Sobol sequences), with convergence close to $1/n$
