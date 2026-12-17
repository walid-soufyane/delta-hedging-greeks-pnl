# Dynamic Delta Hedging & Greeks P&L Attribution

[![CI](https://github.com/walid-soufyane/delta-hedging-greeks-pnl/actions/workflows/ci.yml/badge.svg)](https://github.com/walid-soufyane/delta-hedging-greeks-pnl/actions/workflows/ci.yml)

A Monte Carlo study of what really happens to an option trader's P&L when they
delta-hedge in discrete time, with transaction costs, and in a world that is
not Black–Scholes. Every dollar of P&L is decomposed into Greeks so you can see
**where** it comes from.

The short answer: a delta-hedged option is not riskless. It is a **position on
realised versus implied volatility**, weighted by dollar gamma, plus a
hedging error that comes from rebalancing in discrete time, plus model risk.

> Everything here is simulated. There is no market data and no trading advice.

---

## Contents

| | |
|---|---|
| [`src/dhedge/black_scholes.py`](src/dhedge/black_scholes.py) | Vectorised Black–Scholes price, Δ, Γ, ν, Θ, vanna, volga, implied vol |
| [`src/dhedge/paths.py`](src/dhedge/paths.py) | GBM, Heston (full-truncation Euler), Merton jump-diffusion, GBM + stochastic implied-vol mark; antithetic variates |
| [`src/dhedge/hedging.py`](src/dhedge/hedging.py) | Discrete hedging engine: clock, fixed-band or Whalley–Wilmott rebalancing, proportional costs, cash account at r, mark-to-market book value |
| [`src/dhedge/attribution.py`](src/dhedge/attribution.py) | Step-by-step Greeks P&L decomposition that adds up exactly to the simulated P&L; average and pathwise gamma-rent estimators |
| [`src/dhedge/risk.py`](src/dhedge/risk.py) | VaR / expected shortfall |
| [`scripts/run_experiments.py`](scripts/run_experiments.py) | Reproduces every figure and table below |
| [`tests/`](tests) | 43 unit tests: Greeks vs finite differences, the BS PDE, path moments, no-arbitrage identities, exact attribution |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                               # 43 tests, ~5 s
ruff check .                         # lint (also enforced in CI)
python scripts/run_experiments.py    # all figures + results/summary.md, ~15 s
python scripts/run_experiments.py --quick   # smoke run into build/quick/
```

```python
from dhedge import Option, paths, simulate_hedge, attribute

t = paths.time_grid(T=0.25, n_steps=63)                       # 3 months, daily
S = paths.gbm(100, mu=0.05, sigma=0.25, T=0.25, n_steps=63, n_paths=10_000, rng=0)
res = simulate_hedge(S, t, Option(strike=100, maturity=0.25, kind="call", quantity=-1),
                     r=0.02, mark_vol=0.20, tc=0.0005)
print(res.pnl.mean(), res.pnl.std())
print(attribute(res).summary())                               # P&L by Greek
print(res.to_frame(path=0).tail())                            # one path: spot, shares, cash, book value
```

---

## The theory in one page

**Set-up.** We hold `q` options (q = −1: we sold one call), mark them at implied
vol σ_imp, and hold `h = −q·Δ` shares. Premium and stock trades go through a cash
account earning r. At expiry the option pays off and the hedge is unwound.

**Exact step P&L.** Between two rebalancing dates the book earns exactly

$$
d\Pi = dV + h\,dS + c\,(e^{r\,dt}-1) - \text{costs}.
$$

**Greeks expansion.** A second-order Taylor expansion of the option value in (t, S, σ) gives

$$
dV \approx \Delta\,dS + \tfrac12\Gamma\,dS^2 + \Theta\,dt + \nu\,d\sigma + \text{vanna}\,dS\,d\sigma + \tfrac12\text{volga}\,d\sigma^2 .
$$

The engine records every step, so `attribute()` evaluates each term and puts whatever
the expansion misses into an `unexplained` bucket. The components add up **exactly**
to the simulated P&L (this is tested).

**Why the hedge is a volatility position.** Hedging at the marking vol cancels the Δ
term. The Black–Scholes PDE, Θ = −½σ²S²Γ + r(V − SΔ), then turns gamma + theta + financing into

$$
\text{P\&L}_{\text{step}} \approx \tfrac12\,\Gamma S^2\left[\left(\tfrac{dS}{S}\right)^2 - \sigma_{\text{imp}}^2\,dt\right]
\quad\Longrightarrow\quad
\mathbb E[\text{P\&L}] \approx \sum_i \tfrac12\,q\,\Gamma_i S_i^2\,(\sigma_{\text{real}}^2-\sigma_{\text{imp}}^2)\,dt .
$$

So a long option holder earns this "gamma rent" when the market moves more than implied vol priced in,
and pays theta when it moves less. This is `vol_carry_prediction()`.

**Discrete-hedging error.** Each step adds noise ½ΓS²σ²dt·(Z²−1). Summed over N
rebalances, its standard deviation falls like 1/√N. Derman & Kamal (1999) give
σ_P&L ≈ √(π/4) · σ · vega / √N for an ATM option.

---

## Results

Base case unless stated otherwise: short 3-month ATM call, S₀ = K = 100, r = 2%, implied vol 20%,
real-world drift 5%, 20,000 paths, fixed seeds. The raw numbers are in [`results/`](results).

### 1. The Greeks

![Greeks](figures/fig1_greeks.png)

Gamma and theta peak at the strike and grow sharply as expiry approaches, and they mirror each other.
That mirror is the gamma/theta trade-off behind everything below.

### 2. Hedging error vs rebalancing frequency

![Hedge frequency](figures/fig2_hedge_frequency.png)

| Rebalances N | 2 | 8 | 32 | 128 | 256 |
|---|---|---|---|---|---|
| Std of P&L (MC) | 2.24 | 1.17 | 0.61 | 0.31 | 0.22 |
| Derman–Kamal | 2.49 | 1.24 | 0.62 | 0.31 | 0.22 |

* The mean P&L is ≈ 0 at every frequency (|mean| < 0.03): discrete hedging adds **noise, not bias**.
* The fitted log-log slope is **−0.48**, against a theoretical −0.5. The Derman–Kamal formula is
  within about 2% from 32 rebalances upwards; it overshoots at very low N, where its continuous approximation is crude.
* Halving the error requires **4×** as many trades, which is why costs matter (§5).

### 3. A hedged option is a bet on realised vs implied vol

![Vol carry](figures/fig3_vol_carry.png)

| Realised vol | Mean P&L | Gamma-rent prediction | Std | P(loss) |
|---|---|---|---|---|
| 15% | +0.993 | +0.990 | 0.45 | 0.2% |
| 20% | +0.001 | 0.000 | 0.43 | 49.4% |
| 25% | −1.000 | −0.998 | 0.68 | 97.8% |

The seller of the 20%-implied option earns about $1 when the market realises 15% and loses about $1 when it realises 25%.
The one-line gamma-rent formula predicts the Monte Carlo mean to within 0.3%. The right panel shows that the P&L of
each individual path is driven by the vol that path actually realised.

### 4. Which volatility should you hedge with?

![Hedge vol](figures/fig4_hedge_vol_choice.png)

Suppose you sell at 25% implied and the market realises 20%, rehedging 10 times a day. The theoretical edge
is V(25%) − V(20%) = **$0.997** (Ahmad & Wilmott, 2005).

| Delta computed with | Mean P&L | Std |
|---|---|---|
| implied vol (25%) | 0.999 | 0.36 |
| realised vol (20%) | 0.998 | **0.14** |

* **Hedging with realised vol locks in the edge.** The remaining 0.14 std is exactly the discrete-hedging
  error that Derman–Kamal predicts for 630 rebalances (≈ 0.14).
* **Hedging with implied vol** earns the same edge on average, but path by path the profit depends on how
  much gamma the path collected, so the outcome is 2.6× more dispersed.
* The catch: realised vol is not known in advance, while implied vol is observable. That is the practical trade-off.

### 5. Greeks P&L attribution with a moving implied-vol mark

Here the spot realises 20%, but the book is marked at a stochastic implied vol (log-OU, vol-of-vol 60%,
spot/vol correlation −0.7) with 5 bp costs, so vega, vanna and volga show up.

![Attribution](figures/fig5_attribution.png)

| Component | Mean | Std across paths |
|---|---|---|
| Gamma | −1.966 | 0.783 |
| Theta | +2.314 | 0.805 |
| Vega | −0.047 | 0.613 |
| Vanna | +0.002 | 0.221 |
| Volga | −0.030 | 0.015 |
| Financing | −0.262 | 0.116 |
| Costs | −0.180 | 0.053 |
| Unexplained | +0.003 | 0.088 |
| **Total** | **−0.165** | **0.503** |

* **Gamma and theta are the two big opposing legs** (correlation −0.71 across paths). Gamma + theta + financing nets to
  just +0.09 when realised vol equals implied vol, as the theory says.
* **Vega is a zero-mean but large risk** (std 0.61). Moves in implied vol are as large a P&L driver as the gamma/theta balance.
* **Vanna matters.** With spot/vol correlation, dS·dσ has a non-zero average and a sizeable spread.
* The **unexplained residual** is 11–14% of the gamma or vega dispersion. 76% of it comes from the last 5 trading days before
  expiry, where gamma is largest and a second-order Taylor expansion over one day breaks down.
* Net delta P&L is zero to machine precision because the hedge is reset at each step.

### 6. Transaction costs: clock vs delta-band vs Whalley–Wilmott hedging

![Costs](figures/fig6_costs_frontier.png)

With 10 bp proportional costs, every hedging rule trades residual risk against expected cost. **Band hedging**
(trade only when the position's delta drifts more than a threshold away from target) dominates fixed-clock hedging. For example:

| Rule | Hedging error | Expected cost | Trades |
|---|---|---|---|
| clock, every 2 steps | 0.300 | 0.471 | 127 |
| band, \|Δ gap\| > 0.04 | **0.284** | **0.429** | 52 |
| clock, every 8 steps | 0.607 | 0.289 | 32 |
| band, \|Δ gap\| > 0.10 | **0.519** | **0.287** | 15 |

Band hedging trades when the hedge is actually wrong, not when the clock says so. It reaches lower risk at lower cost with
half as many trades or fewer.

**Whalley–Wilmott** goes one step further. Its no-trade band is not fixed but has half-width
H = (3 e^{−rτ} · tc · S · Γ² / 2γ)^{1/3}, where γ is a risk-aversion parameter. The band is wide where gamma is small,
because waiting costs little hedging error there, and narrow near the strike close to expiry. Sweeping γ traces a
frontier that dominates the fixed band everywhere:

| Rule | Hedging error | Expected cost | Trades |
|---|---|---|---|
| band, \|Δ gap\| > 0.07 | 0.398 | 0.338 | 25 |
| Whalley–Wilmott, γ = 1 | **0.366** | **0.329** | 29 |
| band, \|Δ gap\| > 0.15 | 0.784 | 0.234 | 8 |
| Whalley–Wilmott, γ = 0.1 | **0.648** | **0.233** | 12 |

### 7. Model risk: hedging with Black–Scholes in a non-BS world

All three worlds have the same total variance (20% vol). The option is marked and hedged with BS at 20%, 4 times a day.

![Model risk](figures/fig7_model_risk.png)

| World | Mean | Std | Skew | VaR 99% | ES 99% |
|---|---|---|---|---|---|
| GBM | −0.00 | 0.22 | −0.16 | 0.61 | 0.76 |
| Heston (ρ = −0.7, ξ = 0.6) | +0.21 | 1.19 | −0.85 | 3.38 | 4.39 |
| Merton jumps (1/yr, −8% avg) | +0.13 | 1.71 | −4.16 | 7.83 | 10.31 |

* Under GBM, the residual risk is pure discretisation noise.
* Under **stochastic vol**, risk is **5×** higher. The total variance matches, but *when* the variance arrives
  relative to the option's gamma does not.
* Under **jumps**, the short-option book earns a small positive carry on most paths and takes rare large losses.
  The 99% expected shortfall is **13× the GBM value** and the skew is −4. A jump cannot be delta-hedged, so short-gamma
  books need a jump premium or hedging with other options.

---

## Validation

`pytest` runs 43 tests, including:

* Greeks against central finite differences (calls and puts), the Black–Scholes PDE, put-call parity and a textbook price (Hull).
* GBM, Heston and Merton paths reproduce their analytic mean and variance.
* A static hedge reproduces the closed-form P&L. Hedging error shrinks about 4× for 16× more rebalances.
* Hedging at realised vol locks in V(σ_imp) − V(σ_real).
* With costs, P&L(no cost) − P&L(cost) equals the recorded costs exactly. Band hedging trades less, and Whalley–Wilmott
  has less residual risk than a fixed band at the same expected cost.
* No-arbitrage identities: long = −short, P&L is linear in quantity, and a hedged synthetic forward (long call + short put)
  has **exactly zero** P&L on every path, by put-call parity.
* The pathwise gamma rent ½ΓS²[(dS/S)² − σ²dt] explains the hedged P&L path by path (correlation 0.98).
* **The attribution adds up exactly to the simulated P&L** (to 1e-9), and so does the mark-to-market book value at every date.
* Antithetic sampling lowers the standard error of Monte Carlo prices.

## Limitations and extensions

* Constant rates, no dividends, European options only, and a stylised implied-vol process (no smile or term structure).
* Natural next steps:
  * Heston-consistent hedging (minimum-variance delta, vega hedge with a second option)
  * a smile-aware mark (sticky strike vs sticky delta)
  * deep hedging (an RL or neural-network hedger) with this engine as the simulator
  * real data (e.g. SPX options) to compare implied vs realised vol carry

## References

* Derman, E. & Kamal, M. (1999). *When You Cannot Hedge Continuously: The Corrections to Black–Scholes.* Risk.
* Ahmad, R. & Wilmott, P. (2005). *Which Free Lunch Would You Like Today, Sir? Delta Hedging, Volatility Arbitrage and Optimal Portfolios.* Wilmott Magazine.
* Whalley, A. E. & Wilmott, P. (1997). *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs.* Mathematical Finance.
* Heston, S. (1993). *A Closed-Form Solution for Options with Stochastic Volatility.* Review of Financial Studies.
* Merton, R. (1976). *Option Pricing When Underlying Stock Returns Are Discontinuous.* Journal of Financial Economics.
* Hull, J. *Options, Futures, and Other Derivatives.*

## License

MIT
