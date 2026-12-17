"""Run every experiment of the study and write figures/ and results/.

    python scripts/run_experiments.py            # full run (about a minute)
    python scripts/run_experiments.py --quick    # fewer paths, for a smoke test

All randomness is seeded, so the numbers in README.md are reproducible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dhedge import (Option, attribute, black_scholes as bs, expected_shortfall,  # noqa: E402
                    paths, simulate_hedge, value_at_risk, vol_carry_prediction, whalley_wilmott_band)

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"

# --- common market set-up -------------------------------------------------
S0, K, T, R, MU = 100.0, 100.0, 0.25, 0.02, 0.05  # 3-month ATM option; MU = real-world drift
SIG_IMP = 0.20
DAYS = 63  # trading days in 3 months

# --- plotting style (validated categorical slots, light surface) ------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "lines.linewidth": 2,
    "legend.frameon": False, "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  wrote figures/{name}")


def step_hist(ax, x, bins, color, label):
    ax.hist(x, bins=bins, histtype="step", linewidth=2, color=color, label=label, density=True)


# =============================================================================
def exp_greeks():
    """Fig 1: the Greeks of a call as functions of spot, for three maturities."""
    S = np.linspace(70, 130, 400)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for tau, label, c in ((0.5, "6 months", BLUE), (0.25, "3 months", ORANGE), (0.05, "2.5 weeks", AQUA)):
        g = bs.greeks(S, K, tau, R, SIG_IMP)
        for ax, key in zip(axes.flat, ("delta", "gamma", "vega", "theta")):
            ax.plot(S, g[key], color=c, label=label)
    for ax, title in zip(axes.flat, ("Delta  ∂V/∂S", "Gamma  ∂²V/∂S²", "Vega  ∂V/∂σ", "Theta  ∂V/∂t (per year)")):
        ax.set_title(title)
        ax.axvline(K, color=INK2, lw=0.8, ls=":")
    for ax in axes[1]:
        ax.set_xlabel("Spot S (strike K = 100)")
    axes[0, 0].legend(title="Time to maturity", loc="upper left")
    fig.suptitle("Black–Scholes Greeks of a call (σ = 20%, r = 2%)", x=0.01, ha="left", fontweight="bold")
    save(fig, "fig1_greeks.png")


# =============================================================================
def exp_frequency(n_paths):
    """Fig 2: hedging error vs rebalancing frequency (the 1/sqrt(N) law)."""
    N = 256
    t = paths.time_grid(T, N)
    S = paths.gbm(S0, MU, SIG_IMP, T, N, n_paths, rng=1)
    opt = Option(K, T, "call", -1.0)
    vega0 = float(bs.vega(S0, K, T, R, SIG_IMP))
    rows, keep = [], {}
    for k in (128, 64, 32, 16, 8, 4, 2, 1):
        res = simulate_hedge(S, t, opt, R, SIG_IMP, rebalance_every=k)
        n = N // k
        rows.append({"n_hedges": n, "mean_pnl": res.pnl.mean(), "std_pnl": res.pnl.std(),
                     "derman_kamal_std": np.sqrt(np.pi / 4) * SIG_IMP * vega0 / np.sqrt(n)})
        if n in (8, 32, 256):
            keep[n] = res.pnl
    df = pd.DataFrame(rows)
    slope = np.polyfit(np.log(df.n_hedges), np.log(df.std_pnl), 1)[0]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(-3, 3, 121)
    for (n, pnl), c in zip(keep.items(), (BLUE, ORANGE, AQUA)):
        step_hist(a, pnl, bins, c, f"{n} rebalances")
    a.set_title("P&L of a hedged short call")
    a.set_xlabel(r"Terminal P&L (\$; premium received ≈ \$4.2)")
    a.set_ylabel("Density")
    a.legend()
    b.loglog(df.n_hedges, df.std_pnl, "o-", color=BLUE, ms=6, label="Monte Carlo")
    b.loglog(df.n_hedges, df.derman_kamal_std, "--", color=ORANGE, label="Derman–Kamal  √(π/4)·σ·vega/√N")
    b.set_title(f"Hedging error falls like N^{slope:.2f}")
    b.set_xlabel("Number of rebalances N")
    b.set_ylabel("Std of P&L ($)")
    for axis in (b.xaxis, b.yaxis):
        axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xticks([2, 4, 8, 16, 32, 64, 128, 256])
    b.set_yticks([0.25, 0.5, 1, 2])
    b.legend()
    save(fig, "fig2_hedge_frequency.png")
    df.to_csv(RES / "hedge_frequency.csv", index=False)
    return df, slope


# =============================================================================
def exp_vol_carry(n_paths):
    """Fig 3: a delta-hedged option is a bet on realised vs implied volatility."""
    t = paths.time_grid(T, DAYS)
    opt = Option(K, T, "call", -1.0)
    rows = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(-4, 3, 141)
    for i, (sig, c) in enumerate(zip((0.15, 0.20, 0.25), (BLUE, ORANGE, AQUA))):
        S = paths.gbm(S0, MU, sig, T, DAYS, n_paths, rng=10 + i)
        res = simulate_hedge(S, t, opt, R, SIG_IMP)
        pred = vol_carry_prediction(res, sig)
        rv = np.log(S[:, 1:] / S[:, :-1]).std(axis=1, ddof=0) * np.sqrt(DAYS / T)
        rows.append({"realised_vol": sig, "mean_pnl": res.pnl.mean(), "std_pnl": res.pnl.std(),
                     "gamma_rent_prediction": pred.mean(), "p_loss": (res.pnl < 0).mean()})
        step_hist(a, res.pnl, bins, c, f"realised σ = {sig:.0%}")
        m = slice(0, 1500)
        b.scatter(rv[m], res.pnl[m], s=8, color=c, alpha=0.5, edgecolors="none", label=f"realised σ = {sig:.0%}")
    a.set_title("Short call sold at 20% implied, hedged daily")
    a.set_xlabel("Terminal P&L ($)")
    a.set_ylabel("Density")
    a.legend()
    b.axvline(SIG_IMP, color=INK2, lw=1, ls=":")
    b.axhline(0, color=INK2, lw=1)
    b.text(SIG_IMP + 0.003, b.get_ylim()[1] * 0.9 if b.get_ylim()[1] > 0 else 1, "implied 20%", color=INK2)
    b.set_title("P&L vs the vol each path actually realised")
    b.set_xlabel("Realised volatility of the path (annualised)")
    b.set_ylabel("Terminal P&L ($)")
    b.legend(markerscale=2, loc="lower left")
    save(fig, "fig3_vol_carry.png")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "vol_carry.csv", index=False)
    return df


# =============================================================================
def exp_hedge_vol(n_paths):
    """Fig 4: which vol to hedge with? (Ahmad & Wilmott, 2005)."""
    N = 630  # 10 rebalances a day, to isolate the choice of vol from discreteness
    t = paths.time_grid(T, N)
    sig_real, sig_imp = 0.20, 0.25
    S = paths.gbm(S0, MU, sig_real, T, N, n_paths, rng=20)
    opt = Option(K, T, "call", -1.0)
    locked = float(bs.price(S0, K, T, R, sig_imp) - bs.price(S0, K, T, R, sig_real)) * np.exp(R * T)
    at_imp = simulate_hedge(S, t, opt, R, mark_vol=sig_imp)
    at_real = simulate_hedge(S, t, opt, R, mark_vol=sig_imp, hedge_vol=sig_real)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.0, 2.2, 111)
    step_hist(ax, at_imp.pnl, bins, BLUE, "hedge with implied vol (25%)")
    step_hist(ax, at_real.pnl, bins, ORANGE, "hedge with realised vol (20%)")
    ax.axvline(locked, color=INK, lw=1, ls="--", label=f"V(25%) − V(20%) = \\${locked:.2f}")
    ax.set_title("Selling 25% implied when the market realises 20%")
    ax.set_xlabel("Terminal P&L ($)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "fig4_hedge_vol_choice.png")
    df = pd.DataFrame([
        {"hedge_vol": "implied 25%", "mean_pnl": at_imp.pnl.mean(), "std_pnl": at_imp.pnl.std(), "p_loss": (at_imp.pnl < 0).mean()},
        {"hedge_vol": "realised 20%", "mean_pnl": at_real.pnl.mean(), "std_pnl": at_real.pnl.std(), "p_loss": (at_real.pnl < 0).mean()},
    ])
    df.to_csv(RES / "hedge_vol_choice.csv", index=False)
    return df, locked


# =============================================================================
def exp_attribution(n_paths):
    """Fig 5: Greeks P&L attribution with a moving implied-vol mark."""
    t = paths.time_grid(T, DAYS)
    S, iv = paths.gbm_with_implied_vol(S0, MU, sigma_real=0.20, iv0=0.20, iv_long_run=0.20, iv_kappa=3.0,
                                       iv_volvol=0.6, spot_vol_corr=-0.7, T=T, n_steps=DAYS,
                                       n_paths=n_paths, rng=30)
    res = simulate_hedge(S, t, Option(K, T, "call", -1.0), R, mark_vol=iv, tc=0.0005)
    att = attribute(res)
    tot = att.totals()
    summary = att.summary()

    # pick a path with a sizeable vol move so every term is visible
    near_atm = np.flatnonzero(np.abs(S[:, -1] / K - 1) < 0.02)
    i = int(near_atm[np.argsort(np.abs(iv[near_atm, -1] - iv[near_atm, 0]))[int(0.9 * len(near_atm))]])
    days = np.arange(1, DAYS + 1)
    other = sum(att.cumulative(k)[i] for k in ("vanna", "volga", "unexplained", "financing", "costs", "delta", "hedge"))
    series = [("gamma", att.cumulative("gamma")[i], BLUE), ("theta", att.cumulative("theta")[i], ORANGE),
              ("vega", att.cumulative("vega")[i], AQUA), ("vanna + volga + financing + costs + residual", other, YELLOW)]
    total = sum(att.cumulative(k)[i] for k in att.steps)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    for name, y, c in series:
        a.plot(days, y, color=c, label=name)
    a.plot(days, total, color=INK, lw=2.5, label="total P&L")
    a.axhline(0, color=INK2, lw=0.8)
    a.set_title(f"One path, short call: implied vol {iv[i, 0]:.0%} → {iv[i, -1]:.0%}")
    a.set_xlabel("Trading day")
    a.set_ylabel("Cumulative P&L ($)")
    a.legend(fontsize=8.5, loc="lower left")

    comps = ["gamma", "theta", "vega", "vanna", "volga", "financing", "costs", "unexplained"]
    y = np.arange(len(comps))
    b.barh(y - 0.2, summary.loc[comps, "mean"], height=0.38, color=BLUE, label="mean")
    b.barh(y + 0.2, summary.loc[comps, "std"], height=0.38, color=ORANGE, label="std across paths")
    b.set_yticks(y, comps)
    b.invert_yaxis()
    b.axvline(0, color=INK2, lw=0.8)
    b.set_title(f"Across {n_paths:,} paths")
    b.set_xlabel("$ per option")
    b.legend(loc="lower right")
    save(fig, "fig5_attribution.png")

    summary.to_csv(RES / "attribution_summary.csv")
    corr = tot[["gamma", "theta", "vega"]].corr()
    return summary, corr


# =============================================================================
def exp_costs(n_paths):
    """Fig 6: transaction costs vs hedging error, time-based vs delta-band."""
    N = 256
    t = paths.time_grid(T, N)
    S = paths.gbm(S0, MU, SIG_IMP, T, N, n_paths, rng=40)
    opt = Option(K, T, "call", -1.0)
    tc = 0.001  # 10 bp of traded notional
    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64):
        res = simulate_hedge(S, t, opt, R, SIG_IMP, rebalance_every=k, tc=tc)
        rows.append({"rule": "time", "param": f"every {k} steps", "risk": (res.pnl + res.total_costs).std(),
                     "cost": res.total_costs.mean(), "trades": res.n_trades.mean(), "pnl_std": res.pnl.std()})
    for band in (0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2):
        res = simulate_hedge(S, t, opt, R, SIG_IMP, band=band, tc=tc)
        rows.append({"rule": "band", "param": f"|Δ gap| > {band}", "risk": (res.pnl + res.total_costs).std(),
                     "cost": res.total_costs.mean(), "trades": res.n_trades.mean(), "pnl_std": res.pnl.std()})
    for gamma_ra in (30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01):
        ww = whalley_wilmott_band(S, t, opt, R, SIG_IMP, tc=tc, risk_aversion=gamma_ra)
        res = simulate_hedge(S, t, opt, R, SIG_IMP, band=ww, tc=tc)
        rows.append({"rule": "whalley-wilmott", "param": f"risk aversion {gamma_ra}", "risk": (res.pnl + res.total_costs).std(),
                     "cost": res.total_costs.mean(), "trades": res.n_trades.mean(), "pnl_std": res.pnl.std()})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for rule, c, lab in (("time", BLUE, "rebalance on a fixed clock"),
                         ("band", ORANGE, "fixed delta band"),
                         ("whalley-wilmott", AQUA, "Whalley–Wilmott band (width ∝ Γ^(2/3))")):
        d = df[df.rule == rule]
        ax.plot(d.risk, d.cost, "o-", color=c, ms=6, label=lab)
    ax.set_title("Cost of hedging vs residual risk (10 bp costs)")
    ax.set_xlabel("Hedging error: std of P&L before costs ($)")
    ax.set_ylabel("Expected transaction costs ($)")
    ax.legend()
    ax.annotate("better", xy=(0.02, 0.04), xycoords="axes fraction", color=INK2,
                xytext=(0.1, 0.2), arrowprops=dict(arrowstyle="->", color=INK2))
    save(fig, "fig6_costs_frontier.png")
    df.to_csv(RES / "costs_frontier.csv", index=False)
    return df


# =============================================================================
def exp_model_risk(n_paths):
    """Fig 7: hedging with Black-Scholes when the world is not Black-Scholes."""
    N = 252  # 4 rebalances a day: discreteness is small next to model error
    t = paths.time_grid(T, N)
    opt = Option(K, T, "call", -1.0)
    lam, jm, js = 1.0, -0.08, 0.08
    sig_diff = np.sqrt(SIG_IMP**2 - lam * (jm**2 + js**2))  # match total variance to 20% vol
    worlds = {
        "GBM (σ = 20%)": paths.gbm(S0, MU, SIG_IMP, T, N, n_paths, rng=50),
        "Heston (ρ = −0.7, ξ = 0.6)": paths.heston(S0, SIG_IMP**2, MU, 2.0, SIG_IMP**2, 0.6, -0.7, T, N, n_paths, rng=51)[0],
        "Merton jumps (1 / yr, −8% avg)": paths.merton_jump(S0, MU, sig_diff, lam, jm, js, T, N, n_paths, rng=52),
    }
    rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(-14, 4.5, 186)
    for (name, S), c in zip(worlds.items(), (BLUE, ORANGE, AQUA)):
        res = simulate_hedge(S, t, opt, R, SIG_IMP)
        p = res.pnl
        rows.append({"world": name, "mean": p.mean(), "std": p.std(),
                     "skew": float(((p - p.mean()) ** 3).mean() / p.std() ** 3),
                     "VaR99": value_at_risk(p), "ES99": expected_shortfall(p)})
        step_hist(ax, p, bins, c, name)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, None)
    ax.set_title("Short call hedged with Black–Scholes at 20%, same total variance")
    ax.set_xlabel("Terminal P&L ($)")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper left")
    save(fig, "fig7_model_risk.png")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "model_risk.csv", index=False)
    return df


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer paths, written to build/quick/ so committed results stay intact")
    args = ap.parse_args()
    P = 2000 if args.quick else 20000
    if args.quick:
        global FIG, RES
        FIG = RES = ROOT / "build" / "quick"
        FIG.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    print("1/7 Greeks"); exp_greeks()
    print("2/7 rebalancing frequency"); freq, slope = exp_frequency(P)
    print("3/7 realised vs implied vol"); carry = exp_vol_carry(P)
    print("4/7 hedge-vol choice"); hv, locked = exp_hedge_vol(P // 2)
    print("5/7 Greeks P&L attribution"); att, corr = exp_attribution(P)
    print("6/7 transaction costs"); costs = exp_costs(P // 2)
    print("7/7 model risk"); risk = exp_model_risk(P)

    out = [f"# Results ({P:,} paths{' — QUICK RUN' if args.quick else ''})\n",
           "Generated by `scripts/run_experiments.py`. Short ATM call, S0 = K = 100, T = 3 months, r = 2%, implied vol 20%.\n",
           f"## Rebalancing frequency (fitted slope of log std vs log N: {slope:.3f})\n", freq.to_string(index=False),
           "\n## Realised vs implied vol (daily hedging)\n", carry.to_string(index=False),
           f"\n## Hedge-vol choice (locked-in profit V(25%) - V(20%) = {locked:.4f})\n", hv.to_string(index=False),
           "\n## Greeks attribution (moving implied-vol mark, 5 bp costs)\n", att.to_string(),
           "\nCorrelation of terminal gamma / theta / vega P&L across paths:\n", corr.round(3).to_string(),
           "\n## Transaction costs (10 bp)\n", costs.to_string(index=False),
           "\n## Model risk\n", risk.to_string(index=False)]
    (RES / "summary.md").write_text("\n".join(out).replace("\n## ", "\n\n## ") + "\n")
    print("  wrote results/summary.md")


if __name__ == "__main__":
    main()
