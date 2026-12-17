"""Greeks P&L attribution of a delta-hedged option book.

Between two grid dates the book's P&L is exactly

    dPi_i = dV_i + h_i dS_i + c_i (e^{r dt} - 1) - cost_i

where ``dV`` is the change in the option position's mark. We expand ``dV``
with a second-order Taylor series in (t, S, sigma) using Greeks at ``t_i``:

    dV ~ Delta dS + 1/2 Gamma dS^2 + Theta dt
         + Vega dsigma + Vanna dS dsigma + 1/2 Volga dsigma^2

and keep whatever the expansion misses as ``unexplained``. The step P&Ls
telescope (interest is captured by the ``financing`` term), so the components of
a path add up *exactly* to the terminal P&L from :func:`simulate_hedge`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import black_scholes as bs
from .hedging import HedgeResult

COMPONENTS = ("delta", "hedge", "gamma", "theta", "vega", "vanna", "volga",
              "unexplained", "financing", "costs")


@dataclass
class Attribution:
    """Per-step P&L components, each of shape ``(P, N)``."""

    steps: dict[str, np.ndarray]

    def cumulative(self, name: str) -> np.ndarray:
        """Running total of one component along each path, ``(P, N)``."""
        return np.cumsum(self.steps[name], axis=1)

    def totals(self) -> pd.DataFrame:
        """Terminal value of each component per path (rows = paths)."""
        df = pd.DataFrame({k: v.sum(axis=1) for k, v in self.steps.items()})
        df["net_delta"] = df["delta"] + df["hedge"]
        df["total"] = df[list(COMPONENTS)].sum(axis=1)
        return df

    def summary(self) -> pd.DataFrame:
        """Mean and standard deviation of every component across paths."""
        cols = ["net_delta", "gamma", "theta", "vega", "vanna", "volga",
                "unexplained", "financing", "costs", "total"]
        return self.totals()[cols].agg(["mean", "std"]).T


def attribute(result: HedgeResult) -> Attribution:
    """Decompose the P&L of a :class:`HedgeResult` into Greeks components."""
    opt, r, t, S = result.option, result.r, result.t, result.S
    q, K, kind = opt.quantity, opt.strike, opt.kind
    sig = result.mark_vol
    tau = opt.maturity - t[:-1]

    S0, sig0 = S[:, :-1], sig[:, :-1]
    g = bs.greeks(S0, K, tau, r, sig0, kind)
    dS = np.diff(S, axis=1)
    dsig = np.diff(sig, axis=1)
    dt = np.diff(t)
    dV = np.diff(result.option_value, axis=1)

    steps = {
        "delta": q * g["delta"] * dS,
        "hedge": result.hedge * dS,
        "gamma": 0.5 * q * g["gamma"] * dS**2,
        "theta": q * g["theta"] * dt,
        "vega": q * g["vega"] * dsig,
        "vanna": q * g["vanna"] * dS * dsig,
        "volga": 0.5 * q * g["volga"] * dsig**2,
    }
    steps["unexplained"] = dV - sum(steps[k] for k in ("delta", "gamma", "theta", "vega", "vanna", "volga"))
    steps["financing"] = result.cash * (np.exp(r * dt) - 1.0)
    costs = -result.costs[:, :-1].copy()
    costs[:, -1] -= result.costs[:, -1]  # the final unwind lands in the last step
    steps["costs"] = costs

    return Attribution({k: steps[k] for k in COMPONENTS})


def vol_carry_prediction(result: HedgeResult, realized_vol) -> np.ndarray:
    """The textbook "gamma rent" approximation of a delta-hedged book's P&L.

        P&L ~ sum_i 1/2 q Gamma_i S_i^2 (sigma_real^2 - sigma_imp^2) dt_i

    i.e. a hedged option position is a bet on realised versus implied
    variance, weighted by dollar gamma along the path. Valid when the hedge
    and the mark use the same constant implied vol.
    """
    opt, r, t, S = result.option, result.r, result.t, result.S
    tau = opt.maturity - t[:-1]
    gam = bs.gamma(S[:, :-1], opt.strike, tau, r, result.mark_vol[:, :-1], opt.kind)
    rent = 0.5 * opt.quantity * gam * S[:, :-1] ** 2 * (realized_vol**2 - result.mark_vol[:, :-1] ** 2)
    return (rent * np.diff(t)).sum(axis=1)


def realized_gamma_pnl(result: HedgeResult) -> np.ndarray:
    """Pathwise gamma-rent P&L using the returns each path actually realised.

        P&L ~ sum_i 1/2 q Gamma_i S_i^2 [ (dS_i / S_i)^2 - sigma_imp,i^2 dt_i ]

    Unlike :func:`vol_carry_prediction` (which plugs in a constant expected
    realised vol), this uses every squared return on the path, so it explains
    the P&L path by path rather than only on average. What is left over is the
    third-order and discreteness error of the hedge.
    """
    opt, r, t, S = result.option, result.r, result.t, result.S
    tau = opt.maturity - t[:-1]
    sig = result.mark_vol[:, :-1]
    gam = bs.gamma(S[:, :-1], opt.strike, tau, r, sig, opt.kind)
    ret2 = (np.diff(S, axis=1) / S[:, :-1]) ** 2
    return (0.5 * opt.quantity * gam * S[:, :-1] ** 2 * (ret2 - sig**2 * np.diff(t))).sum(axis=1)
