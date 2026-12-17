"""Discrete delta-hedging engine.

We hold ``quantity`` units of a European option (negative = we sold it) and
trade the underlying to stay delta-neutral. The option premium and all stock
trades go through a cash account that earns the risk-free rate ``r``.

Timeline on the simulation grid ``t_0 < t_1 < ... < t_N = T``:

* at ``t_0`` the option is entered at its mark, so the initial portfolio is
  worth zero (before transaction costs);
* at each decision date ``t_i`` the hedge may be rebalanced to the target delta;
* between dates the cash account grows by ``exp(r dt)``;
* at ``T`` the option pays off and the stock hedge is unwound.

The terminal P&L is reported in time-``T`` money.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import black_scholes as bs


@dataclass(frozen=True)
class Option:
    """A European option position."""

    strike: float
    maturity: float
    kind: str = "call"
    quantity: float = -1.0  # negative = short (the classic "sold an option, hedge it" desk)

    def __post_init__(self):
        if self.kind not in ("call", "put"):
            raise ValueError(f"kind must be 'call' or 'put', got {self.kind!r}")
        if not self.strike > 0:
            raise ValueError("strike must be positive")
        if not self.maturity > 0:
            raise ValueError("maturity must be positive")
        if self.quantity == 0:
            raise ValueError("quantity must be non-zero")

    def payoff(self, S_T):
        S_T = np.asarray(S_T, float)
        intrinsic = np.maximum(S_T - self.strike, 0.0) if self.kind == "call" else np.maximum(self.strike - S_T, 0.0)
        return self.quantity * intrinsic


@dataclass
class HedgeResult:
    """Full record of a hedging simulation (``P`` paths, ``N`` steps)."""

    option: Option
    r: float
    t: np.ndarray             # (N+1,)  time grid
    S: np.ndarray             # (P, N+1) underlying
    mark_vol: np.ndarray      # (P, N+1) vol used to mark the option
    option_value: np.ndarray  # (P, N+1) value of the option *position* (payoff at T)
    hedge: np.ndarray         # (P, N)   shares held over [t_i, t_{i+1}), after trading
    cash: np.ndarray          # (P, N)   cash balance at t_i, after trading
    costs: np.ndarray         # (P, N+1) transaction costs paid at t_i (last column = unwind)
    traded: np.ndarray        # (P, N)   True where the hedge was rebalanced
    pnl: np.ndarray           # (P,)     terminal P&L at T

    @property
    def n_trades(self) -> np.ndarray:
        return self.traded.sum(axis=1)

    @property
    def total_costs(self) -> np.ndarray:
        """Transaction costs per path, carried forward to T."""
        growth = np.exp(self.r * (self.t[-1] - self.t))
        return (self.costs * growth).sum(axis=1)

    def portfolio_value(self) -> np.ndarray:
        """Mark-to-market value of the whole book at each date, ``(P, N+1)``.

        Column ``i`` is the value just before trading at ``t_i`` (after the
        cash account has accrued interest); the last column is net of the
        final unwind cost, so it equals :attr:`pnl`.
        """
        growth = np.exp(self.r * np.diff(self.t))
        out = np.empty_like(self.option_value)
        out[:, 0] = 0.0
        out[:, 1:] = self.option_value[:, 1:] + self.hedge * self.S[:, 1:] + self.cash * growth
        out[:, -1] -= self.costs[:, -1]
        return out

    def to_frame(self, path: int = 0):
        """One path as a :class:`pandas.DataFrame`, one row per date (for inspection/plots)."""
        import pandas as pd

        n = len(self.t) - 1
        pad = lambda x: np.append(x, np.nan)  # noqa: E731  (no trading decision at T)
        return pd.DataFrame({
            "t": self.t,
            "spot": self.S[path],
            "mark_vol": self.mark_vol[path],
            "option_value": self.option_value[path],
            "shares": pad(self.hedge[path]),
            "cash": pad(self.cash[path]),
            "traded": np.append(self.traded[path], False),
            "cost": self.costs[path],
            "portfolio_value": self.portfolio_value()[path],
        }, index=pd.RangeIndex(n + 1, name="step"))


def _as_path(x, shape) -> np.ndarray:
    arr = np.asarray(x, float)
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    return np.broadcast_to(arr, shape)


def simulate_hedge(S: np.ndarray, t: np.ndarray, option: Option, r: float, mark_vol,
                   hedge_vol=None, rebalance_every: int = 1, band=None,
                   tc: float = 0.0) -> HedgeResult:
    """Delta-hedge ``option`` along every path of ``S``.

    Parameters
    ----------
    S, t : underlying paths ``(P, N+1)`` and their time grid ``(N+1,)``; ``t[-1]``
        must equal the option maturity.
    mark_vol : implied vol used to value the option (scalar or ``(P, N+1)``).
    hedge_vol : vol used to compute the hedge delta. Defaults to ``mark_vol``.
    rebalance_every : decision dates are every ``rebalance_every`` grid steps.
    band : if given, on a decision date the hedge is only adjusted when the gap
        between held and target shares exceeds ``band`` (delta-band hedging).
        A scalar, or a ``(P, N)`` array for a state-dependent band such as
        :func:`whalley_wilmott_band`. When the band is breached the hedge is
        reset fully to the target delta.
    tc : proportional transaction cost, as a fraction of traded notional.
    """
    S = np.atleast_2d(np.asarray(S, float))
    t = np.asarray(t, float)
    P, M = S.shape
    N = M - 1
    if t.shape != (M,):
        raise ValueError("t must have one point per column of S")
    if not np.isclose(t[-1], option.maturity):
        raise ValueError("the time grid must end at the option maturity")
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be >= 1")
    if tc < 0:
        raise ValueError("tc must be non-negative")
    if np.any(S <= 0):
        raise ValueError("underlying prices must be positive")
    if np.any(np.diff(t) <= 0):
        raise ValueError("the time grid must be strictly increasing")

    q, K, kind = option.quantity, option.strike, option.kind
    band_arr = None if band is None else _as_path(band, (P, N))
    tau = option.maturity - t
    mark = _as_path(mark_vol, (P, M))
    hvol = mark if hedge_vol is None else _as_path(hedge_vol, (P, M))

    V = np.empty((P, M))
    V[:, :-1] = q * bs.price(S[:, :-1], K, tau[:-1], r, mark[:, :-1], kind)
    V[:, -1] = option.payoff(S[:, -1])
    target = -q * bs.delta(S[:, :-1], K, tau[:-1], r, hvol[:, :-1], kind)

    hedge = np.empty((P, N))
    cash = np.empty((P, N))
    costs = np.zeros((P, M))
    traded = np.zeros((P, N), dtype=bool)
    growth = np.exp(r * np.diff(t))

    h = np.zeros(P)
    c = -V[:, 0].copy()  # pay for a long option / receive the premium of a short one
    for i in range(N):
        if i % rebalance_every == 0:
            gap = target[:, i] - h
            do = np.ones(P, bool) if (band_arr is None or i == 0) else np.abs(gap) > band_arr[:, i]
            trade = np.where(do, gap, 0.0)
            costs[:, i] = tc * np.abs(trade) * S[:, i]
            c = c - trade * S[:, i] - costs[:, i]
            h = h + trade
            traded[:, i] = do & (trade != 0.0)
        hedge[:, i] = h
        cash[:, i] = c
        c = c * growth[i]

    costs[:, -1] = tc * np.abs(h) * S[:, -1]
    pnl = V[:, -1] + h * S[:, -1] + c - costs[:, -1]
    return HedgeResult(option, r, t, S, np.array(mark), V, hedge, cash, costs, traded, pnl)


def whalley_wilmott_band(S: np.ndarray, t: np.ndarray, option: Option, r: float, sigma,
                         tc: float, risk_aversion: float) -> np.ndarray:
    """Whalley & Wilmott (1997) asymptotically optimal no-trade band, ``(P, N)``.

    Half-width, in shares, of the band around the target delta:

        H = ( 3 e^{-r (T - t)} tc S Gamma^2 / (2 risk_aversion) )^{1/3}

    with ``Gamma`` the gamma of the whole option position. The band is wide
    where gamma is small (little hedging error from waiting) and when costs
    are high, and shrinks as risk aversion grows. It only uses information
    available at ``t_i`` (spot and Greeks at that date).
    """
    S = np.atleast_2d(np.asarray(S, float))
    t = np.asarray(t, float)
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    tau = option.maturity - t[:-1]
    sig = _as_path(sigma, S.shape)[:, :-1]
    gam = option.quantity * bs.gamma(S[:, :-1], option.strike, tau, r, sig, option.kind)
    return np.cbrt(3.0 * np.exp(-r * tau) * tc * S[:, :-1] * gam**2 / (2.0 * risk_aversion))
