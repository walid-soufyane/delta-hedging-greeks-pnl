"""Black-Scholes pricing and Greeks for European options (no dividends).

All functions are vectorised with NumPy broadcasting: ``S``, ``tau`` and
``sigma`` may be scalars or arrays of compatible shapes.

Conventions
-----------
* ``tau`` is the time to maturity in years.
* ``theta`` is the derivative with respect to *calendar time* t (per year),
  i.e. ``dV/dt = -dV/dtau``. It is usually negative for a long option.
* ``vega`` is per unit of volatility (1.00 = 100 vol points), not per 1%.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

_TINY = 1e-12


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def d1_d2(S, K, tau, r, sigma):
    """Return the standard ``d1`` and ``d2`` terms."""
    S, tau, sigma = np.asarray(S, float), np.asarray(tau, float), np.asarray(sigma, float)
    tau = np.maximum(tau, _TINY)
    vol_sqrt = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / vol_sqrt
    return d1, d1 - vol_sqrt


def price(S, K, tau, r, sigma, kind: str = "call"):
    """Black-Scholes price. Returns the intrinsic value when ``tau <= 0``."""
    _check_kind(kind)
    S, tau = np.asarray(S, float), np.asarray(tau, float)
    d1, d2 = d1_d2(S, K, tau, r, sigma)
    df = np.exp(-r * np.maximum(tau, 0.0))
    if kind == "call":
        value = S * norm.cdf(d1) - K * df * norm.cdf(d2)
        intrinsic = np.maximum(S - K, 0.0)
    else:
        value = K * df * norm.cdf(-d2) - S * norm.cdf(-d1)
        intrinsic = np.maximum(K - S, 0.0)
    return np.where(tau > 0, value, intrinsic)


def delta(S, K, tau, r, sigma, kind: str = "call"):
    """dV/dS."""
    _check_kind(kind)
    d1, _ = d1_d2(S, K, tau, r, sigma)
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0


def gamma(S, K, tau, r, sigma, kind: str = "call"):
    """d2V/dS2 (identical for calls and puts)."""
    _check_kind(kind)
    d1, _ = d1_d2(S, K, tau, r, sigma)
    tau = np.maximum(np.asarray(tau, float), _TINY)
    return norm.pdf(d1) / (np.asarray(S, float) * sigma * np.sqrt(tau))


def vega(S, K, tau, r, sigma, kind: str = "call"):
    """dV/dsigma (identical for calls and puts)."""
    _check_kind(kind)
    d1, _ = d1_d2(S, K, tau, r, sigma)
    tau = np.maximum(np.asarray(tau, float), _TINY)
    return np.asarray(S, float) * norm.pdf(d1) * np.sqrt(tau)


def theta(S, K, tau, r, sigma, kind: str = "call"):
    """dV/dt with respect to calendar time, per year."""
    _check_kind(kind)
    S = np.asarray(S, float)
    d1, d2 = d1_d2(S, K, tau, r, sigma)
    tau = np.maximum(np.asarray(tau, float), _TINY)
    decay = -S * norm.pdf(d1) * sigma / (2.0 * np.sqrt(tau))
    carry = r * K * np.exp(-r * tau)
    if kind == "call":
        return decay - carry * norm.cdf(d2)
    return decay + carry * norm.cdf(-d2)


def vanna(S, K, tau, r, sigma, kind: str = "call"):
    """d2V/(dS dsigma) = d(delta)/dsigma (identical for calls and puts)."""
    _check_kind(kind)
    d1, d2 = d1_d2(S, K, tau, r, sigma)
    return -norm.pdf(d1) * d2 / sigma


def volga(S, K, tau, r, sigma, kind: str = "call"):
    """d2V/dsigma2, also called vomma (identical for calls and puts)."""
    d1, d2 = d1_d2(S, K, tau, r, sigma)
    return vega(S, K, tau, r, sigma, kind) * d1 * d2 / sigma


def greeks(S, K, tau, r, sigma, kind: str = "call") -> dict[str, np.ndarray]:
    """All first- and second-order Greeks used in the P&L attribution."""
    return {
        "price": price(S, K, tau, r, sigma, kind),
        "delta": delta(S, K, tau, r, sigma, kind),
        "gamma": gamma(S, K, tau, r, sigma, kind),
        "vega": vega(S, K, tau, r, sigma, kind),
        "theta": theta(S, K, tau, r, sigma, kind),
        "vanna": vanna(S, K, tau, r, sigma, kind),
        "volga": volga(S, K, tau, r, sigma, kind),
    }


def implied_vol(target_price: float, S: float, K: float, tau: float, r: float,
                kind: str = "call", lo: float = 1e-4, hi: float = 5.0) -> float:
    """Invert the Black-Scholes formula for a single price with Brent's method."""
    return brentq(lambda s: float(price(S, K, tau, r, s, kind)) - target_price, lo, hi)
