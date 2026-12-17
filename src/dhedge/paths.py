"""Monte Carlo path generators for the underlying (and for an implied-vol mark).

Every generator returns arrays of shape ``(n_paths, n_steps + 1)`` whose first
column is the initial value, together with the time grid where relevant.
"""

from __future__ import annotations

import numpy as np


def time_grid(T: float, n_steps: int) -> np.ndarray:
    """Uniform grid ``[0, dt, ..., T]`` with ``n_steps + 1`` points."""
    return np.linspace(0.0, T, n_steps + 1)


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _normals(rng: np.random.Generator, shape: tuple[int, int], antithetic: bool) -> np.ndarray:
    """Standard normals; with ``antithetic`` the second half of paths mirrors the first."""
    if not antithetic:
        return rng.standard_normal(shape)
    if shape[0] % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    half = rng.standard_normal((shape[0] // 2, shape[1]))
    return np.concatenate([half, -half])


def _from_log_increments(x0: float, log_inc: np.ndarray) -> np.ndarray:
    out = np.empty((log_inc.shape[0], log_inc.shape[1] + 1))
    out[:, 0] = x0
    out[:, 1:] = x0 * np.exp(np.cumsum(log_inc, axis=1))
    return out


def gbm(S0: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int,
        rng=None, antithetic: bool = False) -> np.ndarray:
    """Geometric Brownian motion, simulated exactly in log space.

    With ``antithetic=True`` paths come in mirrored pairs (Z, -Z), which
    reduces the variance of Monte Carlo estimates of monotone payoffs.
    """
    rng = _rng(rng)
    dt = T / n_steps
    z = _normals(rng, (n_paths, n_steps), antithetic)
    return _from_log_increments(S0, (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)


def heston(S0: float, v0: float, mu: float, kappa: float, theta: float, xi: float,
           rho: float, T: float, n_steps: int, n_paths: int, rng=None):
    """Heston stochastic volatility with a full-truncation Euler scheme.

    dS/S = mu dt + sqrt(v) dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,
    corr(dW1, dW2) = rho.  Returns ``(S, v)``.
    """
    rng = _rng(rng)
    dt = T / n_steps
    v = np.empty((n_paths, n_steps + 1))
    log_inc = np.empty((n_paths, n_steps))
    v[:, 0] = v0
    for i in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v[:, i], 0.0)
        log_inc[:, i] = (mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v[:, i + 1] = v[:, i] + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    return _from_log_increments(S0, log_inc), np.maximum(v, 0.0)


def merton_jump(S0: float, mu: float, sigma: float, lam: float, jump_mean: float,
                jump_std: float, T: float, n_steps: int, n_paths: int, rng=None,
                antithetic: bool = False) -> np.ndarray:
    """Merton jump-diffusion: GBM plus compound-Poisson lognormal jumps.

    The drift is compensated so that ``E[S_T] = S0 exp(mu T)``. Total annual
    variance of log returns is ``sigma**2 + lam * (jump_mean**2 + jump_std**2)``.
    """
    rng = _rng(rng)
    dt = T / n_steps
    k = np.exp(jump_mean + 0.5 * jump_std**2) - 1.0
    z = _normals(rng, (n_paths, n_steps), antithetic)  # jumps are not mirrored
    n_jumps = rng.poisson(lam * dt, (n_paths, n_steps))
    jumps = n_jumps * jump_mean + np.sqrt(n_jumps) * jump_std * rng.standard_normal((n_paths, n_steps))
    log_inc = (mu - 0.5 * sigma**2 - lam * k) * dt + sigma * np.sqrt(dt) * z + jumps
    return _from_log_increments(S0, log_inc)


def gbm_with_implied_vol(S0: float, mu: float, sigma_real: float, iv0: float,
                         iv_long_run: float, iv_kappa: float, iv_volvol: float,
                         spot_vol_corr: float, T: float, n_steps: int, n_paths: int,
                         rng=None):
    """GBM spot plus a stylised *implied-vol mark* used to value the option.

    The spot realises a constant volatility ``sigma_real``. The implied vol
    used for mark-to-market follows a log-Ornstein-Uhlenbeck process, negatively
    correlated with spot returns (the usual equity "leverage" pattern). This is
    a market-making P&L setup: the book is marked at a moving implied vol, so
    vega, vanna and volga P&L appear in the attribution.  Returns ``(S, iv)``.
    """
    rng = _rng(rng)
    dt = T / n_steps
    z1 = rng.standard_normal((n_paths, n_steps))
    z2 = spot_vol_corr * z1 + np.sqrt(1.0 - spot_vol_corr**2) * rng.standard_normal((n_paths, n_steps))
    S = _from_log_increments(S0, (mu - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * z1)
    x = np.empty((n_paths, n_steps + 1))
    x[:, 0] = np.log(iv0)
    target = np.log(iv_long_run)
    for i in range(n_steps):
        x[:, i + 1] = x[:, i] + iv_kappa * (target - x[:, i]) * dt + iv_volvol * np.sqrt(dt) * z2[:, i]
    return S, np.exp(x)
