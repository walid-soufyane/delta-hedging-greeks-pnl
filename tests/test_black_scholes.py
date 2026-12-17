import numpy as np
import pytest

from dhedge import black_scholes as bs

S, K, TAU, R, SIG = 105.0, 100.0, 0.5, 0.03, 0.25


def test_put_call_parity():
    c = bs.price(S, K, TAU, R, SIG, "call")
    p = bs.price(S, K, TAU, R, SIG, "put")
    assert c - p == pytest.approx(S - K * np.exp(-R * TAU), abs=1e-10)


def test_known_value():
    # Hull, "Options, Futures and Other Derivatives", Example 15.6: c = 4.76
    assert bs.price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.759, abs=1e-3)


def test_expiry_returns_intrinsic():
    assert bs.price(110.0, 100.0, 0.0, R, SIG, "call") == 10.0
    assert bs.price(90.0, 100.0, 0.0, R, SIG, "put") == 10.0


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    hS, hs, ht = 1e-3, 1e-5, 1e-6
    p = lambda s=S, tau=TAU, vol=SIG: bs.price(s, K, tau, R, vol, kind)
    d = lambda s=S, vol=SIG: bs.delta(s, K, TAU, R, vol, kind)
    v = lambda vol: bs.vega(S, K, TAU, R, vol, kind)

    assert bs.delta(S, K, TAU, R, SIG, kind) == pytest.approx((p(S + hS) - p(S - hS)) / (2 * hS), rel=1e-6)
    assert bs.gamma(S, K, TAU, R, SIG, kind) == pytest.approx((p(S + hS) - 2 * p() + p(S - hS)) / hS**2, rel=1e-4)
    assert bs.vega(S, K, TAU, R, SIG, kind) == pytest.approx((p(vol=SIG + hs) - p(vol=SIG - hs)) / (2 * hs), rel=1e-6)
    # theta is d/dt = -d/dtau
    assert bs.theta(S, K, TAU, R, SIG, kind) == pytest.approx(-(p(tau=TAU + ht) - p(tau=TAU - ht)) / (2 * ht), rel=1e-5)
    assert bs.vanna(S, K, TAU, R, SIG, kind) == pytest.approx((d(vol=SIG + hs) - d(vol=SIG - hs)) / (2 * hs), rel=1e-5)
    assert bs.volga(S, K, TAU, R, SIG, kind) == pytest.approx((v(SIG + hs) - v(SIG - hs)) / (2 * hs), rel=1e-5)


def test_black_scholes_pde():
    """theta + 1/2 sigma^2 S^2 gamma + r S delta - r V = 0."""
    g = bs.greeks(S, K, TAU, R, SIG, "call")
    lhs = g["theta"] + 0.5 * SIG**2 * S**2 * g["gamma"] + R * S * g["delta"] - R * g["price"]
    assert lhs == pytest.approx(0.0, abs=1e-10)


def test_implied_vol_roundtrip():
    target = float(bs.price(S, K, TAU, R, 0.37, "put"))
    assert bs.implied_vol(target, S, K, TAU, R, "put") == pytest.approx(0.37, abs=1e-8)


def test_vectorised():
    spots = np.linspace(80, 120, 5)
    assert bs.delta(spots, K, TAU, R, SIG).shape == (5,)
    assert np.all(np.diff(bs.delta(spots, K, TAU, R, SIG)) > 0)


def test_bad_kind():
    with pytest.raises(ValueError):
        bs.price(S, K, TAU, R, SIG, "straddle")
