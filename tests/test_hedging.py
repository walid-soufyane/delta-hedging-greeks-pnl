import numpy as np
import pytest

from dhedge import (
    Option,
    attribute,
    paths,
    realized_gamma_pnl,
    simulate_hedge,
    vol_carry_prediction,
    whalley_wilmott_band,
)
from dhedge import black_scholes as bs

S0, K, T, R, SIG = 100.0, 100.0, 0.25, 0.02, 0.2


def _gbm(sigma=SIG, n_steps=252, n_paths=4000, seed=0):
    return paths.gbm(S0, 0.05, sigma, T, n_steps, n_paths, rng=seed), paths.time_grid(T, n_steps)


def test_unhedged_equals_payoff_minus_premium():
    """A static hedge (only traded at t0) leaves premium + initial-delta stock P&L - payoff."""
    S, t = _gbm(n_paths=10)
    opt = Option(K, T, "call", quantity=-1.0)
    res = simulate_hedge(S, t, opt, R, SIG, rebalance_every=10_000)  # only trades at t0
    premium = float(bs.price(S0, K, T, R, SIG))
    d0 = float(bs.delta(S0, K, T, R, SIG))
    expected = premium * np.exp(R * T) - np.maximum(S[:, -1] - K, 0) + d0 * (S[:, -1] - S0 * np.exp(R * T))
    assert np.allclose(res.pnl, expected)


def test_hedge_error_is_centred_and_shrinks_with_frequency():
    S, t = _gbm(n_steps=256)
    opt = Option(K, T)
    stds = []
    for k in (16, 4, 1):
        res = simulate_hedge(S, t, opt, R, SIG, rebalance_every=k)
        assert abs(res.pnl.mean()) < 4 * res.pnl.std() / np.sqrt(len(res.pnl)) + 0.01
        stds.append(res.pnl.std())
    assert stds[0] > stds[1] > stds[2]
    # 16x more rebalancing should cut the error by about 4x (1/sqrt(N) law)
    assert stds[0] / stds[2] == pytest.approx(4.0, rel=0.2)


def test_hedging_at_realised_vol_locks_in_price_difference():
    """Sell at implied 30%, hedge with the true 20% vol: P&L ~ V(30%) - V(20%), almost riskless."""
    S, t = _gbm(sigma=0.2, n_steps=500)
    opt = Option(K, T, quantity=-1.0)
    res = simulate_hedge(S, t, opt, R, mark_vol=0.30, hedge_vol=0.20)
    locked = float(bs.price(S0, K, T, R, 0.30) - bs.price(S0, K, T, R, 0.20)) * np.exp(R * T)
    assert res.pnl.mean() == pytest.approx(locked, rel=0.02)
    assert res.pnl.std() < 0.1 * locked


def test_short_option_loses_when_realised_above_implied():
    S, t = _gbm(sigma=0.30)
    res = simulate_hedge(S, t, Option(K, T, quantity=-1.0), R, SIG)
    pred = vol_carry_prediction(res, realized_vol=0.30)
    assert res.pnl.mean() < 0
    assert res.pnl.mean() == pytest.approx(pred.mean(), rel=0.1)


def test_transaction_costs_reduce_pnl_and_band_trades_less():
    S, t = _gbm(n_paths=1000)
    opt = Option(K, T)
    free = simulate_hedge(S, t, opt, R, SIG)
    costly = simulate_hedge(S, t, opt, R, SIG, tc=0.001)
    banded = simulate_hedge(S, t, opt, R, SIG, tc=0.001, band=0.05)
    assert np.allclose(free.costs, 0)
    assert costly.pnl.mean() < free.pnl.mean()
    assert np.allclose(free.pnl - costly.pnl, costly.total_costs)
    assert banded.n_trades.mean() < costly.n_trades.mean()
    assert banded.total_costs.mean() < costly.total_costs.mean()


def test_attribution_sums_exactly_to_pnl():
    S, iv = paths.gbm_with_implied_vol(S0, 0.0, 0.2, 0.2, 0.2, 3.0, 0.8, -0.7, T, 252, 2000, rng=5)
    t = paths.time_grid(T, 252)
    res = simulate_hedge(S, t, Option(K, T, "put", quantity=2.0), R, mark_vol=iv, rebalance_every=4, tc=5e-4)
    tot = attribute(res).totals()
    assert np.allclose(tot["total"], res.pnl, atol=1e-9)


def test_attribution_unexplained_is_small():
    S, iv = paths.gbm_with_implied_vol(S0, 0.0, 0.2, 0.2, 0.2, 3.0, 0.8, -0.7, T, 252, 2000, rng=6)
    t = paths.time_grid(T, 252)
    res = simulate_hedge(S, t, Option(K, T), R, mark_vol=iv)
    tot = attribute(res).totals()
    assert tot["unexplained"].std() < 0.1 * tot["gamma"].std()
    assert tot["unexplained"].std() < 0.1 * tot["vega"].std()
    # with daily-or-finer hedging at the mark vol, net delta P&L is zero by construction
    assert np.allclose(tot["net_delta"], 0, atol=1e-10)


def test_rejects_mismatched_grid():
    S, t = _gbm(n_paths=5)
    with pytest.raises(ValueError):
        simulate_hedge(S, t, Option(K, 2 * T), R, SIG)


@pytest.mark.parametrize("kwargs", [
    dict(strike=100, maturity=T, kind="straddle"),
    dict(strike=-1, maturity=T),
    dict(strike=100, maturity=0.0),
    dict(strike=100, maturity=T, quantity=0.0),
])
def test_option_validation(kwargs):
    with pytest.raises(ValueError):
        Option(**kwargs)


def test_engine_rejects_bad_inputs():
    S, t = _gbm(n_paths=5)
    opt = Option(K, T)
    with pytest.raises(ValueError):
        simulate_hedge(S, t, opt, R, SIG, tc=-0.001)
    with pytest.raises(ValueError):
        simulate_hedge(-S, t, opt, R, SIG)
    with pytest.raises(ValueError):
        simulate_hedge(S, t, opt, R, SIG, rebalance_every=0)


def test_portfolio_value_starts_at_zero_and_ends_at_pnl():
    S, t = _gbm(n_paths=200)
    res = simulate_hedge(S, t, Option(K, T), R, SIG, rebalance_every=3, tc=1e-3)
    pv = res.portfolio_value()
    assert pv.shape == S.shape
    assert np.all(pv[:, 0] == 0)
    assert np.allclose(pv[:, -1], res.pnl)


def test_portfolio_value_steps_match_attribution():
    S, t = _gbm(n_paths=200)
    res = simulate_hedge(S, t, Option(K, T, "put", 3.0), R, SIG, tc=1e-3)
    pv = res.portfolio_value()
    steps = sum(attribute(res).steps.values())
    # between dates, the book value moves by the step P&L
    assert np.allclose(np.cumsum(steps, axis=1)[:, :-1], pv[:, 1:-1])


def test_to_frame_has_one_row_per_date():
    S, t = _gbm(n_paths=3)
    df = simulate_hedge(S, t, Option(K, T), R, SIG).to_frame(path=1)
    assert len(df) == len(t)
    assert df["spot"].iloc[-1] == S[1, -1]
    assert np.isnan(df["shares"].iloc[-1])


def test_realized_gamma_pnl_explains_each_path():
    """Gamma rent on realised returns explains the hedged P&L path by path."""
    S, t = _gbm(sigma=0.25, n_steps=63)
    res = simulate_hedge(S, t, Option(K, T), R, SIG)
    pred = realized_gamma_pnl(res)
    assert np.corrcoef(pred, res.pnl)[0, 1] > 0.95
    # far better than the constant-vol average prediction, which ignores path dispersion
    resid_path = np.std(res.pnl - pred)
    resid_avg = np.std(res.pnl - vol_carry_prediction(res, 0.25))
    assert resid_path < 0.4 * resid_avg


def test_whalley_wilmott_band_shape_and_monotonicity():
    S, t = _gbm(n_paths=50)
    opt = Option(K, T)
    tight = whalley_wilmott_band(S, t, opt, R, SIG, tc=1e-3, risk_aversion=10.0)
    loose = whalley_wilmott_band(S, t, opt, R, SIG, tc=1e-3, risk_aversion=0.1)
    assert tight.shape == (50, len(t) - 1)
    assert np.all(tight >= 0) and np.all(loose >= tight)
    live = tight > 1e-12  # deep OTM gamma underflows to 0
    assert np.allclose(loose[live] / tight[live], 100 ** (1 / 3))  # H scales like risk_aversion^(-1/3)


def test_state_dependent_band_matches_scalar_band():
    S, t = _gbm(n_paths=300)
    opt = Option(K, T)
    a = simulate_hedge(S, t, opt, R, SIG, band=0.05, tc=1e-3)
    b = simulate_hedge(S, t, opt, R, SIG, band=np.full((300, len(t) - 1), 0.05), tc=1e-3)
    assert np.allclose(a.pnl, b.pnl)


def test_whalley_wilmott_beats_fixed_band_at_similar_cost():
    S, t = _gbm(n_steps=256, n_paths=3000, seed=9)
    opt = Option(K, T)
    ww = simulate_hedge(S, t, opt, R, SIG, tc=1e-3,
                        band=whalley_wilmott_band(S, t, opt, R, SIG, tc=1e-3, risk_aversion=1.0))
    risk_ww, cost_ww = (ww.pnl + ww.total_costs).std(), ww.total_costs.mean()
    # find the fixed band with the closest expected cost and compare the residual risk
    fixed = [simulate_hedge(S, t, opt, R, SIG, tc=1e-3, band=b) for b in np.linspace(0.005, 0.3, 40)]
    best = min(fixed, key=lambda f: abs(f.total_costs.mean() - cost_ww))
    assert risk_ww < (best.pnl + best.total_costs).std()


# --- symmetry and no-arbitrage identities ------------------------------------

def test_long_is_mirror_of_short_without_costs():
    S, t = _gbm(n_paths=500)
    short = simulate_hedge(S, t, Option(K, T, "call", -1.0), R, SIG, rebalance_every=5)
    long_ = simulate_hedge(S, t, Option(K, T, "call", +1.0), R, SIG, rebalance_every=5)
    assert np.allclose(long_.pnl, -short.pnl)


def test_pnl_scales_linearly_with_quantity():
    S, t = _gbm(n_paths=500)
    one = simulate_hedge(S, t, Option(K, T, "put", -1.0), R, SIG, tc=1e-3)
    three = simulate_hedge(S, t, Option(K, T, "put", -3.0), R, SIG, tc=1e-3)
    assert np.allclose(three.pnl, 3 * one.pnl)


@pytest.mark.parametrize("every", [1, 7, 63])
def test_hedged_synthetic_forward_has_zero_pnl(every):
    """Long call + short put = forward, whose delta is exactly 1: the hedged book is riskless.

    Put-call parity makes the combined P&L zero on every path, whatever the
    rebalancing frequency and whatever the vol the stock actually realises.
    """
    S, t = _gbm(sigma=0.45, n_paths=500)
    call = simulate_hedge(S, t, Option(K, T, "call", +1.0), R, SIG, rebalance_every=every)
    put = simulate_hedge(S, t, Option(K, T, "put", -1.0), R, SIG, rebalance_every=every)
    assert np.allclose(call.pnl + put.pnl, 0.0, atol=1e-9)


def test_band_zero_is_identical_to_continuous_rebalancing():
    S, t = _gbm(n_paths=300)
    opt = Option(K, T)
    every = simulate_hedge(S, t, opt, R, SIG, tc=1e-3)
    band0 = simulate_hedge(S, t, opt, R, SIG, tc=1e-3, band=0.0)
    assert np.allclose(every.pnl, band0.pnl)
