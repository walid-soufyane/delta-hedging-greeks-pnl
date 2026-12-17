import numpy as np
import pytest

from dhedge import paths


def test_gbm_moments():
    S = paths.gbm(100.0, 0.05, 0.2, 1.0, 50, 200_000, rng=0)
    assert S.shape == (200_000, 51)
    assert S[:, 0].min() == S[:, 0].max() == 100.0
    assert S[:, -1].mean() == pytest.approx(100 * np.exp(0.05), rel=5e-3)
    assert np.log(S[:, -1] / 100).std() == pytest.approx(0.2, rel=1e-2)


def test_heston_reduces_to_gbm_without_volvol():
    S, v = paths.heston(100.0, 0.04, 0.0, 2.0, 0.04, 0.0, -0.7, 1.0, 100, 100_000, rng=1)
    assert np.allclose(v, 0.04)
    assert np.log(S[:, -1] / 100).std() == pytest.approx(0.2, rel=1e-2)


def test_heston_mean_is_martingale():
    S, v = paths.heston(100.0, 0.04, 0.0, 3.0, 0.04, 0.5, -0.7, 0.5, 200, 100_000, rng=2)
    assert S[:, -1].mean() == pytest.approx(100.0, rel=5e-3)
    assert v.min() >= 0


def test_merton_compensated_drift_and_variance():
    lam, jm, js, sigma = 1.0, -0.1, 0.1, 0.15
    S = paths.merton_jump(100.0, 0.0, sigma, lam, jm, js, 1.0, 50, 400_000, rng=3)
    assert S[:, -1].mean() == pytest.approx(100.0, rel=5e-3)
    total_var = sigma**2 + lam * (jm**2 + js**2)
    assert np.log(S[:, -1] / 100).var() == pytest.approx(total_var, rel=3e-2)


def test_implied_vol_mark_is_positive_and_starts_at_iv0():
    S, iv = paths.gbm_with_implied_vol(100, 0, 0.2, 0.22, 0.2, 3.0, 0.8, -0.7, 0.25, 63, 1000, rng=4)
    assert S.shape == iv.shape == (1000, 64)
    assert np.all(iv > 0) and np.allclose(iv[:, 0], 0.22)


def test_antithetic_pairs_mirror_each_other():
    S = paths.gbm(100.0, 0.0, 0.2, 1.0, 10, 6, rng=7, antithetic=True)
    log_ret = np.log(S[:, 1:] / S[:, :-1])
    drift = -0.5 * 0.2**2 * 0.1
    assert np.allclose(log_ret[:3] - drift, -(log_ret[3:] - drift))


def test_antithetic_reduces_variance_of_call_estimate():
    def estimate(seed, anti):
        S = paths.gbm(100.0, 0.0, 0.2, 1.0, 1, 2000, rng=seed, antithetic=anti)
        return np.maximum(S[:, -1] - 100, 0).mean()
    plain = np.std([estimate(s, False) for s in range(200)])
    anti = np.std([estimate(s, True) for s in range(200)])
    assert anti < 0.8 * plain


def test_antithetic_needs_even_paths():
    with pytest.raises(ValueError):
        paths.gbm(100.0, 0.0, 0.2, 1.0, 10, 5, rng=0, antithetic=True)
