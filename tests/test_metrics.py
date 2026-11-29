import numpy as np
import pandas as pd
import pytest

from voltarget import metrics


def _pair(n=4000, edge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n)
    a = 0.01 * (0.8 * common + 0.6 * rng.standard_normal(n)) + 0.0004 + edge
    b = 0.01 * (0.8 * common + 0.6 * rng.standard_normal(n)) + 0.0004
    return a, b


def test_identical_series_have_zero_sharpe_difference():
    a, _ = _pair()
    with np.errstate(all="ignore"):
        out = metrics.sharpe_difference(a, a + 0.0)
    assert out["diff"] == pytest.approx(0.0, abs=1e-12)


def test_hac_test_matches_iid_formula_without_autocorrelation():
    a, b = _pair(n=20000)
    hac = metrics.sharpe_difference(a, b, lags=0)
    sa, sb = a.mean() / a.std(), b.mean() / b.std()
    rho = np.corrcoef(a, b)[0, 1]
    var = (2 - 2 * rho + 0.5 * (sa**2 + sb**2 - 2 * sa * sb * rho**2)) / len(a)
    assert hac["se"] / np.sqrt(252) == pytest.approx(np.sqrt(var), rel=0.03)


def test_tests_detect_a_real_difference():
    a, b = _pair(edge=0.0008)
    assert metrics.sharpe_difference(a, b)["p_hac"] < 0.01
    assert metrics.sharpe_difference_bootstrap(a, b, draws=300) < 0.02
    a, b = _pair(seed=3)
    assert metrics.sharpe_difference_bootstrap(a, b, draws=300) > 0.05


def test_spanning_recovers_alpha_and_beta():
    rng = np.random.default_rng(1)
    b = 0.01 * rng.standard_normal(20000)
    a = 0.0002 + 0.7 * b + 0.002 * rng.standard_normal(20000)
    out = metrics.spanning(a, b)
    assert out["beta"] == pytest.approx(0.7, abs=0.01)
    assert out["alpha"] == pytest.approx(0.0002 * 252, rel=0.1)


def test_breakeven_cost():
    a, b = _pair(edge=0.0004)
    ga, gb = pd.Series(a), pd.Series(b)
    ca, cb = pd.Series(np.full(len(a), 0.5)), pd.Series(np.full(len(a), 0.1))
    c = metrics.breakeven_cost(ga, ca, gb, cb)
    assert metrics.sharpe(ga - 1e-4 * c * ca) == pytest.approx(metrics.sharpe(gb - 1e-4 * c * cb), abs=1e-9)
    assert np.isnan(metrics.breakeven_cost(gb, cb, ga, ca))


def test_drawdown_and_summary():
    r = pd.Series([0.1, -0.5, 0.2, 0.0], index=pd.bdate_range("2020-01-01", periods=4))
    assert metrics.drawdown(r).min() == pytest.approx(-0.5)
    assert metrics.default_lags(100) == 4
