import numpy as np
import pytest

from voltarget import filters, models

GJR = {"mu": 0.0, "omega": 0.05, "alpha": 0.06, "gamma": 0.04, "beta": 0.90, "nu": 7.0}
SPLIT = {"mu": 0.0, "omega": 0.04, "alpha": 0.05, "gamma": 0.03, "beta": 0.92, "pi": 0.05, "m": -0.5, "s": 2.5, "rho": 0.6, "aj": 0.10, "gj": 0.05}
ARJI = {**SPLIT, "prho": 0.95, "pshare": 0.2}
ARJI_STRONG = {**SPLIT, "pi": 0.1, "prho": 0.98, "pshare": 0.8}


def _fit(model, params):
    return models.Fit(model, params, 0.0, 1000, 1.5)


def _returns(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    return 0.015 * rng.standard_t(5, n)


@pytest.mark.parametrize("model,params", [("gjr_t", GJR), ("jump_split", SPLIT), ("arji_split", ARJI)])
def test_one_day_forecast_is_next_filter_variance(model, params):
    f = _fit(model, params)
    path = models.filtered(_returns(), f)
    v1 = models.horizon_variance(f, path, 1)
    np.testing.assert_allclose(v1[:-1], path["var"][1:], rtol=1e-12)


def test_gjr_horizon_matches_closed_form():
    f = _fit("gjr_t", GJR)
    path = models.filtered(_returns(1), f)
    phi = GJR["alpha"] + 0.5 * GJR["gamma"] + GJR["beta"]
    lr = GJR["omega"] / (1 - phi) / models.SCALE**2
    h1 = path["hc_next"]
    expect = np.mean([lr + phi**j * (h1 - lr) for j in range(21)], axis=0)
    np.testing.assert_allclose(models.horizon_variance(f, path, 21), expect, rtol=1e-10)


@pytest.mark.parametrize("model,params", [("jump_split", SPLIT), ("arji_split", ARJI), ("arji_split", ARJI_STRONG)])
def test_horizon_variance_matches_monte_carlo(model, params):
    f = _fit(model, params)
    path = models.filtered(_returns(2), f)
    t = int(np.argmax(path["hj_next"]))
    p = models.full_params(model, params)
    s2 = models.SCALE**2
    sims = np.array(
        [
            filters.simulate(10, 0.0, p["omega"], p["alpha"], p["gamma"], p["beta"], p["nu"], p["pi"], p["m"], p["s"], p["rho"], p["aj"], p["gj"], p["prho"], p["pg"], False,
                             path["hc_next"][t] * s2, path["hj_next"][t] * s2, path["pi_next"][t], seed)
            for seed in range(20000)
        ]
    ) / models.SCALE
    mc = (sims**2).mean()
    se = (sims**2).mean(axis=1).std() / np.sqrt(len(sims))
    assert abs(models.horizon_variance(f, path, 10)[t] - mc) < 4 * se


def test_fit_recovers_gjr_persistence():
    p = models.full_params("gjr_t", GJR)
    x = filters.simulate(4000, 0.0, p["omega"], p["alpha"], p["gamma"], p["beta"], p["nu"], 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 1.5, 0.0, 0.0, 7) / models.SCALE
    f = models.fit(x, "gjr_t")
    est = f.params["alpha"] + 0.5 * f.params["gamma"] + f.params["beta"]
    assert est == pytest.approx(0.98, abs=0.03)


def test_downside_variance_matches_total_variance_for_symmetric_returns():
    import numpy as np
    import pandas as pd

    from voltarget.forecasts import downside_variance, ewma_variance

    r = pd.Series(np.random.default_rng(1).standard_normal(200_000) * 0.01)
    down = downside_variance(r, 1 / 61).iloc[1000:].mean()
    total = ewma_variance(r, 1 / 61).iloc[1000:].mean()
    assert abs(down / total - 1) < 0.02
    assert downside_variance(pd.Series([0.01] * 100), 1 / 61).iloc[-1] == 0.0
