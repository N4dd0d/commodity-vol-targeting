import numpy as np
import pandas as pd
import pytest

from voltarget import evaluation, forecasts, models


def test_ewma_uses_data_up_to_the_forecast_day():
    r = pd.Series(np.random.default_rng(0).standard_normal(300) * 0.01, index=pd.bdate_range("2000-01-03", periods=300))
    a = forecasts.ewma_variance(r, 0.06)
    s = r.copy()
    s.iloc[200:] *= 3
    b = forecasts.ewma_variance(s, 0.06)
    pd.testing.assert_series_equal(a.iloc[:200], b.iloc[:200])
    assert a.iloc[199] == pytest.approx(0.94 * a.iloc[198] + 0.06 * r.iloc[199] ** 2)


def test_realized_is_forward_mean_square():
    r = pd.Series([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(forecasts.realized(r, 2).to_numpy(), [6.5, 12.5, np.nan, np.nan])


def test_walk_forward_is_out_of_sample_and_reusable():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("1990-01-01", periods=2300)
    r = pd.Series(0.015 * rng.standard_t(5, len(idx)), index=idx)
    cfg = forecasts.Settings(first_test="1996-01-01", refit_years=10, min_train=1500)
    market, frame, params = forecasts.market_forecasts(("XX1 Comdty", r, cfg, None))
    first = frame["gjr_t_1"].first_valid_index()
    assert first == idx[idx >= "1996-01-01"][0]
    assert frame.loc[: first - pd.Timedelta(days=1), "gjr_t_5"].isna().all()
    _, again, _ = forecasts.market_forecasts(("XX1 Comdty", r, cfg, pd.DataFrame(params)))
    pd.testing.assert_frame_equal(frame, again)
    cut = int((idx < "1996-01-01").sum())
    fit = models.fit(r.to_numpy()[:cut], "gjr_t", warm=params[0] and {k: params[0][k] for k in models.FREE["gjr_t"]})
    assert fit.loglik == pytest.approx(params[0]["loglik"], abs=1e-3)


def test_qlike_is_zero_for_perfect_forecast():
    assert evaluation.qlike(np.array([2.0]), np.array([2.0]))[0] == 0.0
    assert evaluation.qlike(np.array([2.0]), np.array([1.0]))[0] > 0.0


def test_risk_targeting_and_shocks(fc):
    risk, blocks = evaluation.risk_targeting(fc, start="2000-06-01")
    assert set(risk.model) == set(forecasts.FORECASTERS)
    assert risk.loc[risk.model == "ewma_slow", "mean_ratio"].iloc[0] == pytest.approx(1 / np.sqrt(1.1), rel=0.1)
    f = fc["AA1 Comdty"]
    f.iloc[400, 0] = 0.2
    events, paths = evaluation.shock_events(fc, start="2000-06-01")
    assert len(events) == 1 and events.market.iloc[0] == "AA1 Comdty"
    np.testing.assert_allclose(paths["static"][0], 1.0)
    summary = evaluation.shock_summary(events)
    assert (summary.n > 0).all()
