import numpy as np
import pandas as pd

from voltarget import portfolio
from voltarget.portfolio import Spec


def test_weekly_rebalance_days_are_last_trading_day_of_week():
    idx = pd.bdate_range("2024-01-01", "2024-01-31").drop(pd.Timestamp("2024-01-12"))
    days = idx[portfolio.rebalance_days(idx, "weekly")]
    assert list(days.strftime("%Y-%m-%d")) == ["2024-01-05", "2024-01-11", "2024-01-19", "2024-01-26", "2024-01-31"]
    assert portfolio.rebalance_days(idx, "daily").all()
    assert idx[portfolio.rebalance_days(idx, "monthly")][-1] == pd.Timestamp("2024-01-31")


def test_long_weights_are_inverse_vol_over_n(fc):
    inputs = portfolio.prepare(fc, start="2001-06-01")
    w, bind = portfolio.weights(inputs, "ewma_slow", Spec(strategy="long", rebalance="daily"))
    assert bind == 0.0
    row = w.loc["2002-06-03"]
    sigma = np.sqrt(252 * np.array([fc[m]["ewma_slow_1"].iloc[0] for m in w.columns]))
    np.testing.assert_allclose(row.to_numpy(), 0.40 / sigma / 3, rtol=1e-12)


def test_weights_change_only_on_rebalance_days(fc):
    inputs = portfolio.prepare(fc, start="2001-06-01")
    w, _ = portfolio.weights(inputs, "gjr_t", Spec(strategy="trend", rebalance="weekly"))
    keep = portfolio.rebalance_days(w.index, "weekly")
    changed = (w.diff().abs().sum(axis=1) > 0).to_numpy()
    assert not (changed[1:] & ~keep[1:]).any()


def test_no_look_ahead(fc):
    spec = Spec(strategy="trend", rebalance="daily")
    base = portfolio.weights(portfolio.prepare(fc, start="2001-06-01"), "ewma_fast", spec)[0]
    cut = pd.Timestamp("2002-06-03")
    moved = {k: v.copy() for k, v in fc.items()}
    for f in moved.values():
        f.loc[f.index > cut, "r"] *= -5.0
    other = portfolio.weights(portfolio.prepare(moved, start="2001-06-01"), "ewma_fast", spec)[0]
    pd.testing.assert_frame_equal(base.loc[:cut], other.loc[:cut])


def test_backtest_pnl_and_costs(fc):
    inputs = portfolio.prepare(fc, start="2001-06-01")
    spec = Spec(strategy="long", rebalance="monthly")
    bt = portfolio.backtest(inputs, "static", spec)
    w, _ = portfolio.weights(inputs, "static", spec)
    day = bt.index[10]
    prev = w.index[w.index.get_loc(day) - 1]
    expect = (w.loc[prev] * np.expm1(inputs.returns.loc[day].fillna(0.0))).sum()
    assert bt.gross.loc[day] == np.float64(expect)
    assert (bt.cost_base >= bt.turnover).all()
    np.testing.assert_allclose(portfolio.net(bt, 10.0), bt.gross - 1e-3 * bt.cost_base)
    assert abs(bt.gross.std() * portfolio.scaling(bt) * np.sqrt(252) - 0.10) < 1e-12


def test_floor_caps_leverage(fc):
    for f in fc.values():
        f["gjr_t_5"] = f["static_5"] * 1e-4
    inputs = portfolio.prepare(fc, start="2001-06-01")
    sigma, bind = portfolio.forecast_vol(inputs, "gjr_t", Spec())
    assert bind == 1.0
    np.testing.assert_allclose(sigma.iloc[-1].to_numpy(), 0.25 * np.sqrt(252 * inputs.variance[("static", 5)].iloc[-1].to_numpy()))
