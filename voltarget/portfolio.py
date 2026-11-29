"""Volatility-targeted long-only and time-series momentum portfolios of commodity futures.

Position of market ``i`` set at the close of rebalancing day ``t`` and held until the next rebalancing day:

    w_i,t = s_i,t * target / sigma_i,t / N_t

``s`` is +1 (long-only) or the sign of the past 12-month return (time-series momentum, Moskowitz, Ooi and Pedersen
2012), ``sigma`` the annualized forecast of the model under test for the holding period (1, 5 or 21 days; 63 days as a
robustness check), floored at
a fraction of the market's static volatility, and ``N_t`` the number of markets for which every model has a forecast,
so all models trade the same universe on the same days. Costs are charged on traded notional and on two roll trades
per month on the held notional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forecasts import FORECASTERS, HORIZONS

HOLDING = {"daily": 1, "weekly": 5, "monthly": 21}
STRATEGIES = ("trend", "long")
ANN = 252


@dataclass(frozen=True)
class Spec:
    strategy: str = "trend"
    rebalance: str = "weekly"
    target: float = 0.40
    floor: float = 0.25
    lookback: int = 252
    rolls_per_year: int = 12
    horizon: int | None = None

    @property
    def forecast_horizon(self) -> int:
        return self.horizon or HOLDING[self.rebalance]


@dataclass
class Inputs:
    returns: pd.DataFrame
    variance: dict
    signal: pd.DataFrame
    eligible: pd.DataFrame
    w_jump: pd.DataFrame


def _wide(fc: dict, column: str, index: pd.DatetimeIndex, limit: int = 5) -> pd.DataFrame:
    cols = {m: f[column] for m, f in fc.items() if column in f}
    out = pd.DataFrame(cols).reindex(index)
    return out.ffill(limit=limit) if limit else out


def prepare(fc: dict, start: str = "1995-01-01", end: str | None = None, names=FORECASTERS, lookback: int = 252) -> Inputs:
    union = pd.DatetimeIndex(sorted(set().union(*[f.index for f in fc.values()])))
    variance = {(m, h): _wide(fc, f"{m}_{h}", union) for m in names for h in HORIZONS}
    returns = pd.DataFrame({m: f["r"] for m, f in fc.items()}).reindex(union)
    trend = pd.DataFrame({m: np.sign(f["r"].rolling(lookback).sum()) for m, f in fc.items()}).reindex(union).ffill(limit=5)
    w_jump = _wide(fc, "w_jump", union, limit=0)
    sl = slice(start, end)
    eligible = trend.notna()
    for v in variance.values():
        eligible &= v.notna()
    return Inputs(returns.loc[sl], {k: v.loc[sl] for k, v in variance.items()}, trend.loc[sl], eligible.loc[sl], w_jump.loc[sl])


def rebalance_days(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    if freq == "daily":
        return np.ones(len(index), bool)
    period = index.to_period("W-FRI" if freq == "weekly" else "M")
    last = np.ones(len(index), bool)
    last[:-1] = period[1:] != period[:-1]
    return last


def forecast_vol(inputs: Inputs, model: str, spec: Spec) -> tuple[pd.DataFrame, float]:
    h = spec.forecast_horizon
    sigma = np.sqrt(ANN * inputs.variance[(model, h)])
    floor = spec.floor * np.sqrt(ANN * inputs.variance[("static", h)])
    bind = (sigma < floor)[inputs.eligible].sum().sum() / max(int(inputs.eligible.sum().sum()), 1)
    return sigma.where(sigma >= floor, floor), float(bind)


def weights(inputs: Inputs, model: str, spec: Spec) -> tuple[pd.DataFrame, float]:
    sigma, bind = forecast_vol(inputs, model, spec)
    sign = inputs.signal if spec.strategy == "trend" else pd.DataFrame(1.0, index=sigma.index, columns=sigma.columns)
    n = inputs.eligible.sum(axis=1).replace(0, np.nan)
    raw = (sign * spec.target / sigma).where(inputs.eligible, 0.0).div(n, axis=0).fillna(0.0)
    keep = rebalance_days(raw.index, spec.rebalance)
    w = raw.where(pd.Series(keep, index=raw.index), np.nan).ffill().fillna(0.0)
    return w, bind


def backtest(inputs: Inputs, model: str, spec: Spec) -> pd.DataFrame:
    """Daily gross return, traded notional, gross leverage and cost base (notional traded incl. rolls)."""
    w, _ = weights(inputs, model, spec)
    simple = np.expm1(inputs.returns.fillna(0.0))
    held = w.shift(1).fillna(0.0)
    gross = (held * simple).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    leverage = held.abs().sum(axis=1)
    out = pd.DataFrame({"gross": gross, "turnover": turnover, "leverage": leverage})
    out["cost_base"] = out.turnover + leverage * 2.0 * spec.rolls_per_year / ANN
    first = np.flatnonzero(w.abs().sum(axis=1).to_numpy() > 0)
    return out.iloc[first[0] + 1 :] if len(first) else out.iloc[0:0]


def net(bt: pd.DataFrame, cost_bp: float) -> pd.Series:
    return bt.gross - 1e-4 * cost_bp * bt.cost_base


def scaling(bt: pd.DataFrame, vol: float = 0.10) -> float:
    """Constant leverage that gives the gross return series ``vol`` annualized volatility over the sample.

    This is the usual normalization for comparing managed and unmanaged portfolios (Moreira and Muir 2017); it does
    not change Sharpe ratios and lets drawdowns, turnover and costs be compared at the same risk.
    """
    return float(vol / (bt.gross.std() * np.sqrt(ANN)))


def run_all(inputs: Inputs, names=FORECASTERS, strategies=STRATEGIES, rebalances=tuple(HOLDING), base: Spec = Spec(), log=print) -> dict:
    out = {}
    for strategy in strategies:
        for freq in rebalances:
            spec = Spec(**{**base.__dict__, "strategy": strategy, "rebalance": freq})
            for m in names:
                out[(strategy, freq, m)] = backtest(inputs, m, spec)
            log(f"backtest {strategy} {freq}")
    return out
