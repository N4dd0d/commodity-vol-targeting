"""Walk-forward volatility forecasts for every market.

Every forecast is made at the close of a trading day with data up to and including that day, and is the average daily
return variance over the next ``H`` trading days of that market (``H`` = 1, 5 and 21 match daily, weekly and monthly
rebalancing; 63 days is a quarter, closer to the holding period of a 12-month trend signal). The GARCH-type models are refitted on an expanding window every two years from 1995 and filtered with
fixed parameters in between; EWMA and the static forecast have no parameters to estimate.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import models

HORIZONS = (1, 5, 21, 63)
GARCH = ("gjr_t", "jump_split", "arji_split")
FORECASTERS = ("static", "ewma_slow", "ewma_fast", "ewma_down") + GARCH
LABELS = {
    "static": "Static (no timing)",
    "ewma_slow": "EWMA 60d",
    "ewma_fast": "EWMA 0.94",
    "ewma_down": "Downside EWMA 60d",
    "gjr_t": "GJR-GARCH-t",
    "jump_split": "Jump GARCH (split)",
    "arji_split": "ARJI (split)",
}


@dataclass(frozen=True)
class Settings:
    first_test: str = "1995-01-01"
    refit_years: int = 2
    min_train: int = 1500
    static_min: int = 500
    ewma_slow_com: float = 60.0
    ewma_fast_lambda: float = 0.94
    workers: int = 2


def refit_dates(index: pd.DatetimeIndex, first: str, years: int) -> list[pd.Timestamp]:
    out = []
    d = pd.Timestamp(first)
    while d <= index[-1]:
        out.append(d)
        d = d + pd.DateOffset(years=years)
    return out


def ewma_variance(r: pd.Series, alpha: float, min_periods: int = 60) -> pd.Series:
    """EWMA of squared returns including day ``t``: the forecast made at the close of ``t`` for ``t + 1``."""
    return (r * r).ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()


def downside_variance(r: pd.Series, alpha: float, min_periods: int = 60) -> pd.Series:
    """Twice the EWMA of squared negative returns: downside semivariance on the scale of total variance.

    The volatility-managed portfolios of Wang and Yan (2021) scale by downside rather than total volatility; the factor
    two makes the two forecasts equal on average when returns are symmetric.
    """
    neg = r.clip(upper=0.0)
    return 2.0 * (neg * neg).ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()


def simple_forecasts(r: pd.Series, cfg: Settings) -> pd.DataFrame:
    out = {}
    flat = {
        "static": (r * r).expanding(min_periods=cfg.static_min).mean(),
        "ewma_slow": ewma_variance(r, 1.0 / (1.0 + cfg.ewma_slow_com)),
        "ewma_fast": ewma_variance(r, 1.0 - cfg.ewma_fast_lambda),
        "ewma_down": downside_variance(r, 1.0 / (1.0 + cfg.ewma_slow_com)),
    }
    for name, v in flat.items():
        for h in HORIZONS:
            out[f"{name}_{h}"] = v
    return pd.DataFrame(out, index=r.index)


def _stored(rows: pd.DataFrame | None, start) -> dict | None:
    """Fits of one refit date from a saved parameter table, so forecasts can be rebuilt without re-estimation."""
    if rows is None:
        return None
    g = rows[pd.to_datetime(rows.refit) == pd.Timestamp(start)]
    if set(g.model) < set(GARCH):
        return None
    out = {}
    for _, row in g.iterrows():
        values = {k: float(row[k]) for k in models.FREE[row.model]}
        out[row.model] = models.Fit(row.model, values, float(row.loglik), int(row.nobs), float(row.h0))
    return out


def market_forecasts(args) -> tuple[str, pd.DataFrame, list[dict]]:
    market, r, cfg, stored = args
    idx = r.index
    x = r.to_numpy()
    frame = simple_forecasts(r, cfg)
    for m in GARCH:
        for h in HORIZONS:
            frame[f"{m}_{h}"] = np.nan
    frame["w_jump"] = np.nan
    dates = refit_dates(idx, cfg.first_test, cfg.refit_years)
    warm, params = {}, []
    for b, start in enumerate(dates):
        end = dates[b + 1] if b + 1 < len(dates) else idx[-1] + pd.Timedelta(days=1)
        cut = int((idx < start).sum())
        stop = int((idx < end).sum())
        if cut < cfg.min_train or stop <= cut:
            continue
        fam = _stored(stored, start)
        if fam is None:
            fam = models.fit_family(x[:cut], GARCH, warm)
        warm = {m: f.params for m, f in fam.items()}
        for m in GARCH:
            f = fam[m]
            path = models.filtered(x[:stop], f)
            for h in HORIZONS:
                frame.iloc[cut:stop, frame.columns.get_loc(f"{m}_{h}")] = models.horizon_variance(f, path, h)[cut:stop]
            if m == "jump_split":
                frame.iloc[cut:stop, frame.columns.get_loc("w_jump")] = path["w"][cut:stop]
            params.append({"market": market, "refit": start.date(), "model": m, "loglik": f.loglik, "nobs": f.nobs, "h0": f.h0, "persistence": models.persistence(models.full_params(m, f.params)), **f.params})
    frame.insert(0, "r", x)
    return market, frame, params


def walk_forward(returns: pd.DataFrame, cfg: Settings = Settings(), log=print, params: pd.DataFrame | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Forecasts for every market; ``params`` (a saved ``walk_forward_params.csv``) skips re-estimation."""
    jobs = [(c, returns[c].dropna(), cfg, None if params is None else params[params.market == c]) for c in returns.columns]
    out, params = {}, []
    if cfg.workers > 1:
        with ProcessPoolExecutor(cfg.workers) as pool:
            results = pool.map(market_forecasts, jobs)
            for market, frame, prm in results:
                out[market] = frame
                params += prm
                log(f"forecasts {market}")
    else:
        for job in jobs:
            market, frame, prm = market_forecasts(job)
            out[market] = frame
            params += prm
            log(f"forecasts {market}")
    return out, pd.DataFrame(params)


def realized(r: pd.Series, horizon: int) -> pd.Series:
    """Mean squared return over the ``horizon`` days after each date (the target of the forecast made that day)."""
    r2 = (r * r).to_numpy()
    c = np.concatenate([[0.0], np.cumsum(r2)])
    n = len(r2)
    out = np.full(n, np.nan)
    i = np.arange(n - horizon)
    out[: n - horizon] = (c[i + 1 + horizon] - c[i + 1]) / horizon
    return pd.Series(out, index=r.index)
