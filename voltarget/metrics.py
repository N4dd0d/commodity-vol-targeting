"""Performance measures and tests for differences in Sharpe ratios."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

ANN = 252


def default_lags(n: int) -> int:
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_cov(u: np.ndarray, lags: int) -> np.ndarray:
    u = np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    u = u - u.mean(axis=0)
    n = len(u)
    s = u.T @ u / n
    for lag in range(1, lags + 1):
        g = u[lag:].T @ u[:-lag] / n
        s += (1.0 - lag / (lags + 1.0)) * (g + g.T)
    return s


def newey_west_t(d: np.ndarray, lags: int | None = None) -> tuple[float, float]:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    lags = default_lags(len(d)) if lags is None else lags
    se = math.sqrt(newey_west_cov(d, lags)[0, 0] / len(d))
    t = d.mean() / se
    return float(t), float(2.0 * stats.norm.sf(abs(t)))


def sharpe(r) -> float:
    r = np.asarray(r, float)
    return float(r.mean() / r.std(ddof=1) * math.sqrt(ANN))


def _sharpe_gradient(m1, m2, g1, g2):
    v1, v2 = g1 - m1 * m1, g2 - m2 * m2
    return np.array([g1 / v1**1.5, -g2 / v2**1.5, -0.5 * m1 / v1**1.5, 0.5 * m2 / v2**1.5])


def _moments(a, b):
    return a.mean(), b.mean(), (a * a).mean(), (b * b).mean()


def sharpe_difference(a, b, lags: int | None = None) -> dict:
    """Ledoit and Wolf (2008) HAC test of equal Sharpe ratios of two return series observed on the same days."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    m1, m2, g1, g2 = _moments(a, b)
    diff = m1 / math.sqrt(g1 - m1 * m1) - m2 / math.sqrt(g2 - m2 * m2)
    y = np.column_stack([a - m1, b - m2, a * a - g1, b * b - g2])
    lags = default_lags(n) if lags is None else lags
    grad = _sharpe_gradient(m1, m2, g1, g2)
    se = math.sqrt(max(grad @ newey_west_cov(y, lags) @ grad / n, 0.0))
    t = diff / se if se > 0 else float("nan")
    return {"diff": diff * math.sqrt(ANN), "se": se * math.sqrt(ANN), "t": t, "p_hac": float(2.0 * stats.norm.sf(abs(t)))}


def sharpe_difference_bootstrap(a, b, block: int = 21, draws: int = 2000, seed: int = 0) -> float:
    """Ledoit-Wolf (2008) studentized circular block bootstrap p-value for equal Sharpe ratios."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    nb = n // block
    use = nb * block
    rng = np.random.default_rng(seed)

    def stat(x, y):
        m1, m2, g1, g2 = _moments(x, y)
        d = m1 / math.sqrt(g1 - m1 * m1) - m2 / math.sqrt(g2 - m2 * m2)
        z = np.column_stack([x - m1, y - m2, x * x - g1, y * y - g2])
        sums = z[: nb * block].reshape(nb, block, 4).sum(axis=1) / math.sqrt(block)
        psi = sums.T @ sums / nb
        grad = _sharpe_gradient(m1, m2, g1, g2)
        return d, math.sqrt(max(grad @ psi @ grad / len(x), 0.0))

    d0, se0 = stat(a[:use], b[:use])
    if se0 == 0.0:
        return float("nan")
    ext_a, ext_b = np.concatenate([a, a[:block]]), np.concatenate([b, b[:block]])
    count = 0
    for _ in range(draws):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
        d, se = stat(ext_a[idx], ext_b[idx])
        count += se > 0 and abs(d - d0) / se >= abs(d0) / se0
    return (count + 1.0) / (draws + 1.0)


def spanning(a, b, lags: int | None = None) -> dict:
    """Regress ``a`` on ``b``: annualized alpha, its Newey-West t-statistic, beta and the appraisal ratio."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.column_stack([np.ones_like(b), b])
    coef, *_ = np.linalg.lstsq(x, a, rcond=None)
    e = a - x @ coef
    lags = default_lags(len(a)) if lags is None else lags
    xtx = np.linalg.inv(x.T @ x / len(a))
    cov = xtx @ newey_west_cov(x * e[:, None], lags) @ xtx / len(a)
    t = coef[0] / math.sqrt(cov[0, 0])
    return {"alpha": coef[0] * ANN, "alpha_t": float(t), "beta": coef[1], "appraisal": coef[0] / e.std(ddof=2) * math.sqrt(ANN)}


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1.0 + r).cumprod()
    return wealth / wealth.cummax() - 1.0


def monthly(r: pd.Series) -> pd.Series:
    return (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0


def vol_of_vol(r: pd.Series, window: int = 63) -> float:
    v = r.rolling(window).std() * math.sqrt(ANN)
    return float(v.std() / v.mean())


def summary(r: pd.Series) -> dict:
    m = monthly(r)
    dd = drawdown(r)
    years = len(r) / ANN
    cagr = float((1.0 + r).prod() ** (1.0 / years) - 1.0)
    return {
        "ann_return": r.mean() * ANN,
        "ann_vol": r.std() * math.sqrt(ANN),
        "sharpe": sharpe(r),
        "sortino": float(r.mean() / np.sqrt((np.minimum(r, 0.0) ** 2).mean()) * math.sqrt(ANN)),
        "cagr": cagr,
        "max_drawdown": float(dd.min()),
        "calmar": cagr / abs(float(dd.min())),
        "skew_monthly": float(stats.skew(m)),
        "worst_month": float(m.min()),
        "vol_of_vol": vol_of_vol(r),
    }


def breakeven_cost(gross_a, base_a, gross_b, base_b, hi: float = 200.0) -> float:
    """Cost in bp per unit of traded notional at which strategies a and b have the same net Sharpe ratio.

    Returns ``nan`` when a's Sharpe is below b's already without costs, and ``inf`` when a stays ahead up to ``hi``.
    """

    def gap(c):
        return sharpe(gross_a - 1e-4 * c * base_a) - sharpe(gross_b - 1e-4 * c * base_b)

    g0, g1 = gap(0.0), gap(hi)
    if g0 <= 0.0:
        return float("nan")
    if g1 > 0.0:
        return float("inf")
    return float(optimize.brentq(gap, 0.0, hi))
