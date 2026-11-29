"""Forecast accuracy, risk-targeting accuracy and the behaviour of each forecast after large shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .forecasts import FORECASTERS, realized
from .metrics import newey_west_t


def qlike(rv: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Patton (2011) QLIKE loss, robust to noise in the realized-variance proxy; zero for a perfect forecast."""
    x = rv / v
    return x - np.log(x) - 1.0


def _available(f: pd.DataFrame, names, horizon: int) -> pd.Series:
    ok = pd.Series(True, index=f.index)
    for m in names:
        ok &= f[f"{m}_{horizon}"].notna()
    return ok


def forecast_scores(fc: dict, groups: dict, names=FORECASTERS, horizons=(1, 5, 21), start: str = "1995-01-01", reference: str = "ewma_slow") -> pd.DataFrame:
    rows = []
    for h in horizons:
        losses = []
        for market, f in fc.items():
            rv = realized(f.r, h)
            ok = _available(f, names, h) & rv.notna() & (f.index >= pd.Timestamp(start))
            g = pd.DataFrame({m: qlike(rv[ok].to_numpy(), f.loc[ok, f"{m}_{h}"].to_numpy()) for m in names}, index=f.index[ok])
            g["market"] = market
            losses.append(g)
        allp = pd.concat(losses)
        for gname, members in groups.items():
            g = allp[allp.market.isin(members)]
            daily = g.groupby(level=0)[list(names)].mean()
            for m in names:
                row = {"horizon": h, "group": gname, "model": m, "markets": g.market.nunique(), "obs": len(g), "qlike": g[m].mean()}
                if m != reference:
                    row["qlike_rel"] = g[m].mean() / g[reference].mean()
                    row["dm_t"] = newey_west_t((daily[reference] - daily[m]).to_numpy(), lags=h + 10)[0]
                rows.append(row)
    return pd.DataFrame(rows)


def risk_targeting(fc: dict, names=FORECASTERS, horizon: int = 21, start: str = "1995-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Realized over forecast volatility of a position sized at the start of each non-overlapping ``horizon`` block.

    A ratio of 1 means the position ran exactly at its risk target; 1.5 means it ran 50% hot.
    """
    blocks = []
    for market, f in fc.items():
        rv = realized(f.r, horizon)
        ok = (_available(f, names, horizon) & rv.notna() & (f.index >= pd.Timestamp(start))).to_numpy()
        pos = np.flatnonzero(ok)[::horizon]
        if not len(pos):
            continue
        b = pd.DataFrame({m: np.sqrt(rv.iloc[pos].to_numpy() / f[f"{m}_{horizon}"].iloc[pos].to_numpy()) for m in names}, index=f.index[pos])
        b["market"] = market
        blocks.append(b)
    blocks = pd.concat(blocks)
    rows = []
    for m in names:
        x = blocks[m]
        rows.append(
            {
                "model": m,
                "blocks": len(x),
                "mean_ratio": x.mean(),
                "median_ratio": x.median(),
                "rmse_log_ratio": float(np.sqrt((np.log(x) ** 2).mean())),
                "share_above_1_5": float((x > 1.5).mean()),
                "share_above_2": float((x > 2.0).mean()),
                "share_below_0_67": float((x < 1 / 1.5).mean()),
            }
        )
    return pd.DataFrame(rows), blocks


def shock_events(fc: dict, names=FORECASTERS, k: float = 4.0, gap: int = 20, after: int = 60, risk_days: int = 20, start: str = "1995-01-01") -> tuple[pd.DataFrame, dict]:
    """Days with ``|r_t| > k`` ex-ante EWMA standard deviations, at most one per market every ``gap`` days.

    For each event and model: exposure of a volatility-targeted position on the days after the shock relative to the
    exposure held into the shock (``sigma_pre / sigma_{t+j}``, daily forecasts), the realized over targeted risk of
    that position in the next ``risk_days`` days, and the P&L over those days of a long and of a trend position
    (sign of the 12-month return before the shock) that go into the shock with the same size (one unit of ex-ante
    daily risk) and then follow the model's exposure path, so the P&L differences come only from de-risking.
    """
    rows, paths = [], {m: [] for m in names}
    for market, f in fc.items():
        r = f.r.to_numpy()
        trend = np.sign(f.r.rolling(252).sum().shift(1)).to_numpy()
        pre_sd = np.sqrt(f["ewma_slow_1"].shift(1).to_numpy())
        z = r / pre_sd
        ok = _available(f, names, 1).to_numpy() & (f.index >= pd.Timestamp(start))
        last = -(10**9)
        for t in np.flatnonzero(np.abs(np.nan_to_num(z)) > k):
            if t - last < gap or t < 1 or t + after + 1 >= len(r) or not (ok[t - 1] and ok[t : t + after + 1].all()) or np.isnan(trend[t]):
                continue
            last = t
            row = {"market": market, "date": f.index[t], "z": z[t], "sign": "down" if z[t] < 0 else "up", "trend": "with trend" if np.sign(z[t]) == trend[t] else "against trend", "w_jump": f["w_jump"].iloc[t]}
            for m in names:
                sd = np.sqrt(f[f"{m}_1"].to_numpy())
                pre = sd[t - 1]
                expo = pre / sd[t : t + after + 1]
                paths[m].append(expo)
                fwd = r[t + 1 : t + 1 + risk_days]
                held = sd[t : t + risk_days]
                row[f"risk_{m}"] = float(np.sqrt(np.mean((fwd / held) ** 2)))
                scaled = np.sum(np.expm1(fwd) * (pre / held)) / pre_sd[t]
                row[f"pnl_{m}"] = float(scaled)
                row[f"tpnl_{m}"] = float(trend[t] * scaled)
                row[f"expo1_{m}"], row[f"expo5_{m}"], row[f"expo20_{m}"], row[f"expo60_{m}"] = expo[0], expo[5], expo[20], expo[60]
            rows.append(row)
    events = pd.DataFrame(rows)
    return events, {m: np.array(p) for m, p in paths.items()}


def shock_summary(events: pd.DataFrame, names=FORECASTERS) -> pd.DataFrame:
    rows = []
    for label, g in [("all", events)] + [(s, x) for s, x in events.groupby("sign")] + [(s, x) for s, x in events.groupby("trend")]:
        for m in names:
            risk = g[f"risk_{m}"]
            rows.append(
                {
                    "events": label,
                    "model": m,
                    "n": len(g),
                    "exposure_d1": g[f"expo1_{m}"].median(),
                    "exposure_d5": g[f"expo5_{m}"].median(),
                    "exposure_d20": g[f"expo20_{m}"].median(),
                    "exposure_d60": g[f"expo60_{m}"].median(),
                    "risk_ratio_mean": risk.mean(),
                    "rmse_log_risk": float(np.sqrt((np.log(risk) ** 2).mean())),
                    "share_risk_above_1_5": float((risk > 1.5).mean()),
                    "long_pnl20": g[f"pnl_{m}"].mean(),
                    "trend_pnl20": g[f"tpnl_{m}"].mean(),
                }
            )
    return pd.DataFrame(rows)
