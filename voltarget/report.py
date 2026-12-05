"""Tables, figures and the markdown summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, plotting
from .forecasts import FORECASTERS, HORIZONS, LABELS
from .portfolio import HOLDING, Spec, backtest, net, prepare, scaling, weights

CRISES = {
    "2008 commodity crash (Jul-Dec 2008)": ("2008-07-01", "2008-12-31"),
    "2014-15 oil collapse (Jul 2014-Feb 2016)": ("2014-07-01", "2016-02-29"),
    "COVID (Feb-Apr 2020)": ("2020-02-15", "2020-04-30"),
    "Ukraine invasion (Feb-Jun 2022)": ("2022-02-15", "2022-06-30"),
    "2022 reversal (Jun-Dec 2022)": ("2022-06-01", "2022-12-31"),
}
SUBPERIODS = {"1995-2009": ("1995-01-01", "2009-12-31"), "2010-2026": ("2010-01-01", None)}


def performance(bts: dict, cost_bp: float, reference: str = "ewma_slow", draws: int = 2000, floors: dict | None = None) -> pd.DataFrame:
    rows = []
    for (strategy, freq, m), bt in bts.items():
        k = scaling(bt)
        r = k * net(bt, cost_bp)
        years = len(bt) / 252
        row = {"strategy": strategy, "rebalance": freq, "model": m, "sharpe_gross": metrics.sharpe(bt.gross), **metrics.summary(r)}
        row["turnover"] = k * bt.turnover.sum() / years
        row["leverage"] = k * bt.leverage.mean()
        row["cost_drag"] = k * 1e-4 * cost_bp * bt.cost_base.mean() * 252
        if floors is not None:
            row["floor_share"] = floors.get((strategy, freq, m), np.nan)
        ref = bts[(strategy, freq, reference)]
        if m != reference:
            kr = scaling(ref)
            rr = kr * net(ref, cost_bp)
            test = metrics.sharpe_difference(r.to_numpy(), rr.to_numpy())
            row["sharpe_diff"] = test["diff"]
            row["p_hac"] = test["p_hac"]
            row["p_boot"] = metrics.sharpe_difference_bootstrap(r.to_numpy(), rr.to_numpy(), draws=draws) if draws else np.nan
            span = metrics.spanning(r.to_numpy(), rr.to_numpy())
            row["alpha"], row["alpha_t"] = span["alpha"], span["alpha_t"]
            row["breakeven_bp"] = metrics.breakeven_cost(bt.gross, bt.cost_base, ref.gross, ref.cost_base)
        rows.append(row)
    return pd.DataFrame(rows)


def cost_curve(bts: dict, costs=(0.0, 2.0, 5.0, 10.0, 20.0)) -> pd.DataFrame:
    rows = []
    for (strategy, freq, m), bt in bts.items():
        for c in costs:
            rows.append({"strategy": strategy, "rebalance": freq, "model": m, "cost_bp": c, "sharpe_net": metrics.sharpe(net(bt, c))})
    return pd.DataFrame(rows)


def windows(bts: dict, cost_bp: float, freq: str = "weekly") -> tuple[pd.DataFrame, pd.DataFrame]:
    sub, crisis = [], []
    for (strategy, f, m), bt in bts.items():
        if f != freq:
            continue
        r = scaling(bt) * net(bt, cost_bp)
        for name, (a, b) in SUBPERIODS.items():
            x = r.loc[a:b]
            sub.append({"strategy": strategy, "model": m, "period": name, "sharpe": metrics.sharpe(x), "max_drawdown": float(metrics.drawdown(x).min())})
        for name, (a, b) in CRISES.items():
            x = r.loc[a:b]
            crisis.append({"strategy": strategy, "model": m, "window": name, "return": float((1 + x).prod() - 1), "max_drawdown": float(metrics.drawdown(x).min()), "vol": float(x.std() * np.sqrt(252))})
    return pd.DataFrame(sub), pd.DataFrame(crisis)


def sectors(fc: dict, groups: dict, cost_bp: float, start: str, freq: str = "weekly", names=FORECASTERS) -> pd.DataFrame:
    rows = []
    for g, members in groups.items():
        if g == "all":
            continue
        sub = {k: v for k, v in fc.items() if k in members}
        inputs = prepare(sub, start=start, names=names)
        for strategy in ("trend", "long"):
            spec = Spec(strategy=strategy, rebalance=freq)
            for m in names:
                bt = backtest(inputs, m, spec)
                rows.append({"group": g, "markets": len(sub), "strategy": strategy, "model": m, "sharpe_net": metrics.sharpe(net(bt, cost_bp)), "sharpe_gross": metrics.sharpe(bt.gross)})
    return pd.DataFrame(rows)


def horizon_choice(inputs, cost_bp: float, names=FORECASTERS, freq: str = "weekly") -> pd.DataFrame:
    """Weekly rebalancing with forecasts of different horizons: how much does the forecast horizon matter?"""
    rows = []
    for strategy in ("trend", "long"):
        for h in HORIZONS:
            for m in names:
                bt = backtest(inputs, m, Spec(strategy=strategy, rebalance=freq, horizon=h))
                k = scaling(bt)
                rows.append({"strategy": strategy, "horizon": h, "model": m, "sharpe_gross": metrics.sharpe(bt.gross), "sharpe_net": metrics.sharpe(net(bt, cost_bp)), "turnover": k * bt.turnover.sum() / (len(bt) / 252)})
    return pd.DataFrame(rows)


HALF_LIVES = (5, 10, 21, 42, 63, 126, 252)


def speed_sweep(fc: dict, cost_bp: float, start: str, half_lives=HALF_LIVES, freq: str = "weekly") -> pd.DataFrame:
    """EWMA forecasts of every half-life, traded in the same universe as the main comparison."""
    names = [f"ewma_hl{h}" for h in half_lives]
    fc = {k: v.copy() for k, v in fc.items()}
    for f in fc.values():
        r2 = f.r * f.r
        for h, name in zip(half_lives, names):
            v = r2.ewm(halflife=h, adjust=False, min_periods=60).mean()
            for hz in HORIZONS:
                f[f"{name}_{hz}"] = v
    inputs = prepare(fc, start=start, names=tuple(FORECASTERS) + tuple(names))
    rows = []
    for strategy in ("trend", "long"):
        for h, name in zip(half_lives, names):
            bt = backtest(inputs, name, Spec(strategy=strategy, rebalance=freq))
            k = scaling(bt)
            rows.append({"strategy": strategy, "half_life": h, "sharpe_gross": metrics.sharpe(bt.gross), "sharpe_net": metrics.sharpe(net(bt, cost_bp)), "turnover": k * bt.turnover.sum() / (len(bt) / 252), "max_drawdown": float(metrics.drawdown(k * net(bt, cost_bp)).min())})
    return pd.DataFrame(rows)


def reaction_half_life(params: pd.DataFrame) -> pd.DataFrame:
    """Half-life of an EWMA that puts the same weight on today's squared return as each fitted model.

    For GJR the weight is ``alpha + gamma / 2``; for the jump models it is the weight of an ordinary (diffusive)
    shock, ``alpha + gamma / 2`` of the diffusive channel.
    """
    a = (params.alpha + 0.5 * params.gamma).clip(lower=1e-4)
    out = params.assign(weight=a, half_life=np.log(0.5) / np.log(1.0 - a))
    return out.groupby("model")[["weight", "half_life", "persistence"]].median().reset_index()


def floor_shares(inputs, names=FORECASTERS) -> dict:
    out = {}
    for strategy in ("trend", "long"):
        for freq in HOLDING:
            for m in names:
                out[(strategy, freq, m)] = weights(inputs, m, Spec(strategy=strategy, rebalance=freq))[1]
    return out


def fmt(df: pd.DataFrame, cols: dict, digits: dict | None = None) -> str:
    digits = digits or {}
    head = "| " + " | ".join(cols.values()) + " |"
    sep = "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c == "model":
                cells.append(LABELS.get(v, v))
            elif isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("")
            elif np.isinf(v):
                cells.append(">200")
            else:
                d = digits.get(c, 2)
                cells.append(f"{v:.1%}" if d == "%" else f"{v:.{d}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def figures(bts: dict, curve: pd.DataFrame, paths: dict, events: pd.DataFrame, cost_bp: float, out: Path, names=FORECASTERS, sweep: pd.DataFrame | None = None, speed: pd.DataFrame | None = None, perf: pd.DataFrame | None = None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, strategy, title in zip(axes, ("trend", "long"), ("Time-series momentum, weekly, net", "Long-only, weekly, net")):
        for m in names:
            bt = bts[(strategy, "weekly", m)]
            r = scaling(bt) * net(bt, cost_bp)
            plotting.line(ax, r.index, (1 + r).cumprod(), m)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        plotting.style(ax, f"{title} ({cost_bp:g} bp), 10% vol, growth of 1")
    axes[0].legend(frameon=False, fontsize=8)
    plotting.save(fig, out / "cumulative.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, freq in zip(axes, HOLDING):
        g = curve[(curve.strategy == "trend") & (curve.rebalance == freq)]
        for m in names:
            x = g[g.model == m]
            plotting.line(ax, x.cost_bp, x.sharpe_net, m, marker="o", markersize=4)
        plotting.style(ax, f"Trend, {freq} rebalancing")
        ax.set_xlabel("cost per unit traded notional (bp)", fontsize=8)
    axes[0].set_ylabel("net Sharpe ratio", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    plotting.save(fig, out / "cost_sensitivity.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    days = np.arange(next(iter(paths.values())).shape[1])
    for m in names:
        plotting.line(axes[0], days, np.median(paths[m], axis=0), m)
    axes[0].axhline(1.0, color="#9c9c9c", linewidth=0.8)
    plotting.style(axes[0], f"Exposure after {len(events)} shocks (>4 sd), relative to pre-shock, median")
    axes[0].set_xlabel("trading days after the shock", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    data = [events[f"risk_{m}"].to_numpy() for m in names]
    bp = axes[1].boxplot(data, showfliers=False, patch_artist=True, widths=0.55)
    for patch, m in zip(bp["boxes"], names):
        patch.set_facecolor(plotting.COLORS[m])
        patch.set_alpha(0.8)
        patch.set_edgecolor("white")
    for med in bp["medians"]:
        med.set_color("#222222")
    axes[1].set_xticks(range(1, len(names) + 1), [LABELS[m] for m in names], rotation=20, ha="right", fontsize=7)
    axes[1].axhline(1.0, color="#9c9c9c", linewidth=0.8)
    plotting.style(axes[1], "Realized / targeted risk in the 20 days after the shock")
    plotting.save(fig, out / "shocks.png")

    fig, ax = plt.subplots(figsize=(11, 3.4))
    for m in ("static", "ewma_slow", "gjr_t", "arji_split"):
        bt = bts[("trend", "weekly", m)]
        r = scaling(bt) * bt.gross
        plotting.line(ax, r.index, r.rolling(63).std() * np.sqrt(252), m, linewidth=1.1)
    ax.axhline(0.10, color="#9c9c9c", linewidth=0.8)
    plotting.style(ax, "Trend portfolio, weekly: realized volatility over 63 days (all scaled to 10% over the sample)")
    ax.legend(frameon=False, fontsize=7, ncol=4)
    plotting.save(fig, out / "realized_vol.png")

    if sweep is not None and speed is not None and perf is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, strategy, title in zip(axes, ("trend", "long"), ("Time-series momentum", "Long-only")):
            g = sweep[sweep.strategy == strategy]
            ax.plot(g.half_life, g.sharpe_net, color="#9c9c9c", linewidth=1.6, marker="o", markersize=4, label="EWMA, any half-life")
            for m in names:
                p = perf[(perf.strategy == strategy) & (perf.rebalance == "weekly") & (perf.model == m)]
                if m == "static":
                    ax.axhline(p.sharpe.iloc[0], color=plotting.COLORS[m], linewidth=1.0, linestyle="--", label=LABELS[m])
                    continue
                hl = {"ewma_slow": np.log(0.5) / np.log(60 / 61), "ewma_fast": np.log(0.5) / np.log(0.94), "ewma_down": np.log(0.5) / np.log(60 / 61)}.get(m)
                if hl is None:
                    hl = float(speed.loc[speed.model == m, "half_life"].iloc[0])
                ax.scatter([hl], [p.sharpe.iloc[0]], s=60, color=plotting.COLORS[m], edgecolor="white", linewidth=1.5, zorder=3, label=LABELS[m])
            ax.set_xscale("log")
            ax.set_xticks(list(g.half_life), [str(x) for x in g.half_life])
            ax.set_xlabel("half-life of the volatility forecast (days; GARCH: equivalent weight on today's shock)", fontsize=8)
            plotting.style(ax, f"{title}, weekly, net Sharpe ({cost_bp:g} bp)")
        axes[0].legend(frameon=False, fontsize=7)
        plotting.save(fig, out / "forecast_speed.png")


def summary_md(out: Path, cost_bp: float) -> str:
    perf = pd.read_csv(out / "performance.csv")
    scores = pd.read_csv(out / "forecast_scores.csv")
    risk = pd.read_csv(out / "risk_targeting.csv")
    shocks = pd.read_csv(out / "shock_summary.csv")
    sweep = pd.read_csv(out / "forecast_speed.csv")
    horizon = pd.read_csv(out / "forecast_horizon.csv")
    parts = ["# Results", ""]
    cols = {"model": "Forecast", "sharpe_gross": "SR gross", "sharpe": "SR net", "sharpe_diff": "dSR vs EWMA 60d", "p_hac": "p (HAC)", "p_boot": "p (boot)", "alpha_t": "alpha t",
            "max_drawdown": "max DD", "skew_monthly": "skew (m)", "vol_of_vol": "vol of vol", "turnover": "turnover", "cost_drag": "cost/yr", "breakeven_bp": "break-even bp"}
    digits = {"max_drawdown": "%", "cost_drag": "%", "p_hac": 3, "p_boot": 3, "turnover": 1, "breakeven_bp": 1}
    for strategy in ("trend", "long"):
        for freq in HOLDING:
            g = perf[(perf.strategy == strategy) & (perf.rebalance == freq)]
            parts += [f"## {strategy}, {freq} rebalancing, net of {cost_bp:g} bp", "", fmt(g, cols, digits), ""]
    for h in sorted(scores.horizon.unique()):
        g = scores[scores.horizon == h]
        parts += [f"## QLIKE, {h}-day forecasts", "", fmt(g, {"model": "Forecast", "qlike": "QLIKE", "qlike_rel": "vs EWMA 60d", "dm_t": "DM t"}, {"qlike": 4, "qlike_rel": 3}), ""]
    parts += ["## Risk targeting, 21-day blocks", "", fmt(risk, {"model": "Forecast", "mean_ratio": "mean", "median_ratio": "median", "rmse_log_ratio": "RMSE log", "share_above_1_5": "> 1.5x", "share_above_2": "> 2x", "share_below_0_67": "< 0.67x"}, {"share_above_1_5": "%", "share_above_2": "%", "share_below_0_67": "%"}), ""]
    for label, g in shocks.groupby("events", sort=False):
        parts += [f"## After shocks: {label}", "", fmt(g, {"model": "Forecast", "n": "events", "exposure_d1": "expo d+1", "exposure_d5": "d+5", "exposure_d20": "d+20", "exposure_d60": "d+60", "risk_ratio_mean": "risk ratio", "rmse_log_risk": "RMSE log", "long_pnl20": "long P&L", "trend_pnl20": "trend P&L"}, {"n": 0}), ""]
    for strategy in ("trend", "long"):
        g = sweep[sweep.strategy == strategy]
        parts += [f"## EWMA half-life sweep, {strategy}, weekly", "", fmt(g.assign(model=g.half_life.astype(str)), {"model": "half-life", "sharpe_gross": "SR gross", "sharpe_net": "SR net", "turnover": "turnover", "max_drawdown": "max DD"}, {"max_drawdown": "%", "turnover": 1}), ""]
        piv = horizon[horizon.strategy == strategy].pivot(index="model", columns="horizon", values="sharpe_net").reindex(list(FORECASTERS)).reset_index()
        piv.columns = [str(c) for c in piv.columns]
        parts += [f"## Forecast horizon, {strategy}, weekly rebalancing, net Sharpe", "", fmt(piv, {"model": "Forecast", **{str(h): f"{h}d" for h in HORIZONS}}), ""]
    text = "\n".join(parts)
    (out / "summary.md").write_text(text)
    return text
