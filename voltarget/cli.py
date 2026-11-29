from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from . import data, evaluation, forecasts, portfolio, report
from .forecasts import FORECASTERS

CACHE = Path("cache") / "forecasts.pkl"


def _returns(args) -> pd.DataFrame:
    r = data.log_returns(data.load_prices(Path(args.data)), start=args.start)
    if args.markets:
        wanted = [m.strip() for m in args.markets.split(",")]
        r = r[[c for c in r.columns if c.split()[0] in wanted or c in wanted]]
    return r


def cmd_download(args):
    print(data.download(Path(args.data)))


def cmd_forecast(args):
    cfg = forecasts.Settings(first_test=args.first_test, refit_years=args.refit_years, workers=args.workers)
    stored = pd.read_csv(args.params) if args.params else None
    fc, params = forecasts.walk_forward(_returns(args), cfg, params=stored)
    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    with open(args.cache, "wb") as fh:
        pickle.dump(fc, fh)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params.to_csv(out / "walk_forward_params.csv", index=False)


def cmd_evaluate(args):
    with open(args.cache, "rb") as fh:
        fc = pickle.load(fh)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = data.market_groups(list(fc))
    start = args.first_test

    scores = evaluation.forecast_scores(fc, {"all": groups["all"]}, start=start)
    scores.to_csv(out / "forecast_scores.csv", index=False)
    risk, _ = evaluation.risk_targeting(fc, start=start)
    risk.to_csv(out / "risk_targeting.csv", index=False)
    events, paths = evaluation.shock_events(fc, start=start, k=args.shock_k)
    events.to_csv(out / "shock_events.csv", index=False)
    shocks = evaluation.shock_summary(events)
    shocks.to_csv(out / "shock_summary.csv", index=False)
    print("forecast evaluation done")

    inputs = portfolio.prepare(fc, start=start)
    bts = portfolio.run_all(inputs)
    floors = report.floor_shares(inputs)
    perf = report.performance(bts, args.cost_bp, draws=args.draws, floors=floors)
    perf.to_csv(out / "performance.csv", index=False)
    curve = report.cost_curve(bts)
    curve.to_csv(out / "cost_sensitivity.csv", index=False)
    sub, crisis = report.windows(bts, args.cost_bp)
    sub.to_csv(out / "subperiods.csv", index=False)
    crisis.to_csv(out / "crises.csv", index=False)
    report.horizon_choice(inputs, args.cost_bp).to_csv(out / "forecast_horizon.csv", index=False)
    sweep = report.speed_sweep(fc, args.cost_bp, start)
    sweep.to_csv(out / "forecast_speed.csv", index=False)
    params_path = out / "walk_forward_params.csv"
    speed = report.reaction_half_life(pd.read_csv(params_path)) if params_path.exists() else None
    if speed is not None:
        speed.to_csv(out / "reaction_half_life.csv", index=False)
    sect = report.sectors(fc, groups, args.cost_bp, start)
    sect.to_csv(out / "sectors.csv", index=False)
    pd.DataFrame({k: v.gross for k, v in bts.items() if k[1] == "weekly"}).to_csv(out / "weekly_gross_returns.csv.gz")
    report.figures(bts, curve, paths, events, args.cost_bp, out, sweep=sweep, speed=speed, perf=perf)
    report.summary_md(out, args.cost_bp)
    print(f"evaluation written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vtarget", description="Does a better volatility forecast make a better volatility-targeted commodity portfolio?")
    ap.add_argument("--data", default=str(data.DEFAULT_PATH))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default="results")
    ap.add_argument("--start", default="1970-01-01", help="first date of the return history")
    ap.add_argument("--markets", default=None, help="comma-separated tickers, e.g. CL1,NG1,GC1")
    ap.add_argument("--first-test", default="1995-01-01")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("download").set_defaults(func=cmd_download)
    f = sub.add_parser("forecast", help=f"walk-forward forecasts of {', '.join(FORECASTERS)}")
    f.add_argument("--refit-years", type=int, default=2)
    f.add_argument("--workers", type=int, default=2)
    f.add_argument("--params", default=None, help="reuse a saved walk_forward_params.csv instead of re-estimating")
    f.set_defaults(func=cmd_forecast)
    e = sub.add_parser("evaluate", help="forecast accuracy, shocks, portfolios, tests and figures")
    e.add_argument("--cost-bp", type=float, default=5.0)
    e.add_argument("--draws", type=int, default=2000)
    e.add_argument("--shock-k", type=float, default=4.0)
    e.set_defaults(func=cmd_evaluate)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
