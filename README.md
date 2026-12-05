# Commodity volatility targeting: does a better volatility forecast make a better portfolio?

Volatility targeting sizes every position by the inverse of its forecast volatility. The forecast is usually a
simple exponentially weighted moving average (EWMA) of squared returns. Better forecasts exist: GJR-GARCH reacts
faster and mean-reverts, and jump GARCH models with a separate jump channel (from the
[commodity-aftershocks](https://github.com/piotr-malysz/commodity-aftershocks) project) know that a one-day jump raises
volatility less persistently than ordinary news. This project asks whether those better forecasts pay off where they
are actually used, in the sizing of a portfolio:

- **Portfolios:** a time-series momentum (trend) portfolio and a long-only portfolio of 33 commodity futures, both
  targeting volatility per market, rebalanced daily, weekly or monthly, 1995 to July 2026, out of sample.
- **Forecasts compared:** seven forecasts, each judged by forecast accuracy and by the Sharpe ratio, drawdowns,
  turnover and costs of the portfolio it sizes. One of the seven is a static, no-timing baseline; the downside forecast was added after the first results.
- **After shocks:** the behaviour of each forecast is studied in detail after 450 large shocks.

**Answer in one paragraph.** The GARCH family forecasts volatility better than the EWMA used in practice: QLIKE loss
is 2-7% lower, with Diebold-Mariano t-statistics between 4.8 and 7 at one- and five-day horizons. The jump models also hit the risk target best in the
weeks after a shock. Yet every one of them makes the trend portfolio *worse*. Its net Sharpe ratio falls from 0.64
with a 60-day EWMA to 0.58 (Ledoit-Wolf p ≈ 0.01, bootstrap and HAC) and turnover rises by 40%. With weekly or
monthly rebalancing the gross Sharpe ratio falls too, so this is not only a cost effect. The reason is speed, not accuracy. The GARCH models put as much
weight on today's shock as an EWMA with a 10-14 day half-life, and an EWMA of that speed does exactly as badly. Across
half-lives the trend Sharpe ratio peaks at 42-63 days. For long-only commodity portfolios no forecast beats not
timing volatility at all (Sharpe 0.31 static, 0.25-0.29 timed), as Harvey et al. (2018) found for commodities.
Timing does halve the volatility of volatility and soften the worst month. For a portfolio manager the message is: use
fast, jump-aware forecasts for risk limits and stress monitoring, where accuracy after shocks matters, and size trend
positions with a slow estimator.

**A seventh forecast makes the same point from the other side.** Sizing by downside volatility (Wang and Yan 2021),
added after the literature review, is a *worse* forecast of total variance than the 60-day EWMA with the same speed
(QLIKE 2.8% higher at one day, DM t = -8.8) and yet a *better* sizing rule: the net Sharpe ratio of the trend
portfolio rises from 0.66 to 0.70 with daily rebalancing (p = 0.04, HAC; 0.03 bootstrap) and from 0.64 to 0.68 with
weekly rebalancing (p = 0.09), and long-only from 0.29 to 0.34 (daily, p = 0.004) and 0.29 to 0.32 (weekly, p = 0.04),
level with not timing at all. Monthly rebalancing gives the same sign without significance. The gain comes with
higher skewness, not lower drawdowns. Downside volatility partly forecasts returns, not only risk, which is why a
loss function on variance misses it.

## What the literature says, and what is left open

- **Volatility-managed portfolios.** Moreira and Muir (2017) scale factor portfolios by the inverse of last month's
  realized variance and find large alphas. Cederburg, O'Doherty, Wang and Yan (2020) show that, implemented in real
  time, most of these strategies do not beat the unmanaged portfolio. Barroso and Detzel (2021) show that transaction
  costs remove the benefit for most factors. Liu, Tang and Zhou (2019) show that the Moreira-Muir strategy uses a
  scaling constant estimated over the whole sample, a look-ahead bias; after correcting it, drawdowns of 68-93% make
  the strategy hard to implement. The forecasts here use no such constant (the ex-post 10% scaling below leaves Sharpe
  ratios unchanged). Wang and Yan (2021) scale by downside instead of total volatility and find that these portfolios
  do significantly better than total-volatility-managed ones in real time.
- **Volatility targeting by asset class.** Harvey, Hoyle, Korgaonkar, Rattray, Sargaison and Van Hemert (2018), using
  60+ assets, find that volatility targeting raises Sharpe ratios for equities and credit but not for bonds,
  currencies or commodities. In every asset class it reduces extreme returns and the volatility of volatility.
  Bongaerts, Kang and van Dijk (2020) show that conventional targeting can deepen drawdowns and generate high
  turnover, and propose adjusting only in extreme volatility states.
- **Trend following.** Moskowitz, Ooi and Pedersen (2012) and Hurst, Ooi and Pedersen (2017) scale each market to
  constant ex-ante volatility with a 60-day EWMA. Kim, Tse and Wald (2016) argue that much of time-series momentum's
  alpha comes from that volatility scaling. Baltas and Kosowski (SSRN 2140091) show that the volatility estimator
  used for scaling has a large effect on turnover. Barroso and Santa-Clara (2015) and Daniel and Moskowitz (2016) show that risk
  management of cross-sectional momentum avoids its crashes. Szakmary, Shen and Sharma (2010) document trend profits
  in commodity futures. Huang, Li, Wang and Zhou (2020) question how strong the time-series predictability behind
  TSMOM is.
- **Economic value of volatility forecasts.** Fleming, Kirby and Ostdiek (2001, 2003) and Bollerslev, Hood, Huss and
  Pedersen (2018) measure the economic value of volatility forecasts mainly through the utility of a mean-variance
  investor who times volatility.

What is not covered is the link this project tests directly. Does a forecast that is better by statistical loss
(QLIKE, Patton 2011) give a better volatility-targeted *commodity* portfolio? And does a model that separates jumps
from ordinary volatility change how the portfolio behaves after shocks? Every model below is estimated out of sample,
traded in the same universe on the same days, charged the same costs, and compared with formal Sharpe-ratio tests
(Ledoit and Wolf 2008).

## Data

The data are daily excess-return price indices of first generic futures for 33 commodities. They come from Artur
Sepp's [TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems) repository and are downloaded at
run time from a pinned commit, then checked against a SHA-256 hash (they are not redistributed here). The markets
cover:

- energy (7),
- metals (6),
- grains and oilseeds (10),
- livestock (3),
- softs (7).

Market-wide holiday rows and zero returns (stale prints) are removed. Histories start between 1970 and 2016. The
evaluation runs from January 1995 to July 2026 (31.5 years). A market enters the portfolios once every model has a
forecast for it, which for the GARCH models means at least 1,500 days of estimation data.

## Design

### Forecasts

Every forecast is made at the close of day `t` with data up to `t`. It is the average daily variance over the next
`H` trading days, with `H` = 1, 5 or 21 to match daily, weekly or monthly rebalancing (63 as a robustness check).

| Forecast | Definition | Reaction to today's shock |
|---|---|---|
| Static (no timing) | expanding-window mean of squared returns | none |
| EWMA 60d | EWMA of squared returns, centre of mass 60 days (Moskowitz, Ooi and Pedersen 2012) | half-life 42 days |
| EWMA 0.94 | RiskMetrics, `lambda = 0.94` | half-life 11 days |
| Downside EWMA 60d | twice the EWMA of squared negative returns, centre of mass 60 days (Wang and Yan 2021); added after the first results | half-life 42 days, falling days only |
| GJR-GARCH-t | GJR-GARCH(1,1) with Student-t shocks | as an EWMA with half-life 10 days (median) |
| Jump GARCH (split) | normal-mixture jump GARCH; jumps feed a separate variance channel with its own persistence | 12 days |
| ARJI (split) | the same with a self-exciting jump probability (Chan and Maheu 2002) | 14 days |

The GARCH-type models are refitted every two years on an expanding window, from 1995 on. That gives 16 refit dates
and 1,377 fitted parameter sets, saved in `results/walk_forward_params.csv`; parameters are fixed between refits. The
reaction column gives the half-life of an EWMA that puts the same weight on today's squared return as the fitted
model (`alpha + gamma/2`).

The multi-day forecasts of the jump models are exact conditional expectations, not the usual approximation. Two facts
make this possible:

- given the path of the jump probability, both variance channels are linear in their starting values;
- the jump probability is a Markov chain of its own.

So `E[kappa(pi_k) h_k]` is a linear function of today's two variance channels, and its coefficients are computed by a
backward recursion over a grid of jump probabilities. Here `h_k` is the variance in `k` days and `kappa(pi_k)` the
variance multiplier of the jump mixture at that day's jump probability. The recursion integrates over tomorrow's shock
numerically. The test suite checks it against Monte Carlo simulation. In one of the self-exciting ARJI test cases the
simpler first-order approximation (expected jump probability in place of its distribution) understates the 10-day
variance by almost 40%. The likelihood code is the one of commodity-aftershocks.

### Portfolios

```
w_i,t = s_i,t * 40% / sigma_i,t / N_t
```

- `s` is +1 (long-only) or the sign of the past 252-day return (trend).
- `sigma` is the annualized forecast for the holding period, floored at 25% of the static volatility. The floor
  binds on fewer than 0.1% of market-days.
- `N_t` is the number of markets for which every model has a forecast, so all seven portfolios trade the same universe.

Positions are set at the close of the last trading day of each period and held until the next rebalance.

Costs are 5 bp of traded notional plus two roll trades a month on the held notional, the same for every model. The
cost sensitivity covers 0 to 20 bp.

For comparison every return series is scaled ex post to 10% annual volatility. This leaves Sharpe ratios unchanged
and puts drawdowns, turnover and costs on the same risk.

### Evaluation

| Question | Measure |
|---|---|
| Better forecast? | QLIKE loss against realized variance over the same `H` days; Diebold-Mariano with Newey-West errors on the daily cross-market mean loss |
| Better risk control? | realized / targeted volatility of a position sized at the start of each 21-day block |
| Better portfolio? | Sharpe ratio gross and net; Ledoit-Wolf (2008) HAC test and studentized circular block bootstrap (21-day blocks, 2,000 draws) of the Sharpe difference against EWMA 60d; spanning alpha against EWMA 60d; drawdown, worst month, skewness, volatility of volatility (std/mean of 63-day realized volatility), turnover, cost drag, break-even cost |
| Is it speed or model? | EWMA with half-lives from 5 to 252 days traded in the same universe |
| After shocks? | 450 days with `|r| > 4` ex-ante standard deviations (EWMA 60d, at most one per market per 20 days): exposure path, realized over targeted risk over the next 20 days, P&L of long and trend positions that enter the shock at the same size and then follow each model's exposure |

## Results

![Sharpe ratio against forecast speed](results/forecast_speed.png)

### 1. The GARCH family forecasts better

Pooled over 33 markets and 222,000 market-days, with QLIKE relative to EWMA 60d (below 1 is better) and the
Diebold-Mariano t-statistic in brackets:

| Forecast | 1 day | 5 days | 21 days |
|---|---:|---:|---:|
| Static (no timing) | 1.133 (-14.6) | 1.451 (-13.1) | 1.683 (-9.7) |
| EWMA 0.94 | 0.987 (5.0) | 0.973 (2.8) | 1.030 (-1.9) |
| GJR-GARCH-t | 0.980 (7.0) | 0.946 (4.8) | 0.970 (1.1) |
| Jump GARCH (split) | 0.978 (7.0) | 0.935 (6.3) | 0.932 (3.0) |
| ARJI (split) | 0.977 (6.6) | 0.933 (6.5) | 0.943 (2.6) |

The jump models are the best forecasters at every horizon, and the only ones that beat EWMA 60d significantly at 21
days. Measured as risk control over 21-day blocks, all timed forecasts are close:

- the RMSE of log(realized / targeted volatility) is 0.31-0.32, against 0.41 for the static one;
- the GARCH models run more than 50% over target least often (5.4%, against 6.4% for EWMA 60d and 8.9% static).

### 2. ...but make the trend portfolio worse

Weekly rebalancing, net of costs, 10% volatility, January 1995 to July 2026:

| Forecast | SR gross | SR net | ΔSR vs EWMA 60d | p HAC | p boot | α t vs EWMA 60d | max DD | worst month | skew (monthly) | vol of vol | turnover ×NAV/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static (no timing) | 0.65 | 0.48 | -0.17 | 0.000 | 0.000 | -3.10 | -32.5% | -11.7% | 0.50 | 0.43 | 6.5 |
| EWMA 60d | 0.86 | 0.64 |  |  |  |  | -28.8% | -10.2% | 0.68 | 0.30 | 9.6 |
| EWMA 0.94 | 0.83 | 0.58 | -0.06 | 0.009 | 0.009 | -2.38 | -28.6% | -9.7% | 0.51 | 0.27 | 13.8 |
| GJR-GARCH-t | 0.82 | 0.58 | -0.06 | 0.014 | 0.014 | -2.21 | -28.4% | -9.9% | 0.42 | 0.28 | 13.4 |
| Jump GARCH (split) | 0.82 | 0.58 | -0.07 | 0.005 | 0.007 | -2.58 | -28.6% | -9.7% | 0.44 | 0.28 | 13.4 |
| ARJI (split) | 0.82 | 0.58 | -0.06 | 0.007 | 0.009 | -2.49 | -28.2% | -9.6% | 0.45 | 0.29 | 13.5 |

- **Timing volatility matters for trend.** It raises the net Sharpe ratio from 0.48 to 0.58-0.64, consistent with Kim,
  Tse and Wald (2016).
- **The slow EWMA does it best.** Its lead holds:
  - with daily rebalancing (0.66 against 0.58-0.60) and monthly rebalancing (0.56 against 0.49-0.51);
  - in both halves of the sample (1995-2009: 0.90 against 0.84; 2010-2026: 0.40 against 0.33);
  - by sector, it beats the GARCH forecasts in energy, grains and softs, ties in metals and loses only in livestock
    (`results/sectors.csv`).
- **Matching the forecast horizon does not help.** With 63-day forecasts, which are smoother because they mean-revert,
  the GARCH models still give 0.57-0.58 (`results/forecast_horizon.csv`).
- **Costs are not the only cause.** The gross Sharpe ratio is lower as well: at zero cost EWMA 60d still leads the
  GARCH forecasts by 0.03 with weekly or monthly rebalancing. With daily rebalancing the lead at zero cost is only
  0.005, and it is turnover that opens the gap. The break-even cost column of `results/performance.csv` is empty
  for that reason: the GARCH forecasts never catch up as costs fall to zero.

![Cumulative returns](results/cumulative.png)

### 3. It is the speed

The figure at the top of the Results section repeats the trend portfolio with EWMA forecasts of every half-life. The
net Sharpe ratio is hump-shaped in the half-life:

| Half-life (days) | 5 | 10 | 21 | 42 | 63 | 126 | 252 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SR net | 0.55 | 0.58 | 0.61 | 0.64 | 0.65 | 0.63 | 0.60 |
| turnover ×NAV/yr | 19.3 | 14.4 | 11.3 | 9.6 | 8.9 | 8.0 | 7.4 |

All three GARCH models land on that curve at the point of their equivalent half-life (10-14 days). A more accurate
forecast of the same speed is worth nothing extra to the portfolio. A trend position is held for months, so
re-sizing it after every volatility burst mostly adds noise and trading. Section 4 shows why the bursts are bad
moments to cut: trend positions keep earning after large shocks.

EWMA 60d stays ahead of every GARCH forecast at every cost level from 0 to 20 bp
(`results/cost_sensitivity.png`).

### 4. After shocks: the jump channel fixes the overreaction, at a small P&L cost

![After shocks](results/shocks.png)

Medians over 450 shocks of more than 4 ex-ante standard deviations. Exposure is relative to the exposure held into the
shock; P&L is summed over the next 20 days, in units of pre-shock daily risk.

| Forecast | exposure d+1 | d+5 | d+20 | d+60 | realized / target risk | RMSE log | long P&L | trend P&L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static (no timing) | 1.00 | 1.00 | 1.00 | 1.00 | 1.30 | 0.50 | 0.30 | 0.63 |
| EWMA 60d | 0.87 | 0.84 | 0.83 | 0.85 | 1.14 | 0.32 | 0.21 | 0.51 |
| EWMA 0.94 | 0.68 | 0.68 | 0.76 | 0.91 | 0.91 | 0.29 | 0.18 | 0.41 |
| GJR-GARCH-t | 0.67 | 0.69 | 0.81 | 0.95 | 0.90 | 0.29 | 0.15 | 0.40 |
| Jump GARCH (split) | 0.63 | 0.77 | 0.89 | 0.96 | 0.98 | 0.25 | 0.15 | 0.46 |
| ARJI (split) | 0.65 | 0.79 | 0.89 | 0.97 | 0.99 | 0.25 | 0.14 | 0.42 |

All forecasts except the static one cut exposure after a shock, by about a third for the fast ones. They then differ
in how quickly they restore it:

- **GJR-GARCH and EWMA 0.94 cut too much for too long.** The position then runs at 90% of its risk target.
- **EWMA 60d cuts too little.** The position runs at 114% of target.
- **The jump-split models land on target.** They treat a single large move as mostly a jump, so they restore exposure
  within weeks and the position runs at 98-99% of target. That is the closest to target and the smallest dispersion of
  any forecast (RMSE of the log ratio 0.25 against 0.29 for GJR; paired t = 8.3 on the absolute log ratio). This is
  the economic counterpart of the aftershock result in commodity-aftershocks: large moves raise volatility less
  persistently than GARCH assumes.

P&L tells a different story. Trend positions earn after shocks: 0.63 units of risk over 20 days if not cut at all.
Every cut gives part of that up. The jump model gives up less than GJR (0.46 against 0.40), but that difference is
not significant (t = 1.6, with events clustered in 2008 and 2020). It is also too small to move the portfolio Sharpe
ratio.

### 5. Long-only: no forecast beats not timing

| Forecast | SR gross | SR net | ΔSR vs EWMA 60d | p HAC | p boot | max DD | worst month | skew (monthly) | vol of vol | turnover ×NAV/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static (no timing) | 0.42 | 0.31 | 0.02 | 0.655 | 0.668 | -45.6% | -14.4% | -0.35 | 0.38 | 0.0 |
| EWMA 60d | 0.42 | 0.29 |  |  |  | -53.7% | -11.2% | -0.17 | 0.24 | 1.3 |
| EWMA 0.94 | 0.40 | 0.25 | -0.04 | 0.077 | 0.089 | -56.4% | -11.4% | -0.11 | 0.21 | 4.3 |
| GJR-GARCH-t | 0.40 | 0.26 | -0.03 | 0.128 | 0.143 | -54.7% | -11.5% | -0.16 | 0.22 | 4.3 |
| Jump GARCH (split) | 0.39 | 0.25 | -0.05 | 0.022 | 0.031 | -55.0% | -11.4% | -0.16 | 0.22 | 4.3 |
| ARJI (split) | 0.40 | 0.25 | -0.04 | 0.042 | 0.055 | -55.0% | -11.4% | -0.17 | 0.22 | 4.3 |

Here the results agree with Harvey et al. (2018) and Cederburg et al. (2020): volatility timing does not raise the
Sharpe ratio of a commodity long-only portfolio. It does change the shape of returns:

- volatility of volatility is 40% lower;
- the worst month improves from -14.4% to about -11.4%;
- monthly skewness moves from -0.35 to about -0.16.

The maximum drawdown, however, is deeper: -54% against -46%, both from the 2011 peak to March 2020. Most of the
gap opens in the slow 2014-16 oil collapse, -35% against -26% static over July 2014 to February 2016. After the calm
of 2013-14 the timed portfolio entered that collapse with a gross exposure of 1.35 times NAV, against 0.86 static. With
monthly rebalancing the GARCH forecasts match EWMA 60d (0.30-0.31) and are no longer significantly worse.

### Crises

Return over each window of the trend portfolio, weekly, net, at 10% volatility (`results/crises.csv`):

| Window | Static | EWMA 60d | EWMA 0.94 | GJR-t | Jump split | ARJI split |
|---|---:|---:|---:|---:|---:|---:|
| 2008 commodity crash (Jul-Dec 2008) | -15.4% | -13.0% | -14.2% | -15.1% | -15.1% | -15.0% |
| 2014-15 oil collapse (Jul 2014-Feb 2016) | 26.9% | 38.8% | 39.6% | 38.5% | 38.7% | 39.3% |
| COVID (Feb-Apr 2020) | 8.5% | 10.4% | 9.4% | 8.7% | 8.6% | 8.7% |
| Ukraine invasion (Feb-Jun 2022) | 14.8% | 12.3% | 10.4% | 10.7% | 10.8% | 10.7% |
| 2022 reversal (Jun-Dec 2022) | -14.5% | -10.1% | -10.3% | -11.3% | -11.0% | -11.4% |

## What this means for a portfolio manager

1. **Judge a risk model by its job.**
   - For sizing a trend book, judge the volatility estimator by the Sharpe ratio, turnover and drawdowns of the book.
     A smooth estimator (half-life of 1-3 months) is better, and statistical forecast loss is the wrong criterion.
   - For risk limits, margin and stress monitoring after shocks, accuracy matters. There the jump-split models are the
     best of the six: their positions stay closest to target after large moves.
2. **Do not expect volatility timing to add Sharpe to long-only commodities.** It buys a smoother ride: lower
   volatility of volatility and a better worst month. It costs turnover and does not reduce the maximum drawdown.
3. **Next steps the results point to:**
   - size with a slow estimator and use the jump model only as a fast risk overlay that acts when realized risk is far
     above target;
   - conditional volatility targeting (Bongaerts, Kang and van Dijk 2020);
   - downside sizing in a trend book with a cost-aware, slower downside estimator, and a test of whether its gain is
     return timing (the sign of the next week's return) rather than risk control;
   - portfolio-level targeting with a covariance forecast.

## Limitations

- **Costs.** The cost model is stylized: one cost rate for all markets and twelve rolls a year. Thinly traded markets
  (ethanol, iron ore, robusta) cost more, and calendar-spread rolls usually cost less than outright trades. EWMA
  60d beats the GARCH forecasts at every cost level from 0 to 20 bp.
- **Ex-post scaling.** Scaling to 10% volatility uses the full-sample volatility of each strategy. That does not affect
  Sharpe ratios or tests, but the drawdown levels are not those of a fund run in real time.
- **No portfolio-level volatility target.** Correlations between markets are ignored. Commodity correlations rose
  sharply around 2008, so a portfolio-level target would change the drawdown numbers.
- **One trend signal.** The trend signal is the 12-month sign only. Faster trend signals turn over more and could
  interact differently with fast volatility forecasts.
- **Clustered shock events.** The 450 events cluster in time (2008, 2020), so event-level t-statistics overstate the
  evidence.
- **Back-adjusted series.** The data are first-generic series. Roll dates and roll yields are as constructed by the
  data source.

## Usage

```bash
pip install -e .                      # or pip install -r requirements-lock.txt for the tested versions
vtarget download                      # pinned data, SHA-256 checked
vtarget forecast                      # walk-forward forecasts 1995-2026 (about 20 min on 2 cores)
vtarget forecast --params results/walk_forward_params.csv   # rebuild the forecasts from the saved fits in ~3 min
vtarget evaluate                      # forecast scores, shocks, portfolios, tests, figures, results/summary.md
pytest
```

- `--markets "CL1,NG1,GC1"` restricts the panel.
- `--first-test` moves the start of the evaluation.
- `forecast --refit-years` and `--workers` change the walk-forward.
- `evaluate --cost-bp`, `--draws` and `--shock-k` change costs, bootstrap draws and the shock threshold.

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, numba 0.68 and matplotlib 3.11.

| Module | Contents |
|---|---|
| `data.py` | download, checksum, returns |
| `filters.py`, `models.py` | Numba filter, estimation, exact multi-day forecasts |
| `forecasts.py` | walk-forward, EWMA, static |
| `portfolio.py` | weights, rebalancing, costs, backtest |
| `metrics.py` | Sharpe tests, spanning, drawdowns, break-even cost |
| `evaluation.py` | QLIKE, risk targeting, shock events |
| `report.py` | tables, figures, summary |

All tables are in `results/summary.md` and the CSV files next to it.

## References

- Liu F., Tang X., Zhou G. (2019), Volatility-managed portfolio: does it really work?, Journal of Portfolio Management
  46(1), 38-51.
- Moreira A., Muir T. (2017), Volatility-managed portfolios, Journal of Finance 72(4), 1611-1644.
- Wang F., Yan X. S. (2021), Downside risk and the performance of volatility-managed portfolios, Journal of Banking
  and Finance 131, 106198.
- Cederburg S., O'Doherty M. S., Wang F., Yan X. S. (2020), On the performance of volatility-managed portfolios,
  Journal of Financial Economics 138(1), 95-117.
- Barroso P., Detzel A. (2021), Do limits to arbitrage explain the benefits of volatility-managed portfolios?, Journal
  of Financial Economics 140(3), 744-767.
- Harvey C. R., Hoyle E., Korgaonkar R., Rattray S., Sargaison M., Van Hemert O. (2018), The impact of volatility
  targeting, Journal of Portfolio Management 45(1), 14-33 (SSRN 3175538).
- Bongaerts D., Kang X., van Dijk M. (2020), Conditional volatility targeting, Financial Analysts Journal 76(4), 54-71.
- Moskowitz T. J., Ooi Y. H., Pedersen L. H. (2012), Time series momentum, Journal of Financial Economics 104(2),
  228-250.
- Hurst B., Ooi Y. H., Pedersen L. H. (2017), A century of evidence on trend-following investing, Journal of Portfolio
  Management 44(1), 15-29.
- Kim A. Y., Tse Y., Wald J. K. (2016), Time series momentum and volatility scaling, Journal of Financial Markets 30,
  103-124.
- Baltas N., Kosowski R., Demystifying time-series momentum strategies: volatility estimators, trading rules and
  pairwise correlations, SSRN 2140091.
- Barroso P., Santa-Clara P. (2015), Momentum has its moments, Journal of Financial Economics 116(1), 111-120.
- Daniel K., Moskowitz T. J. (2016), Momentum crashes, Journal of Financial Economics 122(2), 221-247.
- Huang D., Li J., Wang L., Zhou G. (2020), Time series momentum: is it there?, Journal of Financial Economics 135(3),
  774-794.
- Szakmary A. C., Shen Q., Sharma S. C. (2010), Trend-following trading strategies in commodity futures: a
  re-examination, Journal of Banking and Finance 34(2), 409-426.
- Fleming J., Kirby C., Ostdiek B. (2001), The economic value of volatility timing, Journal of Finance 56(1), 329-352.
- Fleming J., Kirby C., Ostdiek B. (2003), The economic value of volatility timing using "realized" volatility,
  Journal of Financial Economics 67(3), 473-509.
- Bollerslev T., Hood B., Huss J., Pedersen L. H. (2018), Risk everywhere: modeling and managing volatility, Review of
  Financial Studies 31(7), 2729-2773.
- Ledoit O., Wolf M. (2008), Robust performance hypothesis testing with the Sharpe ratio, Journal of Empirical Finance
  15(5), 850-859.
- Patton A. (2011), Volatility forecast comparison using imperfect volatility proxies, Journal of Econometrics 160(1),
  246-256.
- Diebold F., Mariano R. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics 13(3).
- Glosten L., Jagannathan R., Runkle D. (1993), On the relation between the expected value and the volatility of the
  nominal excess return on stocks, Journal of Finance 48(5), 1779-1801.
- Chan W. H., Maheu J. M. (2002), Conditional jump dynamics in stock market returns, Journal of Business and Economic
  Statistics 20(3), 377-389.
- J.P. Morgan/Reuters (1996), RiskMetrics technical document, 4th edition.
- Sepp A., TrendFollowingSystems (GitHub), source of the futures data.
