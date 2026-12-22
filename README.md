# LTCMA Robust Optimal Allocation

Can J.P. Morgan's Long-Term Capital Market Assumptions (LTCMA), turned into a *robust*
mean-variance portfolio of UCITS ETFs, do better than a global equity index once risk is
taken into account? This project builds the portfolio for each year, backtests it and writes
an interactive HTML report.

The LTCMA data and the ETF prices are licensed, so **they are not in this repository**.
A demo with made-up numbers runs the whole pipeline without downloads, accounts or keys.

## Try the demo

You need Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS and Linux
python -m pip install -e .
python -m ltcma demo --open
```

It takes less than a minute and opens the report in the browser. The files are in the new
`demo` folder: change `demo/config/settings.yaml` and run the command again to see the effect.
`python -m ltcma demo --reset` restores the initial settings and data.

![Efficient frontier of the demo](docs/images/demo_frontier.png)

![Portfolio and benchmark in the demo](docs/images/demo_performance.png)

These charts use the made-up data of the demo: they say nothing about real markets or about
the real LTCMA portfolio.

## How it works

For each year *T*:

1. **Read** the expected returns, volatilities and correlations of the LTCMA edition *T*.
2. **Select** the asset classes that can be invested in: those excluded in `universe.yaml` and
   those whose ETF has no price yet on 1 December *T−1* are left out.
3. **Optimise.** The expected returns are simulated many times, `mu_sim ~ N(mu, tau·Sigma)`, and
   each simulation gives an efficient frontier with `n_points` portfolios. Portfolio *k* is
   averaged over all the simulations (Michaud resampling with rank association). The averaged
   portfolio with the highest Sharpe ratio, measured with the original estimates, is chosen.
4. **Map** each asset class to its ETF.

The yearly portfolios are then **backtested** one after the other and compared with the benchmark. The portfolios are also rebalanced when a weight drifts beyond the threshold.

In the frontier chart, the coloured points are all the simulated portfolios, the blue line is the
efficient frontier and the white points are the resampled one. The white points often lie above
most of the cloud: averaging different portfolios keeps the average return but diversifies the
risk. Measured with the original estimates, they cannot go beyond the blue line.

## Use your own data

Put the files in `real_data`, which has the same layout as `demo` (the demo files also work as
templates), then run:

```bash
python -m ltcma run --open
```

| What | Where |
|---|---|
| LTCMA matrices, one Excel file per year | `real_data/data/raw/ltcma/{year}_matrix_correlation.xlsx` |
| Daily ETF prices (columns `datetime`, `close`, `return`) | `real_data/data/raw/prices/{TICKER}_daily_ibkr.csv` |
| Risk-free rate, €STR | downloaded from the ECB, no key needed |
| Parameters, excluded asset classes, ETF of each asset class | `real_data/config/` |

Each Excel file has a sheet `Matrix` with the names in column B, the arithmetic expected returns
in C, the volatilities in D and the lower triangle of the correlation matrix from column H. The
first asset is on row 3. The `ltcma` section of `settings.yaml` changes this layout.

## Commands

| Command | What it does |
|---|---|
| `python -m ltcma demo` | everything on made-up data |
| `python -m ltcma run` | everything on your data; `--n-sim 100` makes a quick test |
| `python -m ltcma report` | writes the report of the latest run again, without new simulations |
| `python -m ltcma sensitivity` | shows how the weights change with `tau` |

Every run is saved in its own folder, `outputs/<date_time>/`, with the report, the settings used,
the weights, the frontiers, all the simulated portfolios, the backtest and the metrics.

## Main settings

They are in `config/settings.yaml`, in `demo` or `real_data`.

| Setting | Meaning |
|---|---|
| `weight_max` | maximum weight of one asset class |
| `n_simulations`, `n_points` | simulations, and portfolios on each frontier: more is slower and more stable |
| `seed` | the same number gives the same results; `null` draws new ones at every run |
| `tau` | uncertainty of the expected returns; 1 is as large as one year of volatility |
| `threshold` | drift of a weight that triggers a rebalance (0.03 = 3 percentage points) |
| `transaction_cost_bps` | cost charged on the turnover |

## Assumptions and limits

- **Costs.** Results are gross of commissions, spreads and slippage (`transaction_cost_bps: 0`).
- **Benchmark.** iShares MSCI World EUR Hedged UCITS ETF (`IWDE`): developed-market equities, with
  currency risk hedged to the euro. It is 100% equity, so its risk differs from that of the
  portfolio: compare the Sharpe ratios and the drawdowns, not only the returns.
- **Timing.** The LTCMA edition *T* is assumed to be available on 1 December *T−1*, the date of the
  annual rebalance. The €STR used to choose the portfolio is the one known on that date.
- **Rebalancing.** At closing prices, every year and whenever a weight drifts beyond the threshold.
- **Simulation.** Only the expected returns are simulated; volatilities and correlations are fixed.
  `tau` is a choice, not an estimate: `sensitivity` shows how much it matters.
- **Correlations.** A matrix that is not positive definite is repaired, and a warning says so. This can happen due to rounded decimals. 
- **Currency.** All the ETF listings are in euro.
- **Metrics.** Sharpe, Sortino and CAPM use returns in excess of the daily €STR.

## Code

```
real_data/config/   settings.yaml, universe.yaml, proxies.csv
src/ltcma/
  data/             Excel files, prices, €STR, investable universe
  optim/            efficient frontier and resampling
  backtest/         annual and threshold rebalancing
  analytics/        metrics and CAPM
  viz/              charts and HTML report
  pipeline.py       the steps above, in order
  demo.py           made-up data
tests/              tests on made-up data
```

To run the tests: `python -m pip install -e ".[dev]"`, then `python -m pytest`.

## Disclaimer

Study project, not investment advice. It is not affiliated with or endorsed by J.P. Morgan,
Interactive Brokers or the ETF issuers.
