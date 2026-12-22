"""End-to-end orchestration: one function per step, everything passed explicitly.

cfg = load_config("real_data/config/settings.yaml")
inputs = load_inputs(cfg)
results = run_all_years(cfg, inputs)
bt = backtest(results, inputs, cfg)
metrics = run_metrics(bt, inputs, cfg)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ltcma.analytics.metrics import MetricsResult, align_window, compute_metrics
from ltcma.backtest.engine import BacktestResult, run_backtest
from ltcma.config import Config
from ltcma.data.ltcma_loader import LTCMAData, load_ltcma
from ltcma.data.prices import first_valid_dates, load_price_panel, load_price_series, ticker_csv_path
from ltcma.data.rates import get_estr, rf_as_of, rf_daily_series
from ltcma.data.universe import UniverseSpec, YearUniverse, load_universe, proxy_availability, select_universe
from ltcma.mapping import clean_weights, load_proxies, map_to_proxies, ticker_weights, weights_by_category
from ltcma.optim.frontier import Frontier, FrontierSolver, efficient_frontier
from ltcma.optim.resampling import ResamplingResult, resample

logger = logging.getLogger(__name__)


@dataclass
class Inputs:
    proxies: pd.DataFrame
    spec: UniverseSpec
    prices: pd.DataFrame
    availability: pd.Series  # asset class -> first tradable date of its proxy
    estr: pd.Series


@dataclass
class YearResult:
    year: int
    universe: YearUniverse
    data: LTCMAData  # restricted to the investable universe
    rf: float
    frontier: Frontier  # deterministic
    resampling: ResamplingResult
    robust_weights: pd.Series  # per asset class, cleaned, sum 1
    proxy_allocation: pd.DataFrame  # per asset class with proxy/ticker/category

    @property
    def ticker_weights(self) -> pd.Series:
        return ticker_weights(self.proxy_allocation)

    @property
    def category_weights(self) -> pd.Series:
        return weights_by_category(self.proxy_allocation)


def load_inputs(cfg: Config) -> Inputs:
    proxies = load_proxies(cfg.paths.proxies)
    spec = load_universe(cfg.paths.universe)
    tickers = [*proxies["ticker"].unique(), cfg.metrics.benchmark_ticker]
    prices = load_price_panel(cfg.paths.prices_dir, tickers)
    availability = proxy_availability(proxies, first_valid_dates(prices))
    estr = get_estr(cfg.rates, cfg.paths.cache_dir, cfg.fred_api_key)
    return Inputs(proxies, spec, prices, availability, estr)


def optimize_year(year: int, cfg: Config, inputs: Inputs) -> YearResult:
    decision = cfg.rebalance.decision_date(year)
    full = load_ltcma(year, cfg.paths.ltcma_dir, cfg.ltcma, inputs.spec.excel_last_row.get(year))
    uni = select_universe(year, full.assets, inputs.spec, inputs.proxies, inputs.availability, decision)
    data = full.subset(uni.included)
    rf = rf_as_of(inputs.estr, decision)
    logger.info("%d: rf = %.4f%% (€STR at %s)", year, rf * 100, decision.date())

    o = cfg.optim
    mu, sigma = data.mu.to_numpy(), data.cov.to_numpy()
    fs = FrontierSolver(sigma, o.weight_min, o.weight_max, o.max_short, o.solver)
    frontier = efficient_frontier(
        data.assets,
        mu,
        sigma,
        rf,
        o.weight_min,
        o.weight_max,
        o.max_short,
        o.n_points,
        o.solver,
        frontier_solver=fs,
    )
    rs = resample(data.assets, mu, sigma, rf, o, label=str(year))
    weights = clean_weights(rs.robust_weights, o.weight_min, o.weight_max)
    alloc = map_to_proxies(weights, inputs.proxies)
    return YearResult(year, uni, data, rf, frontier, rs, weights, alloc)


def run_all_years(cfg: Config, inputs: Inputs | None = None) -> dict[int, YearResult]:
    inputs = inputs or load_inputs(cfg)
    return {y: optimize_year(y, cfg, inputs) for y in cfg.years}


def backtest(results: dict[int, YearResult], inputs: Inputs, cfg: Config) -> BacktestResult:
    targets = {y: r.ticker_weights for y, r in results.items()}
    return run_backtest(inputs.prices, targets, cfg.rebalance)


def benchmark_returns(cfg: Config) -> pd.Series:
    df = load_price_series(ticker_csv_path(cfg.paths.prices_dir, cfg.metrics.benchmark_ticker))
    implied = df["close"].pct_change()
    mismatch = ((df["return"] - implied).abs() > 1e-4).iloc[1:].mean()
    if mismatch > 0.01:
        logger.warning(
            "Benchmark: the CSV 'return' column differs from close.pct_change() on %.1f%% of days "
            "(percent units? dividends?)",
            mismatch * 100,
        )
    return df["return"]


def run_metrics(bt: BacktestResult, inputs: Inputs, cfg: Config) -> MetricsResult:
    bench = benchmark_returns(cfg)
    window = align_window(bt.series["return"], bench, cfg.metrics.start_date, cfg.metrics.end_date)
    rf_daily = rf_daily_series(inputs.estr, window.index)
    return compute_metrics(window, rf_daily, cfg.metrics)


def tau_sensitivity(cfg: Config, taus: list[float], inputs: Inputs | None = None) -> pd.DataFrame:
    """Robust weights by category for each tau. Rows (tau, category), columns years."""
    inputs = inputs or load_inputs(cfg)
    out = {}
    for tau in taus:
        c = replace(cfg, optim=replace(cfg.optim, tau=tau))
        res = run_all_years(c, inputs)
        out[tau] = pd.DataFrame({y: r.category_weights for y, r in res.items()}).fillna(0.0)
    table = pd.concat(out, names=["tau", "category"])
    return table.sort_index(level=[0, 1], ascending=[False, True])


def deterministic_vs_resampled(result: YearResult) -> pd.DataFrame:
    """Weights of the deterministic tangency portfolio vs the robust one (diagnostic)."""
    f = result.frontier
    det = f.weights.loc[f.points["sharpe"].idxmax()]
    return (
        pd.DataFrame({"deterministic_tangency": det, "robust": result.robust_weights})
        .replace(0.0, np.nan)
        .dropna(how="all")
        .fillna(0.0)
        .sort_values("robust", ascending=False)
    )
