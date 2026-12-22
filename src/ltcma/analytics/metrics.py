"""Performance metrics. Every series is indexed by date.

- Excess returns use the DAILY €STR series (`rf_daily`), not a single rate
  applied to the whole history.
- Portfolio and benchmark are compared on their common trading dates. Returns
  are compounded between two common dates, so a day on which only one of the
  two has a price is never lost.
- The first date of the window is the base (return 0) for both, starting at S0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ltcma.analytics.capm import CAPMResult, capm_regression, expanding_beta, rolling_beta
from ltcma.config import MetricsConfig

ANN = 252


def max_drawdown(value: pd.Series) -> tuple[float, pd.Timestamp, pd.Series]:
    dd = value / value.cummax() - 1.0
    return float(dd.min()), dd.idxmin(), dd


def cagr(value: pd.Series) -> float:
    years = (value.index[-1] - value.index[0]).days / 365.25
    return float((value.iloc[-1] / value.iloc[0]) ** (1 / years) - 1)


def annual_vol(returns: pd.Series) -> float:
    return float(returns.iloc[1:].std(ddof=1) * np.sqrt(ANN))


def sharpe(returns: pd.Series, rf_daily: pd.Series) -> float:
    ex = (returns - rf_daily).iloc[1:]
    sd = ex.std(ddof=1)
    return float("nan") if np.isclose(sd, 0.0, atol=1e-12) else float(ex.mean() / sd * np.sqrt(ANN))


def sortino(returns: pd.Series, rf_daily: pd.Series) -> float:
    ex = (returns - rf_daily).iloc[1:]
    dd = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    return float("nan") if np.isclose(dd, 0.0, atol=1e-12) else float(ex.mean() / dd * np.sqrt(ANN))


def rolling_sharpe(returns: pd.Series, rf_daily: pd.Series, window: int) -> pd.Series:
    ex = (returns - rf_daily).iloc[1:]
    return (
        (ex.rolling(window).mean() / ex.rolling(window).std(ddof=1) * np.sqrt(ANN))
        .rename("rolling_sharpe")
        .dropna()
    )


def expanding_sharpe(returns: pd.Series, rf_daily: pd.Series, min_periods: int) -> pd.Series:
    ex = (returns - rf_daily).iloc[1:]
    s = ex.expanding(min_periods=min_periods).mean() / ex.expanding(min_periods=min_periods).std(ddof=1)
    return (s * np.sqrt(ANN)).rename("expanding_sharpe").dropna()


def value_from_returns(returns: pd.Series, s0: float) -> pd.Series:
    r = returns.copy()
    r.iloc[0] = 0.0  # the first day of the window is the base
    return (s0 * (1.0 + r).cumprod()).rename("value")


@dataclass
class SeriesMetrics:
    cagr: float
    vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_date: pd.Timestamp


@dataclass
class MetricsResult:
    portfolio: SeriesMetrics
    benchmark: SeriesMetrics
    capm: CAPMResult
    value: pd.DataFrame  # portfolio, benchmark
    drawdown: pd.DataFrame  # portfolio, benchmark
    returns: pd.DataFrame  # portfolio, benchmark, rf_daily
    rolling_sharpe: pd.Series
    expanding_sharpe: pd.Series
    rolling_beta: pd.Series
    expanding_beta: pd.Series

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({"portfolio": vars(self.portfolio), "benchmark": vars(self.benchmark)})


def _series_metrics(
    returns: pd.Series, rf_daily: pd.Series, s0: float
) -> tuple[SeriesMetrics, pd.Series, pd.Series]:
    v = value_from_returns(returns, s0)
    mdd, mdd_date, dd = max_drawdown(v)
    m = SeriesMetrics(
        cagr(v), annual_vol(returns), sharpe(returns, rf_daily), sortino(returns, rf_daily), mdd, mdd_date
    )
    return m, v, dd


def align_window(port: pd.Series, bench: pd.Series, start: str | None, end: str | None) -> pd.DataFrame:
    """Returns of both series between consecutive COMMON dates inside [start, end].

    The join is made on compounded values, not on daily returns: joining the
    returns would discard the portfolio return of every benchmark holiday.
    """
    levels = {
        k: (1.0 + s.dropna().sort_index()).cumprod() for k, s in (("portfolio", port), ("benchmark", bench))
    }
    df = pd.concat(levels, axis=1, join="inner").sort_index()
    if start is not None:
        df = df.loc[pd.Timestamp(start) :]
    if end is not None:
        df = df.loc[: pd.Timestamp(end)]
    if len(df) < 2:
        raise ValueError(f"Fewer than 2 common dates between portfolio and benchmark in [{start}, {end}]")
    return df.pct_change().fillna(0.0)


def compute_metrics(window: pd.DataFrame, rf_daily: pd.Series, cfg: MetricsConfig) -> MetricsResult:
    """`window` comes from `align_window`; `rf_daily` from `rf_daily_series(estr, window.index)`."""
    if not rf_daily.index.equals(window.index) or rf_daily.isna().any():
        raise ValueError("rf_daily must be computed on the dates of the window")
    rf = rf_daily
    p, b = window["portfolio"], window["benchmark"]
    mp, vp, ddp = _series_metrics(p, rf, cfg.s0)
    mb, vb, ddb = _series_metrics(b, rf, cfg.s0)
    ex_p, ex_b = (p - rf).iloc[1:], (b - rf).iloc[1:]
    return MetricsResult(
        portfolio=mp,
        benchmark=mb,
        capm=capm_regression(ex_p, ex_b),
        value=pd.DataFrame({"portfolio": vp, "benchmark": vb}),
        drawdown=pd.DataFrame({"portfolio": ddp, "benchmark": ddb}),
        returns=pd.DataFrame({"portfolio": p, "benchmark": b, "rf_daily": rf}),
        rolling_sharpe=rolling_sharpe(p, rf, cfg.rolling_window_sharpe),
        expanding_sharpe=expanding_sharpe(p, rf, cfg.expanding_min_periods),
        rolling_beta=rolling_beta(ex_p, ex_b, cfg.rolling_window_beta),
        expanding_beta=expanding_beta(ex_p, ex_b, cfg.expanding_min_periods),
    )
