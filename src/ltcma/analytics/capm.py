"""CAPM regression and rolling/expanding beta, on EXCESS returns."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import statsmodels.api as sm

ANN = 252


@dataclass
class CAPMResult:
    alpha: float
    alpha_annualized: float
    alpha_se: float
    alpha_se_annualized: float
    alpha_pvalue: float
    beta: float
    beta_se: float
    beta_pvalue: float
    r_squared: float
    n_obs: int
    excess_portfolio: pd.Series
    excess_benchmark: pd.Series


def capm_regression(excess_port: pd.Series, excess_bench: pd.Series) -> CAPMResult:
    df = pd.concat({"port": excess_port, "bench": excess_bench}, axis=1).dropna()
    res = sm.OLS(df["port"], sm.add_constant(df["bench"])).fit()
    a, b = res.params["const"], res.params["bench"]
    return CAPMResult(
        alpha=float(a),
        alpha_annualized=float(a * ANN),
        alpha_se=float(res.bse["const"]),
        alpha_se_annualized=float(res.bse["const"] * ANN),
        alpha_pvalue=float(res.pvalues["const"]),
        beta=float(b),
        beta_se=float(res.bse["bench"]),
        beta_pvalue=float(res.pvalues["bench"]),
        r_squared=float(res.rsquared),
        n_obs=int(res.nobs),
        excess_portfolio=df["port"],
        excess_benchmark=df["bench"],
    )


def rolling_beta(excess_port: pd.Series, excess_bench: pd.Series, window: int) -> pd.Series:
    cov = excess_port.rolling(window).cov(excess_bench)
    return (cov / excess_bench.rolling(window).var()).rename("rolling_beta").dropna()


def expanding_beta(excess_port: pd.Series, excess_bench: pd.Series, min_periods: int) -> pd.Series:
    cov = excess_port.expanding(min_periods=min_periods).cov(excess_bench)
    return (cov / excess_bench.expanding(min_periods=min_periods).var()).rename("expanding_beta").dropna()
