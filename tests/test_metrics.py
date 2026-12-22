import numpy as np
import pandas as pd
import pytest

from ltcma.analytics.capm import capm_regression, expanding_beta, rolling_beta
from ltcma.analytics.metrics import align_window, cagr, compute_metrics, max_drawdown, rolling_sharpe, sharpe
from ltcma.config import MetricsConfig
from ltcma.data.rates import parse_ecb_csv, rf_as_of, rf_daily_series

D = pd.bdate_range("2020-01-01", periods=300)


def test_max_drawdown_known():
    v = pd.Series([100, 120, 90, 110, 130.0], index=D[:5])
    mdd, when, _ = max_drawdown(v)
    assert mdd == pytest.approx(-0.25) and when == D[2]


def test_cagr_constant_growth():
    idx = pd.DatetimeIndex(["2020-01-01", "2022-01-01"])
    v = pd.Series([100, 121.0], index=idx)
    assert cagr(v) == pytest.approx(0.1, rel=1e-3)


def test_sharpe_zero_when_mean_excess_is_zero():
    d = pd.bdate_range("2020-01-01", periods=301)
    rf = pd.Series(0.0001, index=d)
    noise = np.r_[0.0, np.tile([0.01, -0.01], 150)]  # day 0 is the base and is skipped
    assert sharpe(rf + noise, rf) == pytest.approx(0.0, abs=1e-12)
    # identical to rf -> undefined (0/0)
    assert np.isnan(sharpe(rf.copy(), rf))


def test_beta_one_against_itself():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(D)), index=D)
    assert capm_regression(r, r).beta == pytest.approx(1.0)
    assert rolling_beta(r, r, 20).round(12).eq(1).all() and expanding_beta(r, r, 20).round(12).eq(1).all()


def test_rf_daily_act360_and_as_of():
    estr = pd.Series([0.036, 0.04], index=pd.DatetimeIndex(["2023-01-05", "2023-01-09"]))
    d = pd.DatetimeIndex(["2023-01-06", "2023-01-09", "2023-01-10"])  # Fri, Mon, Tue
    rf = rf_daily_series(estr, d)
    assert rf.iloc[0] == 0.0
    assert rf.iloc[1] == pytest.approx(0.036 * 3 / 360)  # Monday accrues 3 days
    assert rf.iloc[2] == pytest.approx(0.04 / 360)
    assert rf_as_of(estr, pd.Timestamp("2023-01-08")) == 0.036
    with pytest.raises(ValueError):
        rf_as_of(estr, pd.Timestamp("2022-12-01"))


def test_same_series_same_metrics():
    r = pd.Series(np.random.default_rng(1).normal(0.0003, 0.01, len(D)), index=D)
    window = align_window(r, r.copy(), None, None)
    res = compute_metrics(window, pd.Series(0.0, index=D), MetricsConfig(s0=100))
    assert res.portfolio.cagr == pytest.approx(res.benchmark.cagr)
    assert res.value["portfolio"].iloc[0] == 100.0 == res.value["benchmark"].iloc[0]


def test_benchmark_holiday_does_not_lose_portfolio_returns():
    port = pd.Series([0.0, 0.01, 0.10, -0.02, 0.03], index=D[:5])
    bench = pd.Series([0.0, 0.02, 0.01, 0.01], index=D[[0, 1, 3, 4]])  # closed on D[2]
    w = align_window(port, bench, None, None)
    assert list(w.index) == list(bench.index)
    assert w.loc[D[3], "portfolio"] == pytest.approx(1.10 * 0.98 - 1)  # two days compounded
    assert (1 + w["portfolio"]).prod() == pytest.approx((1 + port).prod())
    assert (1 + w["benchmark"]).prod() == pytest.approx((1 + bench).prod())


def test_window_starts_from_zero_and_rf_must_match_dates():
    r = pd.Series(0.01, index=D)
    w = align_window(r, r, str(D[10].date()), str(D[20].date()))
    assert len(w) == 11 and (w.iloc[0] == 0).all() and w["portfolio"].iloc[1] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="dates of the window"):
        compute_metrics(w, pd.Series(0.0, index=D), MetricsConfig())


def test_rolling_sharpe_ignores_the_base_day():
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, 40), index=D[:40])
    rf = pd.Series(0.0, index=r.index)
    s = rolling_sharpe(r, rf, 10)
    assert s.index[0] == D[10] and s.iloc[0] == pytest.approx(
        r.iloc[1:11].mean() / r.iloc[1:11].std() * 252**0.5
    )


def test_parse_ecb_csv():
    txt = "KEY,FREQ,TIME_PERIOD,OBS_VALUE\nEST.B,B,2019-10-01,-0.549\nEST.B,B,2019-10-02,-0.551\n"
    s = parse_ecb_csv(txt)
    assert s.iloc[0] == pytest.approx(-0.00549) and s.index[1] == pd.Timestamp("2019-10-02")
