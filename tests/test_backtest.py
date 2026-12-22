import numpy as np
import pandas as pd
import pytest

from ltcma.backtest.engine import run_backtest
from ltcma.config import RebalanceConfig

CFG = RebalanceConfig(month=12, day=1, threshold=0.03, transaction_cost_bps=0.0, initial_capital=100.0)
DATES = pd.bdate_range("2019-12-02", "2020-12-10")


def W(**kw):
    return pd.Series(kw, dtype=float)


def test_constant_prices_flat_curve():
    p = pd.DataFrame({"X": 10.0, "Y": 20.0}, index=DATES)
    r = run_backtest(p, {2020: W(X=0.5, Y=0.5)}, CFG)
    assert np.allclose(r.series["close"], 100.0) and r.series.index[0] == DATES[0]


def test_single_asset_tracks_the_asset():
    x = pd.Series(np.linspace(10, 13, len(DATES)), index=DATES)
    r = run_backtest(pd.DataFrame({"X": x}), {2020: W(X=1.0)}, CFG)
    np.testing.assert_allclose(r.series["close"].to_numpy(), (100 * x / x.iloc[0]).to_numpy())


def test_annual_switch_uses_todays_prices():
    p = pd.DataFrame({"X": 100.0, "Y": 50.0}, index=DATES)
    p.loc["2020-12-01":, "X"] = 110.0  # +10% exactly on the rebalance day
    r = run_backtest(p, {2020: W(X=1.0), 2021: W(Y=1.0)}, CFG)
    assert r.series.loc["2020-12-01", "close"] == pytest.approx(110.0)
    assert r.series["close"].iloc[-1] == pytest.approx(110.0)


def test_missing_price_with_positive_weight_is_an_error():
    p = pd.DataFrame({"X": 10.0, "Z": np.nan}, index=DATES)
    with pytest.raises(ValueError, match="no price for"):
        run_backtest(p, {2020: W(X=0.5, Z=0.5)}, CFG)


def test_weights_must_sum_to_one():
    p = pd.DataFrame({"X": 10.0, "Y": 20.0}, index=DATES)
    with pytest.raises(ValueError, match="sum to"):
        run_backtest(p, {2020: W(X=0.5, Y=0.492)}, CFG)


def test_threshold_triggers_only_beyond_3pct():
    d = pd.bdate_range("2019-12-02", periods=4)
    # day 2: X +10% -> weight 52.4% (< 3pt drift); day 3: X +30% -> 56.5% (> 3pt)
    p = pd.DataFrame({"X": [100, 110, 130, 130.0], "Y": [100.0] * 4}, index=d)
    r = run_backtest(p, {2020: W(X=0.5, Y=0.5)}, CFG)
    assert r.events["kind"].tolist() == ["annual", "threshold"]
    assert r.events["date"].iloc[1] == d[2]


def test_stale_series_truncates():
    p = pd.DataFrame({"X": 10.0, "Y": 20.0}, index=DATES)
    p.loc["2020-06-01":, "Y"] = np.nan
    r = run_backtest(p, {2020: W(X=0.5, Y=0.5)}, CFG)
    assert r.truncated_at == pd.Timestamp("2020-06-01") and r.series.index[-1] < pd.Timestamp("2020-06-01")


def test_transaction_costs():
    p = pd.DataFrame({"X": 10.0, "Y": 20.0}, index=DATES)
    from dataclasses import replace

    r = run_backtest(p, {2020: W(X=0.5, Y=0.5)}, replace(CFG, transaction_cost_bps=10))
    assert r.series["close"].iloc[0] == pytest.approx(100 - 100 * 10 / 1e4)
