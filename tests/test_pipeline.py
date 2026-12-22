"""End-to-end on a synthetic project (no real data, no network)."""

import logging

import numpy as np
import pandas as pd
import pytest

from ltcma import io, pipeline
from ltcma.config import load_config


@pytest.fixture
def run(fake_project):
    cfg = load_config(fake_project / "config/settings.yaml")
    inputs = pipeline.load_inputs(cfg)
    results = pipeline.run_all_years(cfg, inputs)
    return cfg, inputs, results


def test_universe_and_allocations(run, caplog):
    cfg, inputs, results = run
    r21, r22 = results[2021], results[2022]
    assert "Chinese Domestic Equity" not in r21.universe.included  # proxy listed in 2021
    assert "Chinese Domestic Equity" in r22.universe.included
    assert "Euro Cash" in r21.universe.structural
    for r in results.values():
        assert r.robust_weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert r.ticker_weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert r.category_weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert r.resampling.weights.groupby("port_id").size().nunique() == 1
        assert r.rf == pytest.approx(-0.0057)
    # two asset classes share DX2E: ticker weight is their sum
    pa = r22.proxy_allocation
    assert r22.ticker_weights.get("DX2E", 0) == pytest.approx(pa.loc[pa.ticker == "DX2E", "weight"].sum())


def test_backtest_metrics_and_persistence(run, tmp_path):
    cfg, inputs, results = run
    bt = pipeline.backtest(results, inputs, cfg)
    assert bt.series.index[0] == pd.Timestamp("2020-12-01")
    assert (bt.events["kind"] == "annual").sum() == 2
    m = pipeline.run_metrics(bt, inputs, cfg)
    assert np.isfinite([m.portfolio.sharpe, m.benchmark.sharpe, m.capm.beta]).all()
    out = io.save_run(cfg, results, bt, m, out_dir=tmp_path / "run")
    rd = io.load_run(out)
    assert set(rd.allocations["year"]) == {2021, 2022}
    assert rd.ticker_weights().sum().round(10).eq(1).all()
    csv = pd.read_csv(out / "portfolio_backtest.csv", dtype={"datetime": str})
    assert list(csv.columns) == ["datetime", "close", "return"] and len(csv) == len(bt.series)
    assert m.value.index.equals(m.returns.index) and pd.Timestamp("2021-05-03") not in m.value.index
    full = bt.series["close"].loc[m.value.index]
    assert m.value["portfolio"].iloc[-1] / 100 == pytest.approx(full.iloc[-1] / full.iloc[0])


def test_tau_sensitivity_table(fake_project):
    from dataclasses import replace

    cfg = load_config(fake_project / "config/settings.yaml")
    cfg = replace(cfg, optim=replace(cfg.optim, n_simulations=10), years=(2022,))
    t = pipeline.tau_sensitivity(cfg, [1.0, 0.1])
    assert set(t.index.get_level_values("tau")) == {1.0, 0.1}
    assert t.groupby(level="tau").sum()[2022].round(10).eq(1).all()


def test_unknown_asset_class_stops_the_run(fake_project, caplog):
    cfg = load_config(fake_project / "config/settings.yaml")
    proxies = pd.read_csv(cfg.paths.proxies)
    proxies[proxies["asset class"] != "Gold"].to_csv(cfg.paths.proxies, index=False)
    with caplog.at_level(logging.INFO), pytest.raises(ValueError, match="Gold"):
        pipeline.run_all_years(cfg)
