"""Smoke test: every chart builds from pipeline objects without globals."""

import numpy as np

from ltcma import io, pipeline
from ltcma.config import load_config
from ltcma.viz import allocation_plots, dashboard, frontier_plots


def test_frontier_by_year_shows_every_simulation(fake_project):
    cfg = load_config(fake_project / "config/settings.yaml")
    results = pipeline.run_all_years(cfg)
    run = io.load_run(io.save_run(cfg, results))
    fig = frontier_plots.frontier_by_year(run)
    clouds = [t for t in fig.data if t.name == "Simulated portfolios"]
    assert [len(t.x) for t in clouds] == [40 * 12, 40 * 12]  # simulations x points, no sampling
    assert [t.visible for t in clouds] == [False, True]  # the latest year first
    for t, y in zip([t for t in fig.data if t.name.startswith("Robust")], (2021, 2022), strict=True):
        np.testing.assert_allclose(
            [t.x[0], t.y[0]], results[y].resampling.robust_point[["std", "mu"]], rtol=1e-5
        )


def test_all_figures_build(fake_project):
    cfg = load_config(fake_project / "config/settings.yaml")
    inputs = pipeline.load_inputs(cfg)
    results = pipeline.run_all_years(cfg, inputs)
    r = results[2022]
    assert len(frontier_plots.frontier_figure(r.frontier, r.resampling).data) == 5
    counts = frontier_plots.sims_per_port_figure(r.resampling).data[0].y
    assert len(set(counts)) == 1  # flat bars
    assert len(frontier_plots.robust_point_cards(r.resampling)) == 4
    cats = {y: res.category_weights for y, res in results.items()}
    allocation_plots.composition_over_time(cats)
    allocation_plots.composition_by_year(cats)
    m = pipeline.run_metrics(pipeline.backtest(results, inputs, cfg), inputs, cfg)
    figs = dashboard.metrics_dashboard(m, show=False)
    assert set(figs) == {"performance", "sharpe", "capm", "beta"}
    assert len(figs["performance"].frames) > 1
