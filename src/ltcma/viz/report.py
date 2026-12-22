"""One self-contained HTML page with the results of a run (opens in any browser, offline)."""

from __future__ import annotations

from html import escape
from pathlib import Path

import plotly.graph_objects as go

from ltcma.analytics.metrics import compute_metrics
from ltcma.config import MetricsConfig
from ltcma.io import RunData
from ltcma.viz import allocation_plots, dashboard, frontier_plots
from ltcma.viz.kpi import kpi_section_html

STYLE = """
body{background:#121212;color:#f0f0f0;font-family:Arial,sans-serif;max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:1.5rem} p{color:#aaaaaa} .scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:.85rem;margin:12px 0} th,td{padding:5px 10px;text-align:right}
th{color:#aaaaaa} tbody tr:nth-child(odd){background:#1e1e1e} tbody th{text-align:left}
"""


def _static(fig: go.Figure) -> go.Figure:
    """Without the animation: its frames would make the page tens of MB."""
    fig = go.Figure(data=fig.data, layout=fig.layout)
    fig.layout.updatemenus = None
    fig.layout.sliders = None
    return fig


def write_report(run: RunData) -> Path:
    """Write report.html in the folder of a saved run, using only what was saved there."""
    returns = run.returns
    metrics = compute_metrics(
        returns[["portfolio", "benchmark"]], returns["rf_daily"], MetricsConfig(**run.config["metrics"])
    )
    made_up = run.allocations["proxy"].str.endswith("(demo)").all()
    title = "LTCMA demo (made-up data)" if made_up else "LTCMA robust allocation"
    figs = dashboard.metrics_dashboard(metrics, show=False)
    dates = metrics.value.index
    first = True

    def chart(fig: go.Figure) -> str:
        nonlocal first
        html = fig.to_html(full_html=False, include_plotlyjs=first)
        first = False
        return html

    table = run.ticker_weights().map("{:.1%}".format).rename_axis(index=None, columns=None)
    parts = [
        f"<h1>{escape(title)}</h1>",
        f"<p>{dates[0]:%d-%m-%Y} to {dates[-1]:%d-%m-%Y}</p>",
        kpi_section_html("Portfolio", dashboard.stats_cards(metrics.portfolio, "Portfolio")),
        kpi_section_html("", dashboard.ratio_cards(metrics.portfolio, "Portfolio")),
        kpi_section_html("Benchmark", dashboard.stats_cards(metrics.benchmark, "Benchmark")),
        kpi_section_html("", dashboard.ratio_cards(metrics.benchmark, "Benchmark")),
        chart(_static(figs["performance"])),
        chart(frontier_plots.frontier_by_year(run)),
        chart(allocation_plots.composition_over_time(run.category_weights())),
        f'<h2>ETF weights</h2><div class="scroll">{table.to_html(border=0)}</div>',
        chart(figs["sharpe"]),
        kpi_section_html("CAPM", dashboard.capm_cards(metrics)),
        chart(figs["capm"]),
        chart(figs["beta"]),
    ]
    page = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>'
        f"<style>{STYLE}</style></head><body>{''.join(parts)}</body></html>"
    )
    path = run.path / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
