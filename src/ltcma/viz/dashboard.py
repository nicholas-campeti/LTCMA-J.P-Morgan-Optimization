"""Metrics dashboard driven by MetricsResult."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ltcma.analytics.metrics import MetricsResult, SeriesMetrics
from ltcma.viz.kpi import kpi_card, render_kpi_section
from ltcma.viz.theme import COLOR_PRIMARY, COLOR_REF, COLOR_REF_LIGHT, COLOR_SECONDARY, DARK_TEMPLATE


def _signed(x: float) -> str:
    return COLOR_PRIMARY if x >= 0 else COLOR_SECONDARY


def stats_cards(m: SeriesMetrics, who: str) -> list[str]:
    return [
        kpi_card(f"{who} CAGR", f"{m.cagr * 100:.2f}%", _signed(m.cagr)),
        kpi_card(f"{who} Volatility", f"{m.vol * 100:.2f}%", COLOR_PRIMARY),
        kpi_card(f"{who} Max Drawdown", f"{m.max_drawdown * 100:.2f}%", COLOR_SECONDARY),
    ]


def ratio_cards(m: SeriesMetrics, who: str) -> list[str]:
    return [
        kpi_card(f"{who} Sharpe Ratio", f"{m.sharpe:.3f}", _signed(m.sharpe)),
        kpi_card(f"{who} Sortino Ratio", f"{m.sortino:.3f}", _signed(m.sortino)),
    ]


def capm_cards(res: MetricsResult) -> list[str]:
    c = res.capm
    return [
        kpi_card(
            "Annualized Alpha",
            f"{c.alpha_annualized * 100:.2f}%",
            _signed(c.alpha_annualized),
            sub=f"SE = {c.alpha_se_annualized:.4f} &nbsp;|&nbsp; p-value = {c.alpha_pvalue:.4f}",
        ),
        kpi_card(
            "Beta (CAPM)",
            f"{c.beta:.3f}",
            COLOR_PRIMARY,
            sub=f"SE = {c.beta_se:.4f} &nbsp;|&nbsp; p-value = {c.beta_pvalue:.4f}",
        ),
        kpi_card("R² (CAPM)", f"{c.r_squared:.3f}", COLOR_PRIMARY),
    ]


def build_animated_dashboard(panels, n_frames=150, frame_duration=20, vertical_spacing=0.14, height=750):
    """Stacked panels animated in sync by one slider + Play/Pause."""
    rows = len(panels)
    fig = make_subplots(
        rows=rows,
        cols=1,
        subplot_titles=[p["title"] for p in panels],
        vertical_spacing=vertical_spacing,
        row_heights=[p.get("row_height", 1 / rows) for p in panels],
    )
    animated = []
    for r, panel in enumerate(panels, start=1):
        for tr in panel["traces"]:
            idx = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=tr["x"],
                    y=tr["y"],
                    name=tr.get("name"),
                    mode=tr.get("mode", "lines"),
                    line=dict(width=tr.get("width", 2), color=tr.get("color")),
                    fill=tr.get("fill"),
                    fillcolor=tr.get("fillcolor"),
                    hovertemplate=tr.get("hovertemplate"),
                    showlegend=tr.get("showlegend", True),
                ),
                row=r,
                col=1,
            )
            animated.append({"index": idx, "x": np.asarray(tr["x"]), "y": np.asarray(tr["y"])})
        fig.update_xaxes(title_text=panel.get("x_title"), range=panel.get("x_range"), row=r, col=1)
        fig.update_yaxes(title_text=panel.get("y_title"), range=panel.get("y_range"), row=r, col=1)

    master_len = max(len(a["x"]) for a in animated)
    stride = max(1, master_len // n_frames)
    positions = list(range(0, master_len, stride))
    if positions[-1] != master_len - 1:
        positions.append(master_len - 1)
    frames = []
    for i, k in enumerate(positions):
        frac = k / (master_len - 1) if master_len > 1 else 1.0
        data = []
        for a in animated:
            j = min(len(a["x"]) - 1, round(frac * (len(a["x"]) - 1)))
            data.append(go.Scatter(x=a["x"][: j + 1], y=a["y"][: j + 1]))
        frames.append(go.Frame(data=data, name=str(i), traces=[a["index"] for a in animated]))

    master_x = max(animated, key=lambda a: len(a["x"]))["x"]
    steps = []
    for i, k in enumerate(positions):
        x_val = master_x[min(k, len(master_x) - 1)]
        label = (
            pd.Timestamp(x_val).strftime("%d-%m-%Y")
            if isinstance(x_val, (np.datetime64, pd.Timestamp))
            else f"{x_val:.2f}"
        )
        steps.append(
            dict(
                method="animate",
                label=label,
                args=[
                    [str(i)],
                    dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0)),
                ],
            )
        )
    fig.frames = frames
    fig.update_layout(
        template=DARK_TEMPLATE,
        height=height,
        showlegend=True,
        hovermode="closest",
        legend=dict(
            orientation="h",
            x=0.995,
            xanchor="right",
            y=1.13,
            bgcolor="rgba(30,30,30,0.6)",
            bordercolor="#444444",
            borderwidth=1,
        ),
        margin=dict(l=55, r=30, t=90, b=100),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                showactive=False,
                x=0.0,
                xanchor="left",
                y=1.08,
                yanchor="top",
                bgcolor="#2a2a2a",
                bordercolor="#444444",
                borderwidth=1,
                font=dict(color="#f0f0f0"),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=frame_duration, redraw=True),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=len(steps) - 1,
                x=0.04,
                len=0.92,
                y=-0.05,
                currentvalue=dict(prefix="⏱ Shared time: ", font=dict(color="#f0f0f0", size=12)),
                pad=dict(t=30),
                bgcolor="#2a2a2a",
                bordercolor="#444444",
                font=dict(color="#f0f0f0", size=10),
                steps=steps,
            )
        ],
    )
    return fig


def performance_and_drawdown(res: MetricsResult) -> go.Figure:
    v, dd = res.value, res.drawdown
    dates = v.index
    hv = "%{x|%d-%m-%Y}<br>Value: €%{y:,.0f}<extra></extra>"
    panels = [
        dict(
            title="Portfolio Vs Benchmark",
            row_height=0.58,
            x_title="Date",
            y_title="Value (€)",
            x_range=[dates.min(), dates.max()],
            y_range=[v.min().min() * 0.95, v.max().max() * 1.05],
            traces=[
                dict(
                    x=dates,
                    y=v["portfolio"].to_numpy(),
                    name="Portfolio",
                    color=COLOR_SECONDARY,
                    hovertemplate=hv,
                ),
                dict(
                    x=dates,
                    y=v["benchmark"].to_numpy(),
                    name="Benchmark",
                    color=COLOR_PRIMARY,
                    hovertemplate=hv,
                ),
            ],
        ),
        dict(
            title="Drawdown: Portfolio vs Benchmark (overlaid)",
            row_height=0.42,
            x_title="Date",
            y_title="Drawdown (%)",
            x_range=[dates.min(), dates.max()],
            y_range=[dd.min().min() * 100 * 1.05, 5],
            traces=[
                dict(
                    x=dates,
                    y=dd["benchmark"].to_numpy() * 100,
                    name="Benchmark Drawdown",
                    color=COLOR_PRIMARY,
                    fill="tozeroy",
                    fillcolor="rgba(79, 195, 247, 0.15)",
                    hovertemplate="%{x|%d-%m-%Y}<br>Benchmark Drawdown: %{y:.2f}%<extra></extra>",
                ),
                dict(
                    x=dates,
                    y=dd["portfolio"].to_numpy() * 100,
                    name="Portfolio Drawdown",
                    color=COLOR_SECONDARY,
                    fill="tozeroy",
                    fillcolor="rgba(255, 107, 107, 0.20)",
                    hovertemplate="%{x|%d-%m-%Y}<br>Portfolio Drawdown: %{y:.2f}%<extra></extra>",
                ),
            ],
        ),
    ]
    return build_animated_dashboard(panels, height=750)


def _dynamic_pair(left: pd.Series, right: pd.Series, titles, y_title, title, ref_one=False) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles, horizontal_spacing=0.10)
    fig.add_trace(
        go.Scatter(
            x=left.index,
            y=left.values,
            mode="lines",
            showlegend=False,
            line=dict(color=COLOR_PRIMARY, width=1.8),
            hovertemplate="%{x|%d-%m-%Y}<br>%{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    if ref_one:
        fig.add_hline(
            y=1,
            row=1,
            col=1,
            line_dash="dash",
            line_color=COLOR_SECONDARY,
            line_width=1.2,
            annotation_text="β = 1",
            annotation_font_color=COLOR_SECONDARY,
        )
        fig.add_hline(
            y=left.mean(),
            row=1,
            col=1,
            line_dash="dot",
            line_color=COLOR_REF,
            line_width=1,
            annotation_text=f"mean = {left.mean():.2f}",
            annotation_font_color=COLOR_REF_LIGHT,
        )
    fig.add_trace(
        go.Scatter(
            x=right.index,
            y=right.values,
            mode="lines",
            showlegend=False,
            line=dict(color=COLOR_PRIMARY, width=1.8),
            hovertemplate="%{x|%d-%m-%Y}<br>%{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    final = right.iloc[-1]
    fig.add_hline(
        y=final,
        row=1,
        col=2,
        line_dash="dash",
        line_color=COLOR_SECONDARY,
        line_width=1.5,
        annotation_text=f"final = {final:.3f}",
        annotation_font_color=COLOR_SECONDARY,
    )
    if not ref_one:
        fig.add_hline(y=0, row=1, col=2, line_dash="dot", line_color=COLOR_REF, line_width=1)
    for c in (1, 2):
        fig.update_xaxes(title_text="Date", row=1, col=c)
        fig.update_yaxes(title_text=y_title, row=1, col=c)
    fig.update_layout(
        template=DARK_TEMPLATE,
        height=420,
        margin=dict(l=50, r=30, t=80, b=60),
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
    )
    return fig


def sharpe_charts(res: MetricsResult) -> go.Figure:
    return _dynamic_pair(
        res.rolling_sharpe.dropna(),
        res.expanding_sharpe,
        ["Rolling Sharpe Ratio", "Expanding Sharpe Ratio"],
        "Sharpe (ann.)",
        "Dynamic Sharpe Ratio Analysis (excess over daily €STR)",
    )


def beta_charts(res: MetricsResult) -> go.Figure:
    return _dynamic_pair(
        res.rolling_beta,
        res.expanding_beta,
        ["Rolling Beta", "Expanding Beta"],
        "Beta",
        "Dynamic Beta Analysis (excess returns)",
        ref_one=True,
    )


def capm_chart(res: MetricsResult) -> go.Figure:
    c = res.capm
    xb, yp = c.excess_benchmark, c.excess_portfolio
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xb.to_numpy(),
            y=yp.to_numpy(),
            mode="markers",
            name="Excess Returns",
            marker=dict(color=COLOR_PRIMARY, size=5, opacity=0.5, line=dict(width=0)),
            hovertemplate="Benchmark: %{x:.4%}<br>Portfolio: %{y:.4%}<extra></extra>",
        )
    )
    x_line = np.linspace(xb.min(), xb.max(), 100)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=c.alpha + c.beta * x_line,
            mode="lines",
            name="CAPM Regression Line",
            line=dict(color=COLOR_SECONDARY, width=2.5),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#555555", line_width=0.8)
    fig.add_vline(x=0, line_dash="dash", line_color="#555555", line_width=0.8)
    fig.update_layout(
        template=DARK_TEMPLATE,
        height=420,
        margin=dict(l=50, r=30, t=90, b=60),
        title=dict(text=f"CAPM Regression (n = {c.n_obs})", x=0.5, xanchor="center", font=dict(size=16)),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.12),
        xaxis=dict(title_text="Excess Return Benchmark", tickformat=".2%"),
        yaxis=dict(title_text="Excess Return Portfolio", tickformat=".2%"),
    )
    return fig


def metrics_dashboard(res: MetricsResult, show: bool = True) -> dict[str, go.Figure]:
    """Build the figures and, in a notebook, render them with the KPI cards."""
    figs = {
        "performance": performance_and_drawdown(res),
        "sharpe": sharpe_charts(res),
        "capm": capm_chart(res),
        "beta": beta_charts(res),
    }
    if show:
        render_kpi_section("Portfolio Statistics", stats_cards(res.portfolio, "Portfolio"))
        render_kpi_section("", stats_cards(res.benchmark, "Benchmark"))
        figs["performance"].show()
        render_kpi_section("Ratios", ratio_cards(res.portfolio, "Portfolio"))
        render_kpi_section("", ratio_cards(res.benchmark, "Benchmark"))
        figs["sharpe"].show()
        render_kpi_section("CAPM Model", capm_cards(res))
        figs["capm"].show()
        figs["beta"].show()
    return figs
