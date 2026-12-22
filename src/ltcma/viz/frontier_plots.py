"""Simulation cloud, deterministic and resampled frontier: one year, or every year of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ltcma.optim.frontier import Frontier
from ltcma.optim.resampling import ResamplingResult
from ltcma.viz.kpi import kpi_card
from ltcma.viz.theme import COLOR_PRIMARY, COLOR_REF_LIGHT, COLOR_SECONDARY, DARK_TEMPLATE

if TYPE_CHECKING:
    from ltcma.io import RunData

HOVER = "σ: %{x:.4f}<br>μ: %{y:.4f}<extra></extra>"


def frontier_figure(frontier: Frontier, rs: ResamplingResult, title: str = "") -> go.Figure:
    cloud, rfr = rs.cloud, rs.frontier
    mv, rob = frontier.min_variance, rs.robust_point
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cloud["std_obs"],
            y=cloud["mu_obs"],
            mode="markers",
            name="Cloud Points",
            marker=dict(color=cloud["sim_id"], colorscale="Turbo", size=6, opacity=0.4),
            hovertemplate=HOVER,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frontier.points["std"],
            y=frontier.points["mu"],
            mode="lines",
            line=dict(color=COLOR_PRIMARY, width=2),
            name="Efficient Frontier",
            hovertemplate=HOVER,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rfr["std"],
            y=rfr["mu"],
            mode="markers",
            name="Resampled Frontier",
            marker=dict(color=COLOR_REF_LIGHT, size=7),
            hovertemplate=HOVER,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[mv["std"]],
            y=[mv["mu"]],
            mode="markers",
            name="Min Variance Portfolio",
            marker=dict(color=COLOR_SECONDARY, size=9),
            hovertemplate=HOVER,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[rob["std"]],
            y=[rob["mu"]],
            mode="markers",
            name="Robust Tangency Portfolio",
            marker=dict(color="gold", size=13, line=dict(color="#f0f0f0", width=1.5)),
            hovertemplate=HOVER,
        )
    )
    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis_title="σ",
        yaxis_title="μ",
        title=dict(
            text=title or "Monte Carlo Resampling - Robust Tangency Portfolio", x=0.5, xanchor="center"
        ),
        margin=dict(l=60, r=40, t=60, b=50),
        legend=dict(bgcolor="rgba(30,30,30,0.6)", bordercolor="#333333", borderwidth=1),
    )
    return fig


def frontier_by_year(run: RunData) -> go.Figure:
    """Frontier and EVERY simulated portfolio of a saved run, with a dropdown to pick the year.

    WebGL traces and compact number types keep hundreds of thousands of points usable.
    """
    years = sorted(int(y) for y in run.cloud["year"].unique())
    fig = go.Figure()

    def title(year: int, cloud: pd.DataFrame) -> str:
        return (
            f"Efficient Frontier {year} – {cloud['sim_id'].nunique():,} simulations, "
            f"{len(cloud):,} simulated portfolios"
        )

    def points(df: pd.DataFrame, x: str = "std", y: str = "mu") -> dict:
        return {"x": df[x].to_numpy(np.float32), "y": df[y].to_numpy(np.float32), "hovertemplate": HOVER}

    titles = []
    for year in years:
        cloud = run.cloud[run.cloud["year"] == year]
        curves = run.frontiers[run.frontiers["year"] == year]
        exact = curves[curves["kind"] == "deterministic"].sort_values("port_id")
        resampled = curves[curves["kind"] == "resampled"].sort_values("port_id")
        robust = resampled[resampled["port_id"] == run.info[str(year)]["robust_port_id"]]
        titles.append(title(year, cloud))
        shown = year == years[-1]
        fig.add_trace(
            go.Scattergl(
                **points(cloud, "std_obs", "mu_obs"),
                mode="markers",
                name="Simulated portfolios",
                marker=dict(
                    color=cloud["sim_id"].to_numpy(np.int32), colorscale="Turbo", size=4, opacity=0.4
                ),
                visible=shown,
            )
        )
        for df, name, style in (
            (exact, "Efficient Frontier", dict(mode="lines", line=dict(color=COLOR_PRIMARY, width=3))),
            (resampled, "Resampled Frontier", dict(mode="markers", marker=dict(color="#ffffff", size=6))),
            (
                exact.iloc[:1],
                "Min Variance Portfolio",
                dict(mode="markers", marker=dict(color=COLOR_SECONDARY, size=11)),
            ),
            (
                robust,
                "Robust Portfolio (chosen)",
                dict(
                    mode="markers",
                    marker=dict(color="gold", size=15, line=dict(color="#121212", width=1.5)),
                ),
            ),
        ):
            fig.add_trace(go.Scattergl(**points(df), name=name, visible=shown, **style))

    per_year = len(fig.data) // len(years)
    buttons = [
        dict(
            label=str(year),
            method="update",
            args=[
                {"visible": [j // per_year == i for j in range(len(fig.data))]},
                {"title.text": titles[i]},
            ],
        )
        for i, year in enumerate(years)
    ]
    fig.update_layout(
        template=DARK_TEMPLATE,
        height=700,
        title=dict(text=titles[-1], x=0.5, xanchor="center"),
        xaxis=dict(title="Volatility", tickformat=".1%"),
        yaxis=dict(title="Expected return", tickformat=".1%"),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12),
        margin=dict(l=60, r=40, t=100, b=90),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=len(years) - 1,
                buttons=buttons,
                x=0.5,
                xanchor="center",
                y=1.09,
                yanchor="top",
                bgcolor="#2a2a2a",
                bordercolor="#555555",
                font=dict(color="#888888"),
            )
        ],
    )
    return fig


def sims_per_port_figure(rs: ResamplingResult) -> go.Figure:
    """Simulations per port_id. The bars must all be equal."""
    counts = rs.weights["port_id"].value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=counts.index,
            y=counts.values,
            marker=dict(color=COLOR_PRIMARY),
            hovertemplate="Port ID: %{x}<br>Simulations: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis_title="Port ID",
        yaxis_title="Simulations",
        title=dict(text="Simulations per frontier point", x=0.5, xanchor="center"),
        margin=dict(l=60, r=40, t=60, b=50),
    )
    return fig


def robust_point_cards(rs: ResamplingResult) -> list[str]:
    p = rs.robust_point
    return [
        kpi_card(
            "Expected Return", f"{p['mu'] * 100:.2f}%", COLOR_PRIMARY if p["mu"] >= 0 else COLOR_SECONDARY
        ),
        kpi_card("Volatility", f"{p['std'] * 100:.2f}%", COLOR_PRIMARY),
        kpi_card(
            "Sharpe Ratio", f"{p['sharpe']:.3f}", COLOR_PRIMARY if p["sharpe"] >= 0 else COLOR_SECONDARY
        ),
        kpi_card("Frontier point", f"{rs.robust_port_id} / {len(rs.frontier)}", COLOR_PRIMARY),
    ]
