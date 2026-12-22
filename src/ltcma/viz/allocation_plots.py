"""Portfolio composition over the years (by asset-class category)."""

from __future__ import annotations

import itertools

import pandas as pd
import plotly.graph_objects as go

from ltcma.viz.theme import DARK_TEMPLATE, MACRO_ORDER, PALETTE_BY_MACRO


def _macro_of(category: str) -> str:
    for macro in MACRO_ORDER:
        if str(category).startswith(macro):
            return macro
    return "Other"


def order_categories(df_pct: pd.DataFrame) -> pd.DataFrame:
    """Rows grouped by macro class, then by decreasing average weight."""
    idx = {m: i for i, m in enumerate([*MACRO_ORDER, "Other"])}
    avg = df_pct.mean(axis=1)
    order = sorted(df_pct.index, key=lambda c: (idx[_macro_of(c)], -avg[c]))
    return df_pct.loc[order]


def color_map(categories) -> dict[str, str]:
    out, counters = {}, dict.fromkeys(PALETTE_BY_MACRO, 0)
    fallback = itertools.cycle(["#FF6B6B", "#EF9A9A", "#E57373"])
    for c in categories:
        m = _macro_of(c)
        if m in PALETTE_BY_MACRO:
            shades = PALETTE_BY_MACRO[m]
            out[c] = shades[counters[m] % len(shades)]
            counters[m] += 1
        else:
            out[c] = next(fallback)
    return out


def composition_table(weights_by_year: dict[int, pd.Series]) -> pd.DataFrame:
    """category x year, columns sum to 1."""
    df = pd.concat(weights_by_year, axis=1).fillna(0.0).sort_index(axis=1)
    return order_categories(df.div(df.sum(axis=0), axis=1))


def composition_over_time(weights_by_year: dict[int, pd.Series]) -> go.Figure:
    df = composition_table(weights_by_year)
    cmap = color_map(df.index)
    years = list(df.columns)
    fig = go.Figure()
    for cat in df.index:
        fig.add_trace(
            go.Scatter(
                x=years,
                y=df.loc[cat],
                name=str(cat),
                mode="lines",
                stackgroup="portfolio",
                groupnorm="percent",
                line=dict(width=0.5, color=cmap[cat]),
                fillcolor=cmap[cat],
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        template=DARK_TEMPLATE,
        title=dict(
            text=f"Portfolio Composition Over Time ({years[0]}–{years[-1]})",
            x=0.5,
            xanchor="center",
            font=dict(size=20, color="#f0f0f0"),
        ),
        xaxis=dict(title="Year", tickmode="array", tickvals=years, showgrid=False),
        yaxis=dict(title="Portfolio Weight (%)", ticksuffix="%", range=[0, 100], showgrid=True),
        legend=dict(
            title="Asset Class",
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            traceorder="normal",
            font=dict(size=10),
        ),
        hovermode=False,
        margin=dict(l=60, r=200, t=80, b=60),
    )
    return fig


def composition_by_year(weights_by_year: dict[int, pd.Series]) -> go.Figure:
    """Bar chart with a dropdown to pick the year."""
    df = composition_table(weights_by_year)
    cmap = color_map(df.index)
    years = list(df.columns)
    fig = go.Figure()
    for i, yr in enumerate(years):
        s = df[yr][df[yr] > 0]
        fig.add_trace(
            go.Bar(
                x=s.index,
                y=s.values,
                marker=dict(color=[cmap[c] for c in s.index]),
                hovertemplate="<b>%{x}</b><br>Weight: %{y:.1%}<extra></extra>",
                visible=(i == 0),
                name=str(yr),
            )
        )
    buttons = [
        dict(
            label=str(yr),
            method="update",
            args=[
                {"visible": [j == i for j in range(len(years))]},
                {"title.text": f"Portfolio Composition – {yr}"},
            ],
        )
        for i, yr in enumerate(years)
    ]
    fig.update_layout(
        template=DARK_TEMPLATE,
        title=dict(
            text=f"Portfolio Composition – {years[0]}",
            x=0.5,
            xanchor="center",
            font=dict(size=20, color="#f0f0f0"),
        ),
        xaxis=dict(title="Asset Class", tickangle=-45, showgrid=False),
        yaxis=dict(title="Portfolio Weight (%)", tickformat=".0%", range=[0, df.max().max() * 1.15]),
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                buttons=buttons,
                x=1.0,
                xanchor="right",
                y=1.18,
                yanchor="top",
                bgcolor="#2a2a2a",
                bordercolor="#555555",
                font=dict(color="#f0f0f0"),
            )
        ],
        margin=dict(l=60, r=60, t=120, b=120),
        showlegend=False,
    )
    return fig
