"""Dark theme and colours shared by every chart."""

import plotly.graph_objects as go

COLOR_PRIMARY = "#4FC3F7"
COLOR_SECONDARY = "#FF6B6B"
COLOR_REF = "#888888"
COLOR_REF_LIGHT = "#aaaaaa"

DARK_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="#1e1e1e",
        plot_bgcolor="#1e1e1e",
        font=dict(color="#f0f0f0", family="Arial"),
        xaxis=dict(gridcolor="#333333", zerolinecolor="#555555"),
        yaxis=dict(gridcolor="#333333", zerolinecolor="#555555"),
        legend=dict(font=dict(color="#f0f0f0")),
    )
)

MACRO_ORDER = ["Fixed Income", "Equity", "Real Assets", "Alternatives", "Cash"]

PALETTE_BY_MACRO = {
    "Fixed Income": ["#4FC3F7", "#29B6F6", "#039BE5", "#0288D1", "#81D4FA", "#B3E5FC", "#03A9F4"],
    "Equity": ["#81C784", "#66BB6A", "#4CAF50", "#43A047", "#A5D6A7", "#C8E6C9", "#2E7D32"],
    "Real Assets": ["#FFB74D", "#FFA726", "#FF9800", "#FFCC80"],
    "Alternatives": ["#BA68C8", "#AB47BC", "#9C27B0", "#CE93D8"],
}
