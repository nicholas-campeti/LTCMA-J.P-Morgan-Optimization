"""Static HTML KPI cards (rendered in Jupyter, printed elsewhere)."""

from __future__ import annotations

try:
    from IPython.display import HTML, display

    _IN_NOTEBOOK = True
except ImportError:  # pragma: no cover
    _IN_NOTEBOOK = False


def kpi_card(label: str, value: str, color: str, sub: str | None = None) -> str:
    sub_html = f'<div style="font-size:0.68rem;color:#888888;margin-top:4px;">{sub}</div>' if sub else ""
    return f"""
    <div style="background:#1e1e1e;border:1px solid #333333;border-radius:10px;
                padding:14px 8px;text-align:center;">
        <div style="font-size:0.72rem;color:#aaaaaa;text-transform:uppercase;letter-spacing:0.04em;">{label}</div>
        <div style="font-size:1.3rem;font-weight:bold;margin-top:6px;color:{color};">{value}</div>
        {sub_html}
    </div>"""


def kpi_section_html(section_title: str, cards_html: list[str]) -> str:
    return f"""
    <div style="background:#121212;padding:16px;border-radius:12px;margin-bottom:6px;">
      <div style="font-size:0.95rem;color:#f0f0f0;font-weight:600;margin-bottom:10px;">{section_title}</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(160px,1fr));gap:12px;">
        {"".join(cards_html)}
      </div>
    </div>"""


def render_kpi_section(section_title: str, cards_html: list[str]) -> None:
    html = kpi_section_html(section_title, cards_html)
    if _IN_NOTEBOOK:
        display(HTML(html))
    else:
        print(f"--- {section_title} ---")


def render_chart_section(section_title: str, fig) -> None:
    header = f"""
    <div style="background:#121212;padding:16px 16px 4px 16px;border-radius:12px 12px 0 0;">
      <div style="font-size:0.95rem;color:#f0f0f0;font-weight:600;">{section_title}</div>
    </div>"""
    if _IN_NOTEBOOK:
        display(HTML(header))
    else:
        print(f"--- {section_title} ---")
    fig.show()
