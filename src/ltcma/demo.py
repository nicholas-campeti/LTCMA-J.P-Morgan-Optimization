"""A complete project with made-up numbers, to try the package without any licensed data.

The files have the same format as the real ones, so they also work as templates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.utils import column_index_from_string

ASSETS = {  # asset class -> (ticker, category)
    "Euro Government Bonds": ("VGEA", "Fixed Income - Government"),
    "Euro Inv Grade Corp Bonds": ("VECA", "Fixed Income - IG Corporate"),
    "U.S. Aggregate Bonds hedged": ("IUAE", "Fixed Income - Aggregate"),
    "European Large Cap": ("IMAE", "Equity - Europe"),
    "U.S. Large Cap hedged": ("IUSE", "Equity - US"),
    "Emerging Markets Equity": ("EMIM", "Equity - Emerging Markets"),
    "Global Core Infrastructure": ("DX2E", "Real Assets - Infrastructure"),
    "Global Infrastructure Equity": ("DX2E", "Real Assets - Infrastructure"),  # two classes, one ETF
    "Gold": ("EGLN", "Real Assets - Commodities"),
    "Chinese Domestic Equity": ("CNYE", "Equity - China"),  # listed later than the others
}
STRUCTURAL = ["Euro Cash", "Venture Capital"]
BENCHMARK = "IWDE"
BENCHMARK_MIX = {"European Large Cap": 0.3, "U.S. Large Cap hedged": 0.7}

# Made-up exposure to three common drivers: (growth, interest rates, emerging markets).
# Assets that share a driver move together; the rest of their risk is their own.
LOADINGS = {
    "Euro Government Bonds": (0.00, 0.85, 0.00),
    "Euro Inv Grade Corp Bonds": (0.40, 0.75, 0.00),
    "U.S. Aggregate Bonds hedged": (0.15, 0.85, 0.00),
    "European Large Cap": (0.88, 0.10, 0.00),
    "U.S. Large Cap hedged": (0.86, 0.10, 0.00),
    "Emerging Markets Equity": (0.75, 0.10, 0.50),
    "Global Core Infrastructure": (0.55, 0.30, 0.00),
    "Global Infrastructure Equity": (0.80, 0.25, 0.00),
    "Gold": (0.10, 0.30, 0.15),
    "Chinese Domestic Equity": (0.50, 0.00, 0.65),
    "Euro Cash": (0.00, 0.20, 0.00),
    "Venture Capital": (0.75, 0.00, 0.00),
}


def write_ltcma_xlsx(
    path: Path, names, mu, vol, corr, return_header="Arithmetic Return", first_row=3, start_col="H"
) -> None:
    """Names, returns, volatilities and the lower triangle of the correlation matrix."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Matrix"
    ws["B2"], ws["C2"], ws["D2"] = "Asset class", return_header, "Volatility"
    c0 = column_index_from_string(start_col)
    for i, name in enumerate(names):
        r = first_row + i
        ws.cell(row=2, column=c0 + i, value=name)
        ws.cell(row=r, column=2, value=name)
        ws.cell(row=r, column=3, value=float(mu[i]))
        ws.cell(row=r, column=4, value=float(vol[i]))
        for j in range(i + 1):
            ws.cell(row=r, column=c0 + j, value=round(float(corr[i, j]), 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_price_csv(path: Path, close: pd.Series) -> None:
    df = pd.DataFrame(
        {
            "datetime": close.index.strftime("%Y%m%d"),
            "close": close.to_numpy(),
            "return": close.pct_change().fillna(0.0).to_numpy(),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def build_demo_project(
    root: str | Path, reset: bool = False, n_points: int = 50, n_simulations: int = 100
) -> Path:
    """Write config and synthetic data for 2021-2022 under `root`; return the settings file.

    Files that already exist are kept, so they can be edited; `reset` restores the initial ones.
    """
    root = Path(root)

    def to_write(path: Path) -> bool:
        return reset or not path.exists()

    rng = np.random.default_rng(7)
    names = [*ASSETS, *STRUCTURAL]
    mu = np.r_[np.linspace(0.015, 0.075, len(ASSETS)), [0.01, 0.12]]
    vol = np.r_[np.linspace(0.04, 0.22, len(ASSETS)), [0.005, 0.30]]
    loadings = np.array([LOADINGS[name] for name in names])
    corr = loadings @ loadings.T
    np.fill_diagonal(corr, 1.0)
    for k, year in enumerate((2021, 2022)):
        path = root / "data/raw/ltcma" / f"{year}_matrix_correlation.xlsx"
        if to_write(path):
            write_ltcma_xlsx(path, names, mu + k * 0.002, vol, corr)

    dates = pd.bdate_range("2020-06-01", "2022-06-30")
    # Daily returns drawn from the same estimates written in the Excel files
    daily = pd.DataFrame(
        rng.multivariate_normal(mu / 252, corr * np.outer(vol, vol) / 252, size=len(dates)),
        index=dates,
        columns=names,
    )
    returns = {ticker: daily[asset] for asset, (ticker, _) in reversed(ASSETS.items())}
    returns[BENCHMARK] = sum(w * daily[asset] for asset, w in BENCHMARK_MIX.items())
    for t, r in sorted(returns.items()):
        close = 100 * (1 + r).cumprod()
        if t == "CNYE":
            close = close.loc["2021-03-01":]
        if t == BENCHMARK:  # a holiday of the benchmark's exchange only
            close = close.drop(pd.Timestamp("2021-05-03"))
        path = root / "data/raw/prices" / f"{t}_daily_ibkr.csv"
        if to_write(path):
            write_price_csv(path, close)

    rows = [
        {
            "asset class": asset,
            "category": category,
            "proxy": f"{ticker} (demo)",
            "ticker": ticker,
            "macro asset class": category.split(" - ")[0],
            "subcategory": category.split(" - ")[1],
            "currency": "EUR",
            "inception_date": "",
        }
        for asset, (ticker, category) in ASSETS.items()
    ]
    settings = {
        "years": [2021, 2022],
        "optimization": {"n_points": n_points, "n_simulations": n_simulations, "seed": 1},
        "rates": {"source": "ecb", "cache_max_age_days": 100000},  # always the made-up series below
        "metrics": {
            "benchmark_ticker": BENCHMARK,
            "start_date": "2020-12-01",
            "rolling_window_sharpe": 21,
            "rolling_window_beta": 21,
        },
    }
    universe = {"structural_exclusions": [{"reason": "demo", "assets": STRUCTURAL}]}
    config = root / "config"
    config.mkdir(parents=True, exist_ok=True)
    if to_write(config / "proxies.csv"):
        pd.DataFrame(rows).to_csv(config / "proxies.csv", index=False)
    for name, content in (("universe.yaml", universe), ("settings.yaml", settings)):
        if to_write(config / name):
            (config / name).write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")

    estr_dates = pd.bdate_range("2019-10-01", "2022-07-31", name="date")
    cache = root / "data/cache/estr_ecb.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if to_write(cache):
        pd.DataFrame({"estr": -0.0057}, index=estr_dates).to_parquet(cache)
    return config / "settings.yaml"
