"""Asset-class allocation -> ETF proxies.

- weights are cleaned and checked with a numerical tolerance, then normalised.
- an asset class without proxy is an error.
- weights are aggregated by ticker (two asset classes can share an ETF).
- listing currency must be EUR.
- every asset class has a category.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED = ["asset class", "category", "proxy", "ticker"]
OPTIONAL = ["macro asset class", "subcategory", "currency", "inception_date"]


def load_proxies(path: str | Path, base_currency: str = "EUR") -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = ""
    df = df.apply(lambda s: s.str.strip())
    df["ticker"] = df["ticker"].str.upper()

    dup = df.loc[df["asset class"].duplicated(), "asset class"].tolist()
    if dup:
        raise ValueError(f"{path}: asset classes listed twice: {dup}")
    for col in REQUIRED:
        empty = df.loc[df[col] == "", "asset class"].tolist()
        if empty:
            raise ValueError(f"{path}: empty '{col}' for {empty}")

    cur = df["currency"].str.upper()
    if (cur == "").any():
        logger.warning(
            "proxies.csv: listing currency missing for %s: the backtest assumes %s prices",
            df.loc[cur == "", "ticker"].tolist(),
            base_currency,
        )
    wrong = df.loc[(cur != "") & (cur != base_currency.upper()), ["ticker", "currency"]]
    if not wrong.empty:
        raise ValueError(
            f"Proxies not quoted in {base_currency}: {wrong.to_dict('records')}. "
            "Use the EUR listing or add FX conversion."
        )
    return df.sort_values("asset class").reset_index(drop=True)


def clean_weights(
    w: pd.Series, lb: float, ub: float, sum_tol: float = 1e-4, zero_tol: float = 1e-6
) -> pd.Series:
    """Remove solver noise and normalise; anything beyond noise is an error."""
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError("Non-finite weights")
    w = w.where(w.abs() > zero_tol, 0.0)
    if (w < lb - 1e-5).any() or (w > ub + 1e-5).any():
        raise ValueError(f"Weights outside [{lb}, {ub}]: {w[(w < lb - 1e-5) | (w > ub + 1e-5)].to_dict()}")
    total = w.sum()
    if abs(total - 1.0) > sum_tol:
        raise ValueError(f"Weights sum to {total:.6f}: more than numerical noise")
    return w / total


def map_to_proxies(allocation: pd.Series, proxies: pd.DataFrame) -> pd.DataFrame:
    """One row per asset class with its proxy and weight. Weights must sum to 1."""
    missing = sorted(set(allocation.index) - set(proxies["asset class"]))
    if missing:
        raise ValueError(f"Asset classes without proxy: {missing}")
    out = (
        proxies.set_index("asset class")
        .loc[list(allocation.index), ["proxy", "ticker", "macro asset class", "subcategory", "category"]]
        .assign(weight=allocation.to_numpy())
        .rename_axis("asset class")
        .reset_index()
    )
    if not np.isclose(out["weight"].sum(), 1.0, atol=1e-9):
        raise ValueError(f"Proxy weights sum to {out['weight'].sum():.10f}")
    return out.sort_values("weight", ascending=False).reset_index(drop=True)


def ticker_weights(proxy_allocation: pd.DataFrame) -> pd.Series:
    """{ticker: weight} for the backtest, summing asset classes that share an ETF."""
    w = proxy_allocation.groupby("ticker")["weight"].sum()
    return w[w > 0].sort_values(ascending=False)


def weights_by_category(proxy_allocation: pd.DataFrame) -> pd.Series:
    if (proxy_allocation["category"] == "").any() or proxy_allocation["category"].isna().any():
        raise ValueError("Asset classes without category")
    return proxy_allocation.groupby("category")["weight"].sum().sort_values(ascending=False)
