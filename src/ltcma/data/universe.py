"""Investable universe per year.

An LTCMA asset class enters the optimisation of year T unless
  1. it is a structural exclusion (universe.yaml, any year), or
  2. its ETF proxy has no price at the decision date (1 Dec T-1): computed
     from `inception_date` in proxies.csv or, if empty, the first IBKR price.
Every other asset class MUST have a proxy, otherwise the run stops.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UniverseSpec:
    structural: dict[str, str]  # asset class -> reason
    excel_last_row: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class YearUniverse:
    year: int
    decision_date: pd.Timestamp
    included: list[str]
    structural: list[str]
    unavailable: dict[str, pd.Timestamp]  # asset class -> date the proxy becomes available


def load_universe(path: str | Path) -> UniverseSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    structural: dict[str, str] = {}
    for group in raw.get("structural_exclusions", []):
        for a in group["assets"]:
            if a in structural:
                raise ValueError(f"{path}: '{a}' listed twice in structural_exclusions")
            structural[a] = group["reason"]
    return UniverseSpec(
        structural=structural,
        excel_last_row={int(k): int(v) for k, v in (raw.get("excel_last_row") or {}).items()},
    )


def proxy_availability(proxies: pd.DataFrame, first_price: pd.Series) -> pd.Series:
    """asset class -> first date the proxy is tradable (inception_date overrides the CSV)."""
    out = {}
    for _, row in proxies.iterrows():
        inc = row.get("inception_date")
        if isinstance(inc, str) and inc.strip():
            out[row["asset class"]] = pd.Timestamp(inc)
        elif isinstance(inc, pd.Timestamp) and not pd.isna(inc):
            out[row["asset class"]] = inc
        else:
            d = first_price.get(row["ticker"])
            out[row["asset class"]] = pd.NaT if d is None else pd.Timestamp(d)
    return pd.Series(out, dtype="datetime64[ns]")


def select_universe(
    year: int,
    ltcma_assets: list[str],
    spec: UniverseSpec,
    proxies: pd.DataFrame,
    availability: pd.Series,
    decision_date: pd.Timestamp,
) -> YearUniverse:
    with_proxy = set(proxies["asset class"])
    structural = [a for a in ltcma_assets if a in spec.structural]
    candidates = [a for a in ltcma_assets if a not in spec.structural]

    no_proxy = [a for a in candidates if a not in with_proxy]
    if no_proxy:
        raise ValueError(
            f"{year}: asset classes neither structurally excluded nor in proxies.csv: {no_proxy}. "
            f"Add a proxy or a structural exclusion with its reason."
        )
    unavailable = {}
    for a in candidates:
        d = availability.get(a, pd.NaT)
        if pd.isna(d) or d > decision_date:
            unavailable[a] = d
    included = [a for a in candidates if a not in unavailable]
    if not included:
        raise ValueError(f"{year}: empty investable universe")

    logger.info(
        "%d: %d asset classes in, %d structural exclusions, %d without proxy at %s: %s",
        year,
        len(included),
        len(structural),
        len(unavailable),
        decision_date.date(),
        sorted(unavailable),
    )
    return YearUniverse(year, decision_date, included, structural, unavailable)
