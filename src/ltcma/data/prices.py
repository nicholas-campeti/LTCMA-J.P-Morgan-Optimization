"""IBKR daily CSVs ({TICKER}_daily_ibkr.csv: datetime YYYYMMDD, close, return)."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SUFFIX = "_daily_ibkr.csv"


def ticker_csv_path(prices_dir: Path, ticker: str) -> Path:
    return Path(prices_dir) / f"{ticker}{SUFFIX}"


def load_price_series(path: str | Path) -> pd.DataFrame:
    """One CSV -> DataFrame(close, return) indexed by date, sorted, no duplicates, no NaN."""
    df = pd.read_csv(path, dtype={"datetime": str})
    missing = {"datetime", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df["datetime"] = pd.to_datetime(df["datetime"].str.strip(), format="%Y%m%d")
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if "return" not in df.columns:
        df["return"] = df["close"].pct_change()
    return df[["close", "return"]].dropna(subset=["close"])


def check_price_files(prices_dir: Path, tickers: Iterable[str]) -> None:
    """Every ticker that can receive a weight has a CSV."""
    missing = sorted(t for t in set(tickers) if not ticker_csv_path(prices_dir, t).exists())
    if missing:
        raise FileNotFoundError(
            f"No price CSV in {prices_dir} for tickers {missing} (expected names like {missing[0]}{SUFFIX})"
        )


def load_price_panel(prices_dir: Path, tickers: Iterable[str]) -> pd.DataFrame:
    """Close prices of the requested tickers on the union of their dates.

    Only the tickers that are needed are loaded. Holidays are forward-filled ONLY between two valid prices
    (`limit_area='inside'`): before listing and after the last available close
    the price stays NaN, so a stale CSV is never frozen silently.
    """
    tickers = sorted(set(tickers))
    check_price_files(prices_dir, tickers)
    closes = {t: load_price_series(ticker_csv_path(prices_dir, t))["close"] for t in tickers}
    panel = pd.DataFrame(closes).sort_index()
    panel = panel.ffill(limit_area="inside")
    last = panel.apply(pd.Series.last_valid_index)
    stale = last[last < last.max() - pd.Timedelta(days=5)]
    if not stale.empty:
        logger.warning(
            "Price series ending more than 5 days before the others: %s",
            {k: str(v.date()) for k, v in stale.items()},
        )
    return panel


def first_valid_dates(panel: pd.DataFrame) -> pd.Series:
    return panel.apply(pd.Series.first_valid_index)
