"""€STR: download (FRED or ECB) with a local parquet cache.

- `rf_daily_series` gives the daily accrual aligned to the backtest dates.
- `rf_as_of` gives the point rate at the decision date.
- the series is downloaded at most once per `cache_max_age_days`.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ltcma.config import RatesConfig

logger = logging.getLogger(__name__)

ECB_URL = "https://data-api.ecb.europa.eu/service/data/{series}?format=csvdata&startPeriod=2019-10-01"


def _fetch_fred(series_id: str, api_key: str | None) -> pd.Series:
    if not api_key:
        raise RuntimeError(
            "rates.source is 'fred' but FRED_API_KEY is not set (.env). "
            "Set it, or use rates.source: ecb (no key needed)."
        )
    from fredapi import Fred

    s = Fred(api_key=api_key).get_series(series_id)
    s.index = pd.to_datetime(s.index)
    return s.dropna() / 100.0


def parse_ecb_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    s = pd.Series(
        pd.to_numeric(df["OBS_VALUE"], errors="coerce").to_numpy(), index=pd.to_datetime(df["TIME_PERIOD"])
    )
    return s.dropna().sort_index() / 100.0


def _fetch_ecb(series_key: str) -> pd.Series:
    import requests

    r = requests.get(ECB_URL.format(series=series_key), timeout=60)
    r.raise_for_status()
    return parse_ecb_csv(r.text)


def get_estr(
    cfg: RatesConfig, cache_dir: Path, api_key: str | None = None, refresh: bool = False
) -> pd.Series:
    """Daily €STR in decimals (annual, ACT/360), indexed by date."""
    cache = Path(cache_dir) / f"estr_{cfg.source}.parquet"
    if cache.exists() and not refresh:
        age_days = (time.time() - cache.stat().st_mtime) / 86400
        if age_days <= cfg.cache_max_age_days:
            s = pd.read_parquet(cache)["estr"]
            logger.info(
                "€STR from cache %s (%.1f days old, last obs %s)", cache, age_days, s.index[-1].date()
            )
            return s
    try:
        s = _fetch_fred(cfg.fred_series, api_key) if cfg.source == "fred" else _fetch_ecb(cfg.ecb_series)
    except Exception:
        if cache.exists():
            logger.warning("€STR download failed: using the stale cache %s", cache, exc_info=True)
            return pd.read_parquet(cache)["estr"]
        raise
    s = s.sort_index().rename("estr")
    s.index.name = "date"
    cache.parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(cache)
    logger.info("€STR downloaded from %s: %s -> %s", cfg.source, s.index[0].date(), s.index[-1].date())
    return s


def rf_as_of(estr: pd.Series, date: pd.Timestamp) -> float:
    """Last observation on or before `date` (use the decision date)."""
    sub = estr.loc[: pd.Timestamp(date)]
    if sub.empty:
        raise ValueError(
            f"No €STR observation on or before {pd.Timestamp(date).date()} (series starts Oct 2019)"
        )
    return float(sub.iloc[-1])


def rf_daily_series(estr: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return on each backtest date.

    Return of day t = rate fixed on the previous date x calendar days / 360,
    so Monday accrues 3 days. The first date of the window gets 0, like the
    first portfolio return.
    """
    dates = pd.DatetimeIndex(dates)
    if pd.Timestamp(dates[0]) < estr.index[0]:
        raise ValueError(f"€STR starts {estr.index[0].date()}, after the first date {dates[0].date()}")
    rate = estr.reindex(estr.index.union(dates)).ffill().reindex(dates)
    days = np.diff(dates.values).astype("timedelta64[D]").astype(float)
    rf = np.concatenate([[0.0], rate.to_numpy()[:-1] * days / 360.0])
    return pd.Series(rf, index=dates, name="rf_daily")
