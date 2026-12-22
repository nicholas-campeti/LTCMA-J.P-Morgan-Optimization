"""Backtest: annual rebalance to the year-T weights on 1 Dec T-1 (or the next
trading day) + threshold rebalance when any weight drifts more than `threshold`.

Rules:
- positions are marked to market at today's prices BEFORE the annual
  rebalance.
- explicit `cash` in the state: value can never disappear.
- a positive target weight without a price stops the run.
- if a held series ends (stale CSV) the backtest is truncated with a
  warning instead of using a frozen price.
- transaction_cost_bps is applied to turnover (0 by default = no effect).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ltcma.config import RebalanceConfig

logger = logging.getLogger(__name__)

MAX_REBALANCE_DELAY = pd.Timedelta(days=7)


@dataclass
class PortfolioState:
    units: dict[str, float] = field(default_factory=dict)
    cash: float = 0.0
    target_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class BacktestResult:
    series: pd.DataFrame  # index datetime; columns close, return
    events: pd.DataFrame  # date, kind, year, turnover, cost
    truncated_at: pd.Timestamp | None = None


def get_rebalance_date(dates: pd.DatetimeIndex, target: pd.Timestamp) -> pd.Timestamp | None:
    valid = dates[dates >= target]
    if len(valid) == 0:
        return None
    if valid[0] - target > MAX_REBALANCE_DELAY:
        raise ValueError(
            f"First price after the decision date {target.date()} is {valid[0].date()}: "
            "the price panel starts too late for this year"
        )
    return valid[0]


def assert_prices_available(targets: dict[str, float], prices: pd.Series, date: pd.Timestamp) -> None:
    missing = [t for t, w in targets.items() if w > 0 and pd.isna(prices.get(t, np.nan))]
    if missing:
        raise ValueError(f"{date.date()}: no price for {missing} with weight > 0")


def mark_to_market(state: PortfolioState, prices: pd.Series) -> float:
    return state.cash + sum(q * prices[t] for t, q in state.units.items() if q != 0)


def current_weights(state: PortfolioState, prices: pd.Series, value: float) -> dict[str, float]:
    return {t: q * prices[t] / value for t, q in state.units.items() if q != 0}


def needs_threshold_rebalance(current: dict[str, float], target: dict[str, float], threshold: float) -> bool:
    tickers = set(current) | set(target)
    return any(abs(current.get(t, 0.0) - target.get(t, 0.0)) > threshold for t in tickers)


def rebalance(
    state: PortfolioState, value: float, targets: dict[str, float], prices: pd.Series, cost_bps: float = 0.0
) -> tuple[PortfolioState, float, float]:
    """Return (new state, turnover, cost). Cost = turnover x bps, paid from the portfolio."""
    held = {t: q * prices[t] for t, q in state.units.items() if q != 0}
    wanted = {t: w * value for t, w in targets.items()}
    turnover = sum(abs(wanted.get(t, 0.0) - held.get(t, 0.0)) for t in set(held) | set(wanted))
    cost = turnover * cost_bps / 1e4
    net = value - cost
    units = {t: net * w / prices[t] for t, w in targets.items() if w > 0}
    invested = sum(u * prices[t] for t, u in units.items())
    return PortfolioState(units=units, cash=net - invested, target_weights=dict(targets)), turnover, cost


def run_backtest(
    price_panel: pd.DataFrame, targets_by_year: dict[int, pd.Series], cfg: RebalanceConfig
) -> BacktestResult:
    """targets_by_year: {year: Series ticker -> weight (sum 1)}."""
    for y, w in targets_by_year.items():
        if not np.isclose(w.sum(), 1.0, atol=1e-9):
            raise ValueError(f"{y}: target weights sum to {w.sum():.10f}")
        unknown = set(w.index) - set(price_panel.columns)
        if unknown:
            raise ValueError(f"{y}: tickers not in the price panel: {sorted(unknown)}")

    dates = price_panel.index
    reb_dates = {}
    for y in sorted(targets_by_year):
        d = get_rebalance_date(dates, cfg.decision_date(y))
        if d is None:
            logger.info(
                "%d: decision date %s after the last price: not backtested", y, cfg.decision_date(y).date()
            )
        else:
            reb_dates[d] = y
    if not reb_dates:
        raise ValueError("No annual rebalance date inside the price panel")
    start = min(reb_dates)
    last_valid = price_panel.apply(pd.Series.last_valid_index)

    state = PortfolioState(cash=cfg.initial_capital)
    value = prev = cfg.initial_capital
    rows, events = [], []
    truncated = None

    for d in dates[dates >= start]:
        prices = price_panel.loc[d]

        missing = [t for t, q in state.units.items() if q != 0 and pd.isna(prices[t])]
        if missing:
            if all(d > last_valid[t] for t in missing):
                truncated = d
                logger.warning(
                    "Price history of %s ends at %s: backtest truncated there",
                    missing,
                    min(last_valid[t] for t in missing).date(),
                )
                break
            raise ValueError(f"{d.date()}: no price for held tickers {missing}")

        # 1. mark-to-market of the existing positions at today's prices
        value = mark_to_market(state, prices)

        # 2. annual rebalance, 3. otherwise threshold rebalance
        kind = None
        if d in reb_dates:
            year = reb_dates[d]
            targets = targets_by_year[year].to_dict()
            kind = "annual"
        elif state.target_weights and needs_threshold_rebalance(
            current_weights(state, prices, value), state.target_weights, cfg.threshold
        ):
            year, targets, kind = None, state.target_weights, "threshold"
        if kind:
            assert_prices_available(targets, prices, d)
            state, turnover, cost = rebalance(state, value, targets, prices, cfg.transaction_cost_bps)
            value -= cost
            events.append(
                {"date": d, "kind": kind, "year": year, "turnover": turnover / (value + cost), "cost": cost}
            )

        rows.append((d, value, value / prev - 1.0))
        prev = value

    series = pd.DataFrame(rows, columns=["datetime", "close", "return"]).set_index("datetime")
    series.iloc[0, series.columns.get_loc("return")] = 0.0
    ev = pd.DataFrame(events, columns=["date", "kind", "year", "turnover", "cost"])
    logger.info(
        "Backtest %s -> %s: %d annual and %d threshold rebalances",
        series.index[0].date(),
        series.index[-1].date(),
        (ev["kind"] == "annual").sum(),
        (ev["kind"] == "threshold").sum(),
    )
    return BacktestResult(series, ev, truncated)
