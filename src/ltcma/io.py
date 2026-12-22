"""Run persistence: one folder per run, parquet + json, plus the backtest as CSV."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import yaml

if TYPE_CHECKING:
    from ltcma.analytics.metrics import MetricsResult
    from ltcma.backtest.engine import BacktestResult
    from ltcma.config import Config
    from ltcma.pipeline import YearResult

logger = logging.getLogger(__name__)


def _json_default(o):
    if isinstance(o, pd.Timestamp):
        return None if pd.isna(o) else o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _freeze() -> str:
    try:
        return subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60
        ).stdout
    except Exception:  # pragma: no cover
        from importlib.metadata import distributions

        return "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()))


def export_backtest_csv(series: pd.DataFrame, path: Path) -> None:
    """Same format as the price files: datetime (YYYYMMDD), close, return."""
    out = series.reset_index()
    out["datetime"] = out["datetime"].dt.strftime("%Y%m%d")
    out[["datetime", "close", "return"]].to_csv(path, index=False)


def save_run(
    cfg: Config,
    results: dict[int, YearResult],
    bt: BacktestResult | None = None,
    metrics: MetricsResult | None = None,
    out_dir: Path | None = None,
) -> Path:
    out = Path(out_dir or cfg.paths.outputs / datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    (out / "environment.txt").write_text(_freeze(), encoding="utf-8")

    alloc, frontiers, avg_w, cloud, info = [], [], [], [], {}
    for y, r in results.items():
        alloc.append(r.proxy_allocation.assign(year=y))
        frontiers.append(r.frontier.points.reset_index().assign(year=y, kind="deterministic"))
        frontiers.append(r.resampling.frontier.reset_index().assign(year=y, kind="resampled"))
        avg_w.append(
            r.resampling.avg_weights.reset_index()
            .melt(id_vars="port_id", var_name="asset class", value_name="weight")
            .assign(year=y)
        )
        cloud.append(r.resampling.cloud.assign(year=y))
        info[y] = {
            "decision_date": r.universe.decision_date,
            "rf": r.rf,
            "included": r.universe.included,
            "structural_exclusions": r.universe.structural,
            "unavailable_proxy": {k: v for k, v in r.universe.unavailable.items()},
            "psd_min_eigenvalue_repaired": r.data.psd_correction,
            "robust_port_id": r.resampling.robust_port_id,
            "sims_used": r.resampling.n_sims_used,
            "sims_failed": r.resampling.n_sims_failed,
            "qp_statuses": r.resampling.stats.statuses,
            "inaccurate_accepted": r.resampling.stats.inaccurate_accepted,
        }
    pd.concat(alloc, ignore_index=True).to_parquet(out / "allocations.parquet")
    pd.concat(frontiers, ignore_index=True).to_parquet(out / "frontiers.parquet")
    pd.concat(avg_w, ignore_index=True).to_parquet(out / "avg_weights.parquet")
    pd.concat(cloud, ignore_index=True).to_parquet(out / "cloud.parquet")
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=_json_default), encoding="utf-8")

    if bt is not None:
        bt.series.to_parquet(out / "backtest.parquet")
        bt.events.to_parquet(out / "rebalance_events.parquet")
        export_backtest_csv(bt.series, out / "portfolio_backtest.csv")
    if metrics is not None:
        m = {
            "portfolio": vars(metrics.portfolio),
            "benchmark": vars(metrics.benchmark),
            "capm": {k: v for k, v in vars(metrics.capm).items() if not isinstance(v, pd.Series)},
        }
        (out / "metrics.json").write_text(json.dumps(m, indent=2, default=_json_default), encoding="utf-8")
        metrics.returns.to_parquet(out / "metrics_returns.parquet")
    logger.info("Run saved in %s", out)
    return out


@dataclass
class RunData:
    path: Path
    config: dict
    allocations: pd.DataFrame
    frontiers: pd.DataFrame
    avg_weights: pd.DataFrame
    cloud: pd.DataFrame
    info: dict
    backtest: pd.DataFrame | None
    events: pd.DataFrame | None
    metrics: dict | None
    returns: pd.DataFrame | None  # portfolio, benchmark, rf_daily on the metric dates

    def category_weights(self) -> dict[int, pd.Series]:
        g = self.allocations.groupby(["year", "category"])["weight"].sum()
        return {int(y): g.loc[y].sort_values(ascending=False) for y in g.index.get_level_values(0).unique()}

    def ticker_weights(self) -> pd.DataFrame:
        return self.allocations.pivot_table(
            index="ticker", columns="year", values="weight", aggfunc="sum", fill_value=0.0
        )


def load_run(path: str | Path) -> RunData:
    p = Path(path)

    def opt(name):
        f = p / name
        return pd.read_parquet(f) if f.exists() else None

    return RunData(
        path=p,
        config=yaml.safe_load((p / "config_used.yaml").read_text(encoding="utf-8")),
        allocations=pd.read_parquet(p / "allocations.parquet"),
        frontiers=pd.read_parquet(p / "frontiers.parquet"),
        avg_weights=pd.read_parquet(p / "avg_weights.parquet"),
        cloud=pd.read_parquet(p / "cloud.parquet"),
        info=json.loads((p / "run_info.json").read_text(encoding="utf-8")),
        backtest=opt("backtest.parquet"),
        events=opt("rebalance_events.parquet"),
        metrics=json.loads((p / "metrics.json").read_text()) if (p / "metrics.json").exists() else None,
        returns=opt("metrics_returns.parquet"),
    )
