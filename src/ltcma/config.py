"""Typed configuration: <project>/config/settings.yaml + .env -> frozen dataclasses.

Every function of the package receives what it needs through these objects:
no module reads global variables.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import pandas as pd
import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class Paths:
    root: Path
    ltcma_dir: Path
    prices_dir: Path
    proxies: Path
    universe: Path
    cache_dir: Path
    outputs: Path


@dataclass(frozen=True)
class LTCMAConfig:
    sheet: str = "Matrix"
    first_data_row: int = 3
    name_col: str = "B"
    return_col: str = "C"
    vol_col: str = "D"
    corr_start_col: str = "H"
    psd_eps: float = 1e-8


@dataclass(frozen=True)
class OptimConfig:
    weight_min: float = 0.0
    weight_max: float = 0.5
    max_short: float = 0.0
    n_points: int = 50
    n_simulations: int = 1000
    tau: float = 1.0
    seed: int | None = 42
    solver: str = "CLARABEL"
    n_jobs: int = 1
    max_failure_rate: float = 0.01


@dataclass(frozen=True)
class RatesConfig:
    source: str = "ecb"
    fred_series: str = "ECBESTRVOLWGTTRMDMNRT"
    ecb_series: str = "EST/B.EU000A2X2A25.WT"
    cache_max_age_days: float = 1.0


@dataclass(frozen=True)
class RebalanceConfig:
    month: int = 12
    day: int = 1
    threshold: float = 0.03
    transaction_cost_bps: float = 0.0
    initial_capital: float = 100.0

    def decision_date(self, year: int) -> pd.Timestamp:
        """Single decision date for the year-`year` portfolio."""
        return pd.Timestamp(year=year - 1, month=self.month, day=self.day)


@dataclass(frozen=True)
class MetricsConfig:
    benchmark_ticker: str = "IWDE"
    start_date: str | None = None
    end_date: str | None = None
    s0: float = 100.0
    rolling_window_sharpe: int = 63
    rolling_window_beta: int = 63
    expanding_min_periods: int = 21


@dataclass(frozen=True)
class Config:
    paths: Paths
    years: tuple[int, ...]
    ltcma: LTCMAConfig = field(default_factory=LTCMAConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    rates: RatesConfig = field(default_factory=RatesConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    fred_api_key: str | None = field(default=None, repr=False)  # never printed

    def to_dict(self) -> dict[str, Any]:
        """Serializable view (without the API key) saved with every run."""
        d = asdict(self)
        d.pop("fred_api_key", None)
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        d["years"] = list(self.years)
        return d


LIMITS = {  # smallest accepted value
    "seed": 0,
    "tau": 0,
    "n_points": 2,
    "n_simulations": 1,
    "rolling_window_sharpe": 2,
    "rolling_window_beta": 2,
    "expanding_min_periods": 2,
}
EXPECTED = {int: "a whole number", float: "a number", str: "text"}


def _convert(value: Any, hint: Any, name: str) -> Any:
    """`value` as the type of its field; ValueError with a readable reason if it cannot be."""
    kinds = getattr(hint, "__args__", (hint,))  # `int | None` -> (int, NoneType)
    optional = type(None) in kinds
    kind = next(k for k in kinds if k is not type(None))
    if optional and (value is None or str(value).strip().lower() in ("none", "null", "")):
        return None
    try:
        if value is None or isinstance(value, (bool, list, dict)):
            raise ValueError
        out = kind(value)
        if kind is int and float(value) != out:  # 10.5 is not a whole number
            raise ValueError
        if kind is float and out != out:
            raise ValueError
        if name.endswith("_date"):
            pd.Timestamp(out)
    except (ValueError, OverflowError):
        expected = "a date like 2019-12-01" if name.endswith("_date") else EXPECTED[kind]
        raise ValueError(f"write {expected}{', or null' if optional else ''}") from None
    if name in LIMITS and out < LIMITS[name]:
        raise ValueError(f"the minimum is {LIMITS[name]}")
    return out


def _section(cls: type, raw: dict, section: str, path: Path) -> Any:
    """Build one dataclass from its section of settings.yaml, checking names and values."""
    values = raw.get(section) or {}
    if not isinstance(values, dict):
        raise ValueError(f"'{section}' in {path} must contain lines like 'name: value'")
    hints = get_type_hints(cls)
    out = {}
    for name, value in values.items():
        if name not in hints:
            raise ValueError(f"unknown setting '{section}.{name}' in {path}. Accepted: {', '.join(hints)}")
        try:
            out[name] = _convert(value, hints[name], name)
        except ValueError as e:
            raise ValueError(f"'{section}.{name}: {value}' is not valid in {path}: {e}") from None
    return cls(**out)


def load_config(
    path: str | Path = "real_data/config/settings.yaml", root: str | Path | None = None, **overrides: Any
) -> Config:
    """Load settings.yaml. `root` defaults to the parent of the config folder (real_data or demo).

    `overrides` replace whole sections, e.g. ``load_config(optim=OptimConfig(n_simulations=50))``.
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the command from the main folder of the project.")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{path} is not written correctly: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is empty or not written correctly")
    try:
        years = tuple(_convert(y, int, "years") for y in raw["years"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"'years' is not valid in {path}: write a list like [2021, 2022]") from None
    root = Path(root).resolve() if root is not None else path.parents[1]
    for folder in (root, root.parent):  # .env can stay in the main folder of the project
        load_dotenv(folder / ".env")

    p = raw.get("paths") or {}
    paths = Paths(
        root=root,
        ltcma_dir=root / p.get("ltcma_dir", "data/raw/ltcma"),
        prices_dir=root / p.get("prices_dir", "data/raw/prices"),
        proxies=root / p.get("proxies", "config/proxies.csv"),
        universe=root / p.get("universe", "config/universe.yaml"),
        cache_dir=root / p.get("cache_dir", "data/cache"),
        outputs=root / p.get("outputs", "outputs"),
    )

    cfg = Config(
        paths=paths,
        years=years,
        ltcma=_section(LTCMAConfig, raw, "ltcma", path),
        optim=_section(OptimConfig, raw, "optimization", path),
        rates=_section(RatesConfig, raw, "rates", path),
        rebalance=_section(RebalanceConfig, raw, "rebalance", path),
        metrics=_section(MetricsConfig, raw, "metrics", path),
        fred_api_key=os.environ.get("FRED_API_KEY") or None,
    )
    if overrides:
        from dataclasses import replace

        cfg = replace(cfg, **overrides)
    return cfg
