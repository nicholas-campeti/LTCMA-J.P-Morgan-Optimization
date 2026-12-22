"""LTCMA Excel loader: names, mu, sigma, correlation -> covariance.

- the sheet is read once, cell by cell; every vector has the same rows.
  The last row is detected (first empty name) and cross-checked with the
  optional value in universe.yaml.
- units are checked (decimals vs percent).
- the header of the return column is logged and checked for "compound".
- the correlation matrix is repaired once if it is not PSD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string

from ltcma.config import LTCMAConfig

logger = logging.getLogger(__name__)

MAX_ASSETS = 300  # upper bound on the size of the correlation matrix


@dataclass(frozen=True)
class LTCMAData:
    year: int
    mu: pd.Series  # arithmetic expected return, decimals
    vol: pd.Series  # annualised volatility, decimals
    corr: pd.DataFrame  # PSD correlation matrix
    psd_correction: float = 0.0  # most negative eigenvalue repaired (0 = none)

    @property
    def assets(self) -> list[str]:
        return list(self.mu.index)

    @property
    def cov(self) -> pd.DataFrame:
        v = self.vol.to_numpy()
        return pd.DataFrame(np.outer(v, v) * self.corr.to_numpy(), index=self.assets, columns=self.assets)

    def subset(self, assets: list[str]) -> LTCMAData:
        missing = set(assets) - set(self.assets)
        if missing:
            raise KeyError(f"{self.year}: unknown asset classes {sorted(missing)}")
        return LTCMAData(
            self.year, self.mu[assets], self.vol[assets], self.corr.loc[assets, assets], self.psd_correction
        )


def nearest_psd_corr(R: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """Eigenvalue clipping + rescaling to unit diagonal.

    Returns (matrix, min_eigenvalue_before). The
    threshold is `eps`, not 0: a zero eigenvalue is also repaired, so
    the covariance is strictly positive definite and the QP is strictly convex.
    """
    R = (R + R.T) / 2
    vals, vecs = np.linalg.eigh(R)
    if vals.min() >= eps:
        return R, float(vals.min())
    R_psd = vecs @ np.diag(np.clip(vals, eps, None)) @ vecs.T
    d = np.sqrt(np.diag(R_psd))
    R_psd = R_psd / np.outer(d, d)
    np.fill_diagonal(R_psd, 1.0)
    return (R_psd + R_psd.T) / 2, float(vals.min())


def _to_float(x) -> float:
    if x is None or (isinstance(x, str) and not x.strip()):
        return np.nan
    if isinstance(x, str):
        x = x.strip().replace("%", "").replace(",", ".")
    return float(x)


def read_ltcma_sheet(path: str | Path, cfg: LTCMAConfig, expected_last_row: int | None = None):
    """Read names, returns, vols, header labels and the raw (lower-triangular) correlation."""
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[cfg.sheet]
        c_name = column_index_from_string(cfg.name_col)
        c_ret = column_index_from_string(cfg.return_col)
        c_vol = column_index_from_string(cfg.vol_col)
        c_corr = column_index_from_string(cfg.corr_start_col)
        # Stop at the first empty name and cap the columns: a sheet with formatting
        # down to row 1,048,576 or column XFD would otherwise be read entirely.
        rows = []
        for i, row in enumerate(
            ws.iter_rows(min_row=1, max_col=c_corr + MAX_ASSETS, values_only=True), start=1
        ):
            rows.append(row)
            name = row[c_name - 1] if len(row) >= c_name else None
            if i >= cfg.first_data_row and (name is None or not str(name).strip()):
                break
    finally:
        wb.close()

    def cell(r: int, c: int):  # 1-based Excel coordinates
        row = rows[r - 1] if r - 1 < len(rows) else ()
        return row[c - 1] if c - 1 < len(row) else None

    header_row = cfg.first_data_row - 1
    headers = {"return": cell(header_row, c_ret), "vol": cell(header_row, c_vol)}

    names: list[str] = []
    r = cfg.first_data_row
    while True:
        v = cell(r, c_name)
        if v is None or not str(v).strip():
            break
        names.append(str(v).strip())
        r += 1
    last_row = cfg.first_data_row + len(names) - 1
    if expected_last_row is not None and expected_last_row != last_row:
        raise ValueError(
            f"{Path(path).name}: last asset detected on row {last_row}, universe.yaml says "
            f"{expected_last_row}. Check the sheet (blank rows inside the table, or a new asset)."
        )
    n = len(names)
    if n == 0:
        raise ValueError(f"{Path(path).name}: no asset names in column {cfg.name_col}")
    rr = range(cfg.first_data_row, last_row + 1)
    mu = np.array([_to_float(cell(i, c_ret)) for i in rr])
    vol = np.array([_to_float(cell(i, c_vol)) for i in rr])
    corr = np.array([[_to_float(cell(i, c_corr + j)) for j in range(n)] for i in rr])
    return names, mu, vol, corr, headers


def _normalise_units(x: np.ndarray, what: str, year: int, limit: float) -> np.ndarray:
    """Values above `limit` can only be percentages; convert them and say so."""
    if np.nanmax(np.abs(x)) > limit:
        logger.warning("%d: %s look like percentages (max %.2f): dividing by 100", year, what, np.nanmax(x))
        x = x / 100.0
    return x


def validate_and_build(year: int, names, mu, vol, corr_raw, headers, psd_eps: float = 1e-8) -> LTCMAData:
    n = len(names)
    dup = pd.Index(names)[pd.Index(names).duplicated()].tolist()
    if dup:
        raise ValueError(f"{year}: duplicated asset names {dup}")
    if corr_raw.shape != (n, n):
        raise ValueError(f"{year}: correlation is {corr_raw.shape}, expected {(n, n)}")
    for label, v in (("returns", mu), ("volatilities", vol)):
        bad = [names[i] for i in np.flatnonzero(~np.isfinite(v))]
        if bad:
            raise ValueError(f"{year}: missing {label} for {bad}")

    mu = _normalise_units(mu, "returns", year, limit=1.0)
    vol = _normalise_units(vol, "volatilities", year, limit=1.0)
    if (vol <= 0).any():
        raise ValueError(
            f"{year}: non-positive volatility for {[names[i] for i in np.flatnonzero(vol <= 0)]}"
        )
    if not (-0.2 < mu.min() and mu.max() < 0.3 and vol.max() < 0.8):
        raise ValueError(
            f"{year}: implausible values (mu in [{mu.min():.3f}, {mu.max():.3f}], "
            f"max vol {vol.max():.3f}). Check units and columns."
        )

    # The sheet holds the lower triangle: mirror it.
    lower = np.tril(corr_raw)
    if not np.isfinite(lower[np.tril_indices(n)]).all():
        raise ValueError(f"{year}: empty cells in the lower triangle of the correlation matrix")
    corr = np.tril(corr_raw) + np.tril(corr_raw, -1).T
    corr = _normalise_units(corr, "correlations", year, limit=1.0 + 1e-9)
    if not np.allclose(np.diag(corr), 1.0, atol=1e-6):
        bad = [names[i] for i in np.flatnonzero(~np.isclose(np.diag(corr), 1.0, atol=1e-6))]
        raise ValueError(f"{year}: correlation diagonal != 1 for {bad} (misaligned columns?)")
    if np.abs(corr).max() > 1 + 1e-9:
        raise ValueError(f"{year}: correlations outside [-1, 1]")

    corr, min_eig = nearest_psd_corr(corr, eps=psd_eps)
    correction = 0.0
    if min_eig < psd_eps:
        correction = min_eig
        logger.warning(
            "%d: correlation matrix not positive definite (min eigenvalue %.2e): repaired", year, min_eig
        )

    ret_header = str(headers.get("return") or "")
    logger.info("%d: %d asset classes; return column header: %r", year, n, ret_header)
    if any(k in ret_header.lower() for k in ("compound", "geometric", "composto")):
        logger.warning(
            "%d: the return column looks COMPOUND (%r): mean-variance needs ARITHMETIC returns",
            year,
            ret_header,
        )

    return LTCMAData(
        year=year,
        mu=pd.Series(mu, index=names, name="mu"),
        vol=pd.Series(vol, index=names, name="vol"),
        corr=pd.DataFrame(corr, index=names, columns=names),
        psd_correction=correction,
    )


def ltcma_path(ltcma_dir: Path, year: int) -> Path:
    return Path(ltcma_dir) / f"{year}_matrix_correlation.xlsx"


def load_ltcma(
    year: int, ltcma_dir: Path, cfg: LTCMAConfig, expected_last_row: int | None = None
) -> LTCMAData:
    path = ltcma_path(ltcma_dir, year)
    if not path.exists():
        raise FileNotFoundError(path)
    names, mu, vol, corr, headers = read_ltcma_sheet(path, cfg, expected_last_row)
    return validate_and_build(year, names, mu, vol, corr, headers, cfg.psd_eps)
