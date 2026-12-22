"""Long-only (or bounded-short) mean-variance efficient frontier.

How it works:
- the target grid spans the FEASIBLE efficient segment
  [return of the min-variance portfolio, max attainable return], so every
  call returns exactly `n_points` efficient portfolios and point k always
  means the same quantile of the frontier (rank association).
- Speed: the problem is compiled once with cvxpy Parameters (mu, target) and
  re-solved; the min-variance portfolio does not depend on mu, so it is
  solved once for all simulations; the max return of the long-only case is
  computed in closed form (greedy fill), without an LP.
- Numerics: `mu @ w >= target` instead of `==` (same solution on the
  efficient segment, but always feasible up to the upper end); no
  `psd_wrap` (Sigma is repaired at load time); every status other than
  OPTIMAL is counted, and OPTIMAL_INACCURATE is accepted only if the
  constraints hold within 1e-6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEAS_TOL = 1e-6


@dataclass
class SolveStats:
    solved: int = 0
    inaccurate_accepted: int = 0
    failed: int = 0
    statuses: dict[str, int] = field(default_factory=dict)

    def add(self, other: SolveStats) -> None:
        self.solved += other.solved
        self.inaccurate_accepted += other.inaccurate_accepted
        self.failed += other.failed
        for k, v in other.statuses.items():
            self.statuses[k] = self.statuses.get(k, 0) + v


class FrontierSolver:
    """Efficient frontiers for one covariance matrix and many expected-return vectors."""

    def __init__(
        self, sigma: np.ndarray, lb: float, ub: float, max_short: float = 0.0, solver: str = "CLARABEL"
    ):
        sigma = np.asarray(sigma, dtype=float)
        n = sigma.shape[0]
        if n * lb > 1 + 1e-12 or n * ub < 1 - 1e-12:
            raise ValueError(f"Infeasible bounds: {n} assets with weights in [{lb}, {ub}] cannot sum to 1")
        self.n, self.lb, self.ub, self.max_short = n, lb, ub, abs(max_short)
        self.solver = solver
        self.long_only = lb >= 0

        self._w = cp.Variable(n)
        cons = [cp.sum(self._w) == 1, self._w >= lb, self._w <= ub]
        if not self.long_only:
            cons.append(cp.sum(cp.neg(self._w)) <= self.max_short)
        self._cons = cons
        risk = cp.quad_form(self._w, sigma)  # Sigma is PD: no psd_wrap needed
        self._mu = cp.Parameter(n)
        self._target = cp.Parameter()
        self._qp = cp.Problem(cp.Minimize(risk), [*cons, self._mu @ self._w >= self._target])
        self._lp = None if self.long_only else cp.Problem(cp.Maximize(self._mu @ self._w), cons)

        minvar = cp.Problem(cp.Minimize(risk), cons)
        minvar.solve(solver=solver)
        if minvar.status != cp.OPTIMAL:
            raise RuntimeError(f"Minimum-variance problem not solved: {minvar.status}")
        self.w_minvar = self._clean(self._w.value)

    # ------------------------------------------------------------------ helpers
    def _clean(self, w: np.ndarray) -> np.ndarray:
        w = np.where(np.abs(w) < 1e-10, 0.0, w)
        return np.clip(w, self.lb, self.ub)

    def _feasible(self, w: np.ndarray, mu: np.ndarray, target: float) -> bool:
        ok = (
            abs(w.sum() - 1) < FEAS_TOL
            and w.min() > self.lb - FEAS_TOL
            and w.max() < self.ub + FEAS_TOL
            and mu @ w > target - FEAS_TOL
        )
        if not self.long_only:
            ok = ok and np.maximum(-w, 0).sum() < self.max_short + FEAS_TOL
        return bool(ok)

    def max_return_portfolio(self, mu: np.ndarray) -> np.ndarray:
        """Highest-return feasible portfolio (greedy for long-only, LP otherwise)."""
        if self.long_only:
            w = np.full(self.n, self.lb)
            room = 1.0 - w.sum()
            for i in np.argsort(-mu, kind="stable"):
                add = min(self.ub - self.lb, room)
                w[i] += add
                room -= add
                if room <= 1e-15:
                    break
            return w
        self._mu.value = mu
        self._lp.solve(solver=self.solver)
        if self._lp.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Max-return LP not solved: {self._lp.status}")
        return self._w.value.copy()

    # ------------------------------------------------------------------ main
    def solve(self, mu: np.ndarray, n_points: int) -> tuple[np.ndarray | None, SolveStats]:
        """Return (n_points x n weights, stats); weights is None if any point failed."""
        mu = np.asarray(mu, dtype=float).ravel()
        stats = SolveStats()
        lo = float(mu @ self.w_minvar)
        hi = float(mu @ self.max_return_portfolio(mu))
        W = np.empty((n_points, self.n))
        W[0] = self.w_minvar
        if hi - lo <= 1e-12:  # degenerate: the frontier is a single point
            W[:] = self.w_minvar
            return W, stats
        self._mu.value = mu
        failed = False
        for k, t in enumerate(np.linspace(lo, hi, n_points)[1:], start=1):
            self._target.value = t
            try:
                self._qp.solve(solver=self.solver)
                status = self._qp.status
            except cp.error.SolverError:
                status = "solver_error"
            stats.statuses[status] = stats.statuses.get(status, 0) + 1
            w = self._w.value
            if status == cp.OPTIMAL:
                stats.solved += 1
            elif status == cp.OPTIMAL_INACCURATE and w is not None and self._feasible(w, mu, t):
                stats.inaccurate_accepted += 1
            else:
                stats.failed += 1
                failed = True
                continue
            W[k] = self._clean(w)
        return (None if failed else W), stats


@dataclass
class Frontier:
    points: pd.DataFrame  # columns: mu, std, sharpe (index = port_id 1..n_points)
    weights: pd.DataFrame  # index = port_id, columns = assets
    stats: SolveStats

    @property
    def min_variance(self) -> pd.Series:
        return self.points.iloc[0]

    @property
    def tangency(self) -> pd.Series:
        return self.points.loc[self.points["sharpe"].idxmax()]


def portfolio_stats(W: np.ndarray, mu: np.ndarray, sigma: np.ndarray, rf: float) -> pd.DataFrame:
    m = W @ mu
    s = np.sqrt(np.einsum("ij,jk,ik->i", W, sigma, W))
    return pd.DataFrame(
        {"mu": m, "std": s, "sharpe": (m - rf) / s}, index=pd.RangeIndex(1, len(W) + 1, name="port_id")
    )


def efficient_frontier(
    assets: list[str],
    mu: np.ndarray,
    sigma: np.ndarray,
    rf: float,
    lb: float,
    ub: float,
    max_short: float,
    n_points: int,
    solver: str = "CLARABEL",
    frontier_solver: FrontierSolver | None = None,
) -> Frontier:
    fs = frontier_solver or FrontierSolver(sigma, lb, ub, max_short, solver)
    W, stats = fs.solve(np.asarray(mu, float), n_points)
    if W is None:
        raise RuntimeError(f"Deterministic frontier: {stats.failed} points not solved {stats.statuses}")
    points = portfolio_stats(W, np.asarray(mu, float), np.asarray(sigma, float), rf)
    weights = pd.DataFrame(W, index=points.index, columns=list(assets))
    return Frontier(points, weights, stats)
