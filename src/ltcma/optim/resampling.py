"""Michaud-style resampled frontier with rank association.

mu_sim ~ N(mu, tau * Sigma)  (tau = 1: one year of volatility)
Each simulation yields exactly `n_points` efficient portfolios, so
port_id = k is the same frontier quantile in every simulation and every
port_id is averaged over the same simulations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs

from ltcma.config import OptimConfig
from ltcma.optim.frontier import FrontierSolver, SolveStats, portfolio_stats

logger = logging.getLogger(__name__)


@dataclass
class ResamplingResult:
    mu_sim: np.ndarray  # (n_sim, n)
    weights: pd.DataFrame  # long: sim_id, port_id, <assets>
    avg_weights: pd.DataFrame  # index port_id, columns assets
    frontier: pd.DataFrame  # resampled frontier: mu, std, sharpe (true mu, Sigma)
    cloud: pd.DataFrame  # sim_id, port_id, mu_obs, std_obs
    stats: SolveStats
    n_sims_used: int
    n_sims_failed: int

    @property
    def robust_port_id(self) -> int:
        return int(self.frontier["sharpe"].idxmax())

    @property
    def robust_point(self) -> pd.Series:
        return self.frontier.loc[self.robust_port_id]

    @property
    def robust_weights(self) -> pd.Series:
        return self.avg_weights.loc[self.robust_port_id].rename("weight")


def simulate_mu(mu: np.ndarray, sigma: np.ndarray, tau: float, n_sim: int, seed: int | None) -> np.ndarray:
    mu = np.asarray(mu, float)
    if tau < 0:
        raise ValueError("tau must be >= 0")
    if tau == 0:
        return np.tile(mu, (n_sim, 1))
    rng = np.random.default_rng(seed)
    # Cholesky fails loudly if Sigma is not PD
    return rng.multivariate_normal(mu, tau * np.asarray(sigma, float), size=n_sim, method="cholesky")


def _solve_chunk(sigma, optim: OptimConfig, mus: np.ndarray):
    fs = FrontierSolver(sigma, optim.weight_min, optim.weight_max, optim.max_short, optim.solver)
    total = SolveStats()
    out = []
    for m in mus:
        W, st = fs.solve(m, optim.n_points)
        total.add(st)
        out.append(W)
    return out, total


def resample(
    assets: list[str], mu: np.ndarray, sigma: np.ndarray, rf: float, optim: OptimConfig, label: str = ""
) -> ResamplingResult:
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    mu_sim = simulate_mu(mu, sigma, optim.tau, optim.n_simulations, optim.seed)

    n_jobs = effective_n_jobs(optim.n_jobs)
    if n_jobs == 1 or optim.n_simulations < 20:
        parts = [_solve_chunk(sigma, optim, mu_sim)]
    else:
        chunks = np.array_split(mu_sim, min(len(mu_sim), n_jobs * 4))
        parts = Parallel(n_jobs=n_jobs)(delayed(_solve_chunk)(sigma, optim, c) for c in chunks)

    results = [w for p in parts for w in p[0]]
    stats = SolveStats()
    for p in parts:
        stats.add(p[1])

    ok = [i for i, w in enumerate(results) if w is not None]
    n_failed = len(results) - len(ok)
    rate = n_failed / len(results)
    msg = (
        f"{label} resampling: {len(ok)}/{len(results)} simulations used, QP statuses {stats.statuses}, "
        f"inaccurate accepted {stats.inaccurate_accepted}"
    )
    if n_failed or stats.inaccurate_accepted:
        logger.warning(msg)
    else:
        logger.info(msg)
    if rate > optim.max_failure_rate:
        raise RuntimeError(f"{label}: {rate:.1%} of the simulations failed (> {optim.max_failure_rate:.1%})")

    W_all = np.stack([results[i] for i in ok])  # (S, P, n)
    S, P, n = W_all.shape
    sim_ids = np.repeat(np.array(ok) + 1, P)
    port_ids = np.tile(np.arange(1, P + 1), S)
    flat = W_all.reshape(S * P, n)
    weights = pd.DataFrame(flat, columns=assets)
    weights.insert(0, "port_id", port_ids)
    weights.insert(0, "sim_id", sim_ids)

    cloud = pd.DataFrame(
        {
            "sim_id": sim_ids,
            "port_id": port_ids,
            "mu_obs": flat @ mu,
            "std_obs": np.sqrt(np.einsum("ij,jk,ik->i", flat, sigma, flat)),
        }
    )

    avg = W_all.mean(axis=0)
    avg_weights = pd.DataFrame(avg, columns=assets, index=pd.RangeIndex(1, P + 1, name="port_id"))
    frontier = portfolio_stats(avg, mu, sigma, rf)

    return ResamplingResult(mu_sim, weights, avg_weights, frontier, cloud, stats, len(ok), n_failed)
