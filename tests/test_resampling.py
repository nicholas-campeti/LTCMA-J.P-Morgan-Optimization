from dataclasses import replace

import numpy as np

from ltcma.config import OptimConfig
from ltcma.optim.frontier import efficient_frontier
from ltcma.optim.resampling import resample

OPT = OptimConfig(weight_min=0.0, weight_max=0.5, n_points=15, n_simulations=60, tau=1.0, seed=3, n_jobs=1)


def test_same_number_of_sims_per_port_id(toy):
    assets, mu, _, _, sigma = toy
    rs = resample(assets, mu, sigma, 0.01, OPT)
    counts = rs.weights.groupby("port_id").size()
    assert len(counts) == OPT.n_points
    assert counts.nunique() == 1 and counts.iloc[0] == rs.n_sims_used == OPT.n_simulations
    np.testing.assert_allclose(rs.avg_weights.sum(axis=1), 1.0, atol=1e-8)
    assert abs(rs.robust_weights.sum() - 1) < 1e-8


def test_seed_reproducible(toy):
    assets, mu, _, _, sigma = toy
    a = resample(assets, mu, sigma, 0.01, OPT)
    b = resample(assets, mu, sigma, 0.01, OPT)
    np.testing.assert_array_equal(a.avg_weights.to_numpy(), b.avg_weights.to_numpy())


def test_parallel_equals_serial(toy):
    assets, mu, _, _, sigma = toy
    a = resample(assets, mu, sigma, 0.01, OPT)
    b = resample(assets, mu, sigma, 0.01, replace(OPT, n_jobs=2))
    # same draws; differences are only solver tolerance (re-used vs fresh solver objects)
    np.testing.assert_allclose(a.avg_weights.to_numpy(), b.avg_weights.to_numpy(), atol=1e-5)


def test_tau_zero_gives_deterministic_frontier(toy):
    assets, mu, _, _, sigma = toy
    rs = resample(assets, mu, sigma, 0.01, replace(OPT, tau=0.0, n_simulations=5))
    f = efficient_frontier(assets, mu, sigma, 0.01, 0.0, 0.5, 0.0, OPT.n_points)
    np.testing.assert_allclose(rs.avg_weights.to_numpy(), f.weights.to_numpy(), atol=1e-7)


def test_smaller_tau_moves_towards_deterministic(toy):
    assets, mu, _, _, sigma = toy
    f = efficient_frontier(assets, mu, sigma, 0.01, 0.0, 0.5, 0.0, OPT.n_points)
    dist = {
        t: np.abs(
            resample(assets, mu, sigma, 0.01, replace(OPT, tau=t)).avg_weights.to_numpy()
            - f.weights.to_numpy()
        ).sum()
        for t in (1.0, 0.01)
    }
    assert dist[0.01] < dist[1.0]
