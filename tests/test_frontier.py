import cvxpy as cp
import numpy as np
import pytest

from ltcma.optim.frontier import FrontierSolver, efficient_frontier


def test_frontier_properties(toy):
    assets, mu, _, _, sigma = toy
    f = efficient_frontier(assets, mu, sigma, rf=0.01, lb=0.0, ub=0.5, max_short=0.0, n_points=25)
    W = f.weights.to_numpy()
    assert W.shape == (25, len(assets))  # exactly n_points
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-8)
    assert W.min() >= -1e-9 and W.max() <= 0.5 + 1e-9
    assert np.all(np.diff(f.points["mu"]) > 0)
    assert np.all(np.diff(f.points["std"]) >= -1e-9)
    assert f.stats.failed == 0


def test_first_point_is_min_variance_and_last_is_max_return(toy):
    assets, mu, _, _, sigma = toy
    fs = FrontierSolver(sigma, 0.0, 0.5)
    W, _ = fs.solve(mu, 10)
    w = cp.Variable(len(mu))
    cons = [cp.sum(w) == 1, w >= 0, w <= 0.5]
    cp.Problem(cp.Minimize(cp.quad_form(w, sigma)), cons).solve(solver=cp.CLARABEL)
    np.testing.assert_allclose(W[0], w.value, atol=1e-6)
    lp = cp.Problem(cp.Maximize(mu @ w), cons)
    lp.solve(solver=cp.CLARABEL)
    assert mu @ W[-1] == pytest.approx(lp.value, abs=1e-8)


def test_bounded_short_uses_lp(toy):
    assets, mu, _, _, sigma = toy
    f = efficient_frontier(assets, mu, sigma, 0.0, lb=-0.2, ub=0.6, max_short=0.3, n_points=8)
    W = f.weights.to_numpy()
    assert np.maximum(-W, 0).sum(axis=1).max() <= 0.3 + 1e-6
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-8)


def test_single_admissible_asset_is_a_point():
    f = efficient_frontier(["x"], np.array([0.05]), np.array([[0.04]]), 0.0, 0.0, 1.0, 0.0, n_points=5)
    np.testing.assert_allclose(f.weights["x"], 1.0, atol=1e-8)
    assert np.ptp(f.points["mu"]) < 1e-10


def test_infeasible_bounds(toy):
    _, _, _, _, sigma = toy
    with pytest.raises(ValueError, match="Infeasible bounds"):
        FrontierSolver(sigma, 0.0, 0.1)  # 8 assets x 10% < 100%
