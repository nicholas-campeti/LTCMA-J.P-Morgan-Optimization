"""Toy data: a small (mu, Sigma) universe and the demo project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ltcma.demo import build_demo_project


def make_universe(n: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    mu = np.linspace(0.02, 0.08, n)
    vol = np.linspace(0.04, 0.20, n)
    A = rng.normal(size=(n, n))
    C = np.corrcoef(A @ A.T + n * np.eye(n))
    C = 0.3 + 0.7 * C
    np.fill_diagonal(C, 1.0)
    sigma = np.diag(vol) @ C @ np.diag(vol)
    return [f"A{i}" for i in range(n)], mu, vol, C, sigma


@pytest.fixture
def toy():
    return make_universe()


@pytest.fixture
def fake_project(tmp_path: Path) -> Path:
    return build_demo_project(tmp_path / "proj", n_points=12, n_simulations=40).parents[1]
