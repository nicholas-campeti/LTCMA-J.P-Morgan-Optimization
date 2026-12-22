import logging

import numpy as np
import pytest

from ltcma.config import LTCMAConfig
from ltcma.data.ltcma_loader import load_ltcma, nearest_psd_corr, validate_and_build
from ltcma.demo import write_ltcma_xlsx
from tests.conftest import make_universe


def _write(tmp_path, year=2024, **kw):
    names, mu, vol, C, _ = make_universe(6)
    write_ltcma_xlsx(
        tmp_path / f"{year}_matrix_correlation.xlsx",
        names,
        kw.pop("mu", mu),
        kw.pop("vol", vol),
        kw.pop("corr", C),
        **kw,
    )
    return names, mu, vol, C


def test_shapes_units_and_psd(tmp_path):
    names, mu, vol, _ = _write(tmp_path)
    d = load_ltcma(2024, tmp_path, LTCMAConfig(), expected_last_row=8)
    assert d.assets == names
    assert len(d.mu) == len(d.vol) == d.corr.shape[0] == d.corr.shape[1] == len(names)
    np.testing.assert_allclose(d.mu.to_numpy(), mu)
    assert 0 < d.mu.max() < 0.3 and 0 < d.vol.max() < 0.6
    cov = d.cov.to_numpy()
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    np.testing.assert_allclose(np.diag(cov), d.vol.to_numpy() ** 2)


def test_last_row_mismatch_is_an_error(tmp_path):
    _write(tmp_path)
    with pytest.raises(ValueError, match="last asset detected on row 8"):
        load_ltcma(2024, tmp_path, LTCMAConfig(), expected_last_row=9)


def test_percent_units_are_converted(tmp_path, caplog):
    names, mu, vol, C, _ = make_universe(6)
    _write(tmp_path, mu=mu * 100, vol=vol * 100)
    with caplog.at_level(logging.WARNING):
        d = load_ltcma(2024, tmp_path, LTCMAConfig())
    np.testing.assert_allclose(d.mu.to_numpy(), mu)
    assert "percentages" in caplog.text


def test_compound_header_warns(tmp_path, caplog):
    _write(tmp_path, return_header="Compound Return 2024")
    with caplog.at_level(logging.WARNING):
        load_ltcma(2024, tmp_path, LTCMAConfig())
    assert "COMPOUND" in caplog.text


def test_non_psd_correlation_is_repaired(caplog):
    R = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(R).min() < 0
    with caplog.at_level(logging.WARNING):
        d = validate_and_build(
            2024, ["a", "b", "c"], np.array([0.03, 0.05, 0.07]), np.array([0.1, 0.15, 0.2]), np.tril(R), {}
        )
    assert np.linalg.eigvalsh(d.corr.to_numpy()).min() > 0
    np.testing.assert_allclose(np.diag(d.corr.to_numpy()), 1.0)
    assert d.psd_correction < 0 and "not positive definite" in caplog.text


def test_misaligned_diagonal_is_an_error():
    R = np.eye(3)
    R[1, 1] = 0.4
    with pytest.raises(ValueError, match="diagonal"):
        validate_and_build(
            2024, ["a", "b", "c"], np.array([0.03, 0.05, 0.07]), np.array([0.1, 0.15, 0.2]), R, {}
        )


def test_nearest_psd_keeps_pd_matrix():
    _, _, _, C, _ = make_universe(5)
    R, _ = nearest_psd_corr(C)
    np.testing.assert_allclose(R, C)
