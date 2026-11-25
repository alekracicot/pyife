"""Bai's Z for the linear estimator. Bias corrections: test_linear_bias.py."""

from __future__ import annotations

import numpy as np
import pytest
from simulate import ife_panel

from pyife import LinearIFE
from pyife.linear.projection import project_out_factors


def _bai_z(x: np.ndarray, loadings: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Bai (2009) Z_i = M_F X_i - (1/N) Σ_k a_ik M_F X_k, for one regressor as (N, T)."""
    n_units = x.shape[0]
    m_f = np.eye(x.shape[1]) - factors @ np.linalg.pinv(factors)
    a = loadings @ np.linalg.inv(loadings.T @ loadings / n_units) @ loadings.T
    m_f_x = x @ m_f
    return m_f_x - a @ m_f_x / n_units


# ----------------------------------------------------------------------
# Z
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("unit", "time", "intercept"),
    [(False, False, False), (True, False, True), (True, True, True)],
)
def test_balanced_z_equals_bai(unit: bool, time: bool, intercept: bool) -> None:
    panel, _ = ife_panel(0, r=2)
    effects = {"unit": unit, "time": time, "intercept": intercept}
    model = LinearIFE(
        n_factors=2,
        intercept=intercept,
        additive_unit_fe=unit,
        additive_time_fe=time,
        cov_type=None,
    )
    fit = model.fit(panel)
    x = panel.X
    if intercept:
        x = np.asarray(panel.demean(x, unit=unit, time=time, intercept=True))
    z = project_out_factors(panel.X, panel, fit.loadings, fit.factors, **effects)
    expected = _bai_z(panel.to_dense(x)[:, :, 0], fit.loadings, fit.factors)
    np.testing.assert_allclose(panel.to_dense(z)[:, :, 0], expected, atol=1e-10)


def test_r0_two_way_z_is_the_within_transform() -> None:
    panel, _ = ife_panel(1)
    empty = (np.zeros((panel.n_units, 0)), np.zeros((panel.n_times, 0)))
    z = project_out_factors(panel.X, panel, *empty, unit=True, time=True, intercept=True)
    within = panel.demean(panel.X, unit=True, time=True, intercept=True)
    np.testing.assert_allclose(z, within, atol=1e-10)


def test_unbalanced_z_is_orthogonal_to_the_tangent_space() -> None:
    panel, _ = ife_panel(2, r=2, missing=0.3)
    effects = {"unit": True, "time": True, "intercept": True}
    model = LinearIFE(n_factors=2, additive_unit_fe=True, additive_time_fe=True, cov_type=None)
    fit = model.fit(panel)
    z = project_out_factors(panel.X, panel, fit.loadings, fit.factors, **effects)
    grid = panel.to_dense(z, fill=0.0)[:, :, 0]
    unit_basis = np.column_stack([fit.factors, np.ones(panel.n_times)])
    time_basis = np.column_stack([fit.loadings, np.ones(panel.n_units)])
    np.testing.assert_allclose(grid @ unit_basis, 0.0, atol=1e-8)  # each unit's path ⟂ F, 1
    np.testing.assert_allclose(grid.T @ time_basis, 0.0, atol=1e-8)  # each period ⟂ Λ, 1
    again = project_out_factors(z, panel, fit.loadings, fit.factors, **effects)
    np.testing.assert_allclose(again, z, atol=1e-8)
