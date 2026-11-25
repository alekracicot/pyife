"""Tests for factor diagnostics: standard errors, varimax, observed-factor R²."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from simulate import ife_panel, panel_from_grid

from pyife import LinearIFE
from pyife.exceptions import ConvergenceWarning
from pyife.factors import factor_standard_errors, observed_factor_r2, varimax


@pytest.fixture(scope="module")
def fit():
    panel, _ = ife_panel(0, n=20, t=15, r=2, missing=0.2)
    return LinearIFE(n_factors=2).fit(panel)


def _loop_standard_errors(fit) -> tuple[np.ndarray, np.ndarray]:
    """Bai (2003) variances written cell by cell, as a reference."""
    panel = fit.panel
    lam, f, e = fit.loadings, fit.factors, fit.resid
    lam_inv = np.linalg.inv(lam.T @ lam / panel.n_units)
    f_inv = np.linalg.inv(f.T @ f / panel.n_times)
    factor_se = np.zeros_like(f)
    for t in range(panel.n_times):
        rows = np.flatnonzero(panel.time_codes == t)
        gamma = sum(
            np.outer(lam[panel.unit_codes[k]], lam[panel.unit_codes[k]]) * e[k] ** 2 for k in rows
        )
        gamma = gamma / rows.size
        factor_se[t] = np.sqrt(np.diag(lam_inv @ gamma @ lam_inv) / rows.size)
    loading_se = np.zeros_like(lam)
    for i in range(panel.n_units):
        rows = np.flatnonzero(panel.unit_codes == i)
        phi = sum(
            np.outer(f[panel.time_codes[k]], f[panel.time_codes[k]]) * e[k] ** 2 for k in rows
        )
        phi = phi / rows.size
        loading_se[i] = np.sqrt(np.diag(f_inv @ phi @ f_inv) / rows.size)
    return factor_se, loading_se


def test_standard_errors_shape_labels_and_sign(fit) -> None:
    factor_se, loading_se = factor_standard_errors(fit)
    pd.testing.assert_index_equal(factor_se.index, fit.factors_frame().index)
    pd.testing.assert_index_equal(factor_se.columns, fit.factors_frame().columns)
    pd.testing.assert_index_equal(loading_se.index, fit.loadings_frame().index)
    pd.testing.assert_index_equal(loading_se.columns, fit.loadings_frame().columns)
    assert (factor_se.to_numpy() > 0).all()
    assert (loading_se.to_numpy() > 0).all()


def test_standard_errors_match_cell_loop_on_unbalanced_panel(fit) -> None:
    assert fit.panel.n_obs < fit.panel.n_units * fit.panel.n_times
    factor_se, loading_se = factor_standard_errors(fit)
    expected_factor, expected_loading = _loop_standard_errors(fit)
    np.testing.assert_allclose(factor_se.to_numpy(), expected_factor)
    np.testing.assert_allclose(loading_se.to_numpy(), expected_loading)


def test_standard_errors_match_monte_carlo_spread() -> None:
    # Fixed λ and f, fresh noise each draw; compare the reported se of f̂_t
    # and λ̂_i with their spread over draws, after aligning the sign.
    rng = np.random.default_rng(0)
    n = t = 60
    lam = rng.normal(size=(n, 1)) + 1.0
    f = rng.normal(size=(t, 1))
    f /= np.sqrt((f**2).mean())
    factors, loadings, factor_se, loading_se = [], [], [], []
    for _ in range(50):
        x = rng.normal(size=(n, t, 1))
        y = x[..., 0] + lam @ f.T + rng.normal(size=(n, t))
        fit = LinearIFE(n_factors=1, intercept=False).fit(panel_from_grid(y, x))
        sign = np.sign(fit.factors[:, 0] @ f[:, 0])
        factors.append(sign * fit.factors[:, 0])
        loadings.append(sign * fit.loadings[:, 0])
        se_f, se_l = factor_standard_errors(fit)
        factor_se.append(se_f["f1"].to_numpy())
        loading_se.append(se_l["f1"].to_numpy())
    factor_ratio = np.mean(factor_se, axis=0) / np.std(factors, axis=0)
    loading_ratio = np.mean(loading_se, axis=0) / np.std(loadings, axis=0)
    assert factor_ratio.mean() == pytest.approx(1.0, abs=0.15)
    assert loading_ratio.mean() == pytest.approx(1.0, abs=0.15)
    assert np.all(np.abs(factor_ratio - 1) < 0.5)


def test_standard_errors_need_factors() -> None:
    panel, _ = ife_panel(1)
    with pytest.raises(ValueError, match="no factors"):
        factor_standard_errors(LinearIFE(n_factors=0).fit(panel))


def test_varimax_is_an_orthogonal_rotation(fit) -> None:
    loadings, factors = varimax(fit)
    pd.testing.assert_index_equal(loadings.index, fit.loadings_frame().index)
    pd.testing.assert_index_equal(factors.columns, fit.factors_frame().columns)
    np.testing.assert_allclose(loadings @ factors.T, fit.loadings @ fit.factors.T, atol=1e-10)
    rotation = np.linalg.lstsq(fit.loadings, loadings.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(factors.T @ factors / fit.panel.n_times, np.eye(2), atol=1e-10)


def test_varimax_raises_the_criterion(fit) -> None:
    def criterion(values: np.ndarray) -> float:
        return float(np.var(values**2, axis=0).sum())

    loadings, _ = varimax(fit)
    assert criterion(loadings.to_numpy()) >= criterion(fit.loadings) - 1e-12


def test_varimax_recovers_simple_structure() -> None:
    # Each unit loads on one factor; a 30 degree turn hides that.
    simple = np.kron(np.eye(2), np.ones((5, 1))) * np.linspace(1, 2, 10)[:, None]
    angle = np.pi / 6
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    panel, _ = ife_panel(2, n=10, t=8, r=2)
    fit = LinearIFE(n_factors=2).fit(panel)
    fit.loadings = simple @ turn
    loadings, _ = varimax(fit)
    # The stop rule is on the criterion, which is flat at the optimum, so
    # the angle is accurate to about sqrt(tol).
    small = np.sort(np.abs(loadings.to_numpy()), axis=1)[:, 0]
    np.testing.assert_allclose(small, 0.0, atol=1e-3)


def test_varimax_one_factor_passthrough() -> None:
    panel, _ = ife_panel(3)
    fit = LinearIFE(n_factors=1).fit(panel)
    loadings, factors = varimax(fit)
    pd.testing.assert_frame_equal(loadings, fit.loadings_frame())
    pd.testing.assert_frame_equal(factors, fit.factors_frame())


def test_varimax_warns_without_convergence(fit) -> None:
    with pytest.warns(ConvergenceWarning, match="varimax"):
        varimax(fit, max_iter=1)


def test_observed_factor_r2_known_answers(fit) -> None:
    rng = np.random.default_rng(4)
    frame = fit.factors_frame()
    series = pd.DataFrame(
        {
            "mix": 2.0 + frame["f1"] - 0.5 * frame["f2"] + 1e-4 * rng.normal(size=len(frame)),
            "noise": rng.normal(size=len(frame)),
        },
        index=frame.index,
    )
    out = observed_factor_r2(fit, series)
    assert out.observed["mix"] == pytest.approx(1.0, abs=1e-6)
    assert out.observed["noise"] < 0.5
    assert list(out.factors.index) == ["f1", "f2"]
    assert (out.factors > 0).all()
    pd.testing.assert_index_equal(out.periods, frame.index)


def test_observed_factor_r2_aligns_period_subset(fit) -> None:
    frame = fit.factors_frame()
    subset = frame.index[[9, 2, 5, 0, 7, 11, 3]]
    series = pd.DataFrame({"f2_copy": frame.loc[subset, "f2"].to_numpy()}, index=subset)
    out = observed_factor_r2(fit, series)
    assert out.observed["f2_copy"] == pytest.approx(1.0)
    assert out.factors["f2"] == pytest.approx(1.0)
    assert list(out.periods) == sorted(subset)


def test_observed_factor_r2_is_rotation_invariant(fit) -> None:
    rng = np.random.default_rng(5)
    series = pd.DataFrame({"z": rng.normal(size=fit.panel.n_times)}, index=fit.panel.times)
    _, rotated = varimax(fit)
    fit_rotated = dataclasses.replace(fit, factors=rotated.to_numpy())
    before = observed_factor_r2(fit, series).observed["z"]
    assert observed_factor_r2(fit_rotated, series).observed["z"] == pytest.approx(before)


def test_observed_factor_r2_without_overlap_raises(fit) -> None:
    series = pd.DataFrame({"z": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    with pytest.raises(ValueError, match="no complete rows"):
        observed_factor_r2(fit, series)
