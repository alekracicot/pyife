"""Alternating least squares for linear interactive fixed effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyife import PanelData
from pyife.estimators import LinearIFE
from pyife.estimators.ls import iterative_least_squares


def _panel_from_dense(
    outcome: np.ndarray,
    covariates: np.ndarray | None = None,
) -> PanelData:
    n_units, n_times = outcome.shape
    rows: list[dict[str, float]] = []
    for unit in range(n_units):
        for time in range(n_times):
            row = {"i": unit, "t": time, "y": float(outcome[unit, time])}
            if covariates is not None:
                for covariate in range(covariates.shape[-1]):
                    row[f"x{covariate + 1}"] = float(covariates[unit, time, covariate])
            rows.append(row)
    names = () if covariates is None else tuple(f"x{k + 1}" for k in range(covariates.shape[-1]))
    return PanelData.from_long(
        pd.DataFrame(rows),
        unit="i",
        time="t",
        outcome="y",
        covariates=names,
    )


def test_r0_matches_ols_and_reports_standard_errors() -> None:
    rng = np.random.default_rng(0)
    covariates = rng.normal(size=(6, 5, 2))
    beta = np.array([1.5, -0.25])
    outcome = np.einsum("ntk,k->nt", covariates, beta) + rng.normal(size=(6, 5))
    panel = _panel_from_dense(outcome, covariates)
    fit = iterative_least_squares(
        panel, n_factors=0, unit=False, time=False, intercept=False, tol=1e-10, max_iter=5
    )
    estimate, *_ = np.linalg.lstsq(panel.X, panel.y, rcond=None)
    residual = panel.y - panel.X @ estimate
    sigma2 = float(residual @ residual) / (panel.n_obs - beta.size)
    expected = sigma2 * np.linalg.inv(panel.X.T @ panel.X)
    np.testing.assert_allclose(fit.beta, estimate)
    assert fit.covariance is not None
    np.testing.assert_allclose(fit.covariance, expected)
    assert fit.n_iter == 0
    assert fit.converged
    assert fit.intercept is None
    assert fit.unit_fe is None and fit.time_fe is None
    text = LinearIFE(n_factors=0).fit(panel).summary()
    assert "std err" in text


def test_r0_two_way_recovers_additive_effects() -> None:
    rng = np.random.default_rng(1)
    n_units, n_times = 5, 7
    covariates = rng.normal(size=(n_units, n_times, 1))
    beta = np.array([2.0])
    alpha = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    gamma = np.linspace(-0.3, 0.3, n_times)
    gamma = gamma - gamma.mean()
    outcome = covariates[:, :, 0] * beta[0] + alpha[:, None] + gamma[None, :] + 0.4
    panel = _panel_from_dense(outcome, covariates)
    fit = iterative_least_squares(
        panel, n_factors=0, unit=True, time=True, intercept=True, tol=1e-12, max_iter=5
    )
    np.testing.assert_allclose(fit.beta, beta, atol=1e-8)
    assert fit.unit_fe is not None and fit.time_fe is not None
    np.testing.assert_allclose(fit.unit_fe, alpha, atol=1e-8)
    np.testing.assert_allclose(fit.time_fe, gamma, atol=1e-8)
    assert fit.intercept == pytest.approx(0.4, abs=1e-8)
    assert fit.unit_fe.sum() == pytest.approx(0.0)
    assert fit.time_fe.sum() == pytest.approx(0.0)


def test_factor_normalization_and_rank_one_fit() -> None:
    rng = np.random.default_rng(2)
    outcome = rng.normal(size=(8, 6))
    panel = _panel_from_dense(outcome)
    fit = iterative_least_squares(
        panel, n_factors=1, unit=False, time=False, intercept=False, tol=1e-10, max_iter=5
    )
    scale = fit.factors.T @ fit.factors / panel.n_times
    np.testing.assert_allclose(scale, np.eye(1), atol=1e-10)
    pivot = int(np.argmax(np.abs(fit.factors[:, 0])))
    assert fit.factors[pivot, 0] > 0

    left, singular, vt = np.linalg.svd(panel.to_dense_outcome(), full_matrices=False)
    rank_one = np.outer(left[:, 0] * singular[0], vt[0])
    np.testing.assert_allclose(fit.loadings @ fit.factors.T, rank_one, atol=1e-8)


def test_noiseless_interactive_effects_recover_beta() -> None:
    rng = np.random.default_rng(3)
    n_units, n_times, rank = 15, 12, 2
    beta = np.array([1.5, -0.75])
    loadings = rng.normal(size=(n_units, rank))
    loadings -= loadings.mean(axis=0)
    factors = rng.normal(size=(n_times, rank))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(n_units, n_times, beta.size))
    covariates = covariates + interactive[:, :, None]
    outcome = np.einsum("ntk,k->nt", covariates, beta) + interactive
    panel = _panel_from_dense(outcome, covariates)
    fit = LinearIFE(n_factors=rank, tol=1e-10, max_iter=200).fit(panel)
    np.testing.assert_allclose(fit.params, beta, atol=1e-6)
    assert fit.fit_meta["converged"]
    assert fit.factors.shape == (n_times, rank)
    assert fit.loadings.shape == (n_units, rank)
    gram = fit.factors.T @ fit.factors / n_times
    np.testing.assert_allclose(gram, np.eye(rank), atol=1e-8)
    off_diagonal = fit.loadings.T @ fit.loadings
    np.testing.assert_allclose(off_diagonal, np.diag(np.diag(off_diagonal)), atol=1e-6)


def _masked_panel(
    outcome: np.ndarray,
    covariates: np.ndarray,
    mask: np.ndarray,
) -> PanelData:
    rows = []
    for i, t in zip(*np.where(mask), strict=True):
        rows.append(
            {
                "i": int(i),
                "t": int(t),
                "y": float(outcome[i, t]),
                "x1": float(covariates[i, t, 0]),
            }
        )
    return PanelData.from_long(
        pd.DataFrame(rows),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1"],
    )


def test_unbalanced_noiseless_panel_recovers_beta() -> None:
    rng = np.random.default_rng(4)
    n_units, n_times, rank = 12, 10, 1
    beta = np.array([1.25])
    loadings = rng.normal(size=(n_units, rank))
    loadings -= loadings.mean(axis=0)
    factors = rng.normal(size=(n_times, rank))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(n_units, n_times, 1))
    outcome = covariates[:, :, 0] * beta[0] + interactive
    mask = rng.random((n_units, n_times)) > 0.25
    mask[np.arange(n_units), rng.integers(0, n_times, n_units)] = True
    mask[rng.integers(0, n_units, n_times), np.arange(n_times)] = True
    rows = []
    for unit, time in zip(*np.where(mask), strict=True):
        rows.append(
            {
                "i": int(unit),
                "t": int(time),
                "y": float(outcome[unit, time]),
                "x1": float(covariates[unit, time, 0]),
            }
        )
    panel = PanelData.from_long(
        pd.DataFrame(rows), unit="i", time="t", outcome="y", covariates=["x1"]
    )
    fit = LinearIFE(n_factors=rank, tol=1e-10, max_iter=300).fit(panel)
    np.testing.assert_allclose(fit.params, beta, atol=1e-5)
    assert fit.cov_params is not None
    assert np.all(np.isfinite(fit.cov_params))


def test_unbalanced_additive_effects_recover_beta() -> None:
    rng = np.random.default_rng(5)
    n_units, n_times, rank = 12, 10, 1
    beta = np.array([1.25])
    loadings = rng.normal(size=(n_units, rank))
    loadings -= loadings.mean(axis=0)
    factors = rng.normal(size=(n_times, rank))
    factors -= factors.mean(axis=0)
    interactive = loadings @ factors.T
    alpha = rng.normal(size=n_units)
    alpha -= alpha.mean()
    gamma = rng.normal(size=n_times)
    gamma -= gamma.mean()
    covariates = rng.normal(size=(n_units, n_times, 1)) + 0.5 * interactive[:, :, None]
    mask = rng.random((n_units, n_times)) > 0.25
    mask[np.arange(n_units), rng.integers(0, n_times, n_units)] = True
    mask[rng.integers(0, n_units, n_times), np.arange(n_times)] = True
    for unit, time, shift in (
        (True, False, alpha[:, None]),
        (True, True, alpha[:, None] + gamma[None, :]),
    ):
        outcome = covariates[:, :, 0] * beta[0] + interactive + shift
        panel = _masked_panel(outcome, covariates, mask)
        fit = LinearIFE(
            n_factors=rank,
            additive_unit_fe=unit,
            additive_time_fe=time,
            tol=1e-10,
            max_iter=400,
        ).fit(panel)
        np.testing.assert_allclose(fit.params, beta, atol=1e-5)
        assert fit.fit_meta["converged"]
        assert fit.fit_meta["ssr"] < 1e-8
        assert fit.cov_params is not None and np.all(np.isfinite(fit.cov_params))
        if unit:
            assert fit.unit_fe is not None
            assert fit.unit_fe.sum() == pytest.approx(0.0, abs=1e-8)
        if time:
            assert fit.time_fe is not None
            assert fit.time_fe.sum() == pytest.approx(0.0, abs=1e-8)


def _noiseless_with_level(rng: np.random.Generator, level: float) -> tuple[np.ndarray, ...]:
    n_units, n_times = 14, 11
    loadings = rng.normal(size=(n_units, 1))
    loadings -= loadings.mean(axis=0)
    factors = rng.normal(size=(n_times, 1))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(n_units, n_times, 1)) + interactive[:, :, None]
    outcome = level + 1.5 * covariates[:, :, 0] + interactive
    return outcome, covariates


@pytest.mark.parametrize("missing", [False, True])
def test_intercept_recovers_the_level(missing: bool) -> None:
    rng = np.random.default_rng(6)
    outcome, covariates = _noiseless_with_level(rng, level=2.5)
    mask = np.ones(outcome.shape, dtype=bool)
    if missing:
        mask = rng.random(outcome.shape) > 0.2
        mask[np.arange(outcome.shape[0]), rng.integers(0, outcome.shape[1], outcome.shape[0])] = (
            True
        )
        mask[rng.integers(0, outcome.shape[0], outcome.shape[1]), np.arange(outcome.shape[1])] = (
            True
        )
    panel = _masked_panel(outcome, covariates, mask)
    fit = LinearIFE(n_factors=1, tol=1e-10, max_iter=500).fit(panel)
    np.testing.assert_allclose(fit.params, [1.5], atol=1e-5)
    assert fit.intercept == pytest.approx(2.5, abs=1e-5)
    assert fit.unit_fe is None and fit.time_fe is None
    assert "Intercept:       2.5000" in fit.summary()


def test_intercept_off_reports_none() -> None:
    rng = np.random.default_rng(7)
    outcome, covariates = _noiseless_with_level(rng, level=0.0)
    panel = _panel_from_dense(outcome, covariates)
    fit = LinearIFE(n_factors=1, intercept=False, tol=1e-10).fit(panel)
    np.testing.assert_allclose(fit.params, [1.5], atol=1e-6)
    assert fit.intercept is None
    assert "Intercept:       none" in fit.summary()
