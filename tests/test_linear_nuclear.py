"""Nuclear norm regression and the nuclear start of LinearIFE."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from simulate import ife_panel, with_weights

from pyife import LinearIFE
from pyife.linear.solver import (
    Sample,
    _marchenko_pastur_median,
    iterative_least_squares,
    nuclear_norm_regression,
    nuclear_threshold,
    soft_thresholded,
)

EFFECTS = [
    {"unit": False, "time": False, "intercept": False},
    {"unit": False, "time": False, "intercept": True},
    {"unit": True, "time": False, "intercept": True},
    {"unit": True, "time": True, "intercept": True},
]


def _sample(missing: float, seed: int = 3) -> Sample:
    panel, _ = ife_panel(seed, n=40, t=30, r=2, beta=(1.0, -0.5), missing=missing)
    return Sample(panel.y, panel.X, panel.cells, panel.shape)


def _assert_prox(gap: np.ndarray, gamma: np.ndarray, threshold: float, rtol: float) -> None:
    """``Γ`` is the prox of ``Γ + gap``: ``||gap||₂ ≤ τ`` and ``<gap, Γ> = τ||Γ||_*``."""
    nuclear = np.linalg.svd(gamma, compute_uv=False).sum()
    assert np.linalg.norm(gap, 2) <= threshold * (1 + rtol)
    assert np.sum(gap * gamma) == pytest.approx(threshold * nuclear, rel=rtol)


def test_soft_threshold_step_meets_the_prox_conditions() -> None:
    """``Γ`` minimizes ``½||W - Γ||² + τ||Γ||_*``.

    So ``||W - Γ||₂ ≤ τ`` and ``<W - Γ, Γ> = τ||Γ||_*``.
    """
    rng = np.random.default_rng(1)
    grid = rng.normal(size=(30, 20)) + 3 * rng.normal(size=(30, 2)) @ rng.normal(size=(2, 20))
    threshold = 8.0
    factors, loadings, singular_values = soft_thresholded(threshold)(grid, None)
    gamma = loadings @ factors.T
    assert factors.shape[1] == np.count_nonzero(singular_values > threshold)
    np.testing.assert_allclose(singular_values, np.linalg.svd(grid, compute_uv=False))
    _assert_prox(grid - gamma, gamma, threshold, rtol=1e-10)
    np.testing.assert_allclose(factors.T @ factors / 20, np.eye(factors.shape[1]), atol=1e-10)


@pytest.mark.parametrize("missing", [0.0, 0.3])
@pytest.mark.parametrize("effects", EFFECTS)
def test_huge_penalty_gives_least_squares_without_factors(missing: float, effects: dict) -> None:
    sample = _sample(missing)
    fit = nuclear_norm_regression(sample, threshold=1e8, **effects, tol=1e-12, max_iter=100)
    ols = iterative_least_squares(sample, n_factors=0, **effects, tol=1e-12, max_iter=100)
    assert fit.factors.shape[1] == 0
    np.testing.assert_allclose(fit.beta, ols.beta, atol=1e-10)


@pytest.mark.parametrize("missing", [0.0, 0.3])
@pytest.mark.parametrize("effects", EFFECTS)
def test_nuclear_fit_meets_its_optimality_conditions(missing: float, effects: dict) -> None:
    """At the minimum the residual is orthogonal to ``X`` and the additive effects,
    and ``Γ`` is the prox of residual plus ``Γ`` on the observed cells."""
    sample = _sample(missing)
    threshold = 0.5 * nuclear_threshold(sample, **effects)  # low enough that Γ is not zero
    fit = nuclear_norm_regression(
        sample, threshold=threshold, **effects, tol=1e-12, max_iter=100_000
    )
    assert fit.converged
    assert fit.factors.shape[1] > 0

    n_units, n_times = sample.shape
    units, times = sample.cells // n_times, sample.cells % n_times
    gamma = fit.loadings @ fit.factors.T
    additive = np.zeros(sample.shape) + (fit.intercept or 0.0)
    if fit.unit_fe is not None:
        additive += fit.unit_fe[:, None]
    if fit.time_fe is not None:
        additive += fit.time_fe[None, :]
    resid = sample.y - sample.X @ fit.beta - (additive + gamma)[units, times]
    np.testing.assert_allclose(resid, fit.resid, atol=1e-8)

    np.testing.assert_allclose(sample.X.T @ resid, 0.0, atol=1e-7)
    if effects["intercept"]:
        assert resid.sum() == pytest.approx(0.0, abs=1e-7)
    if effects["unit"]:
        np.testing.assert_allclose(np.bincount(units, resid, n_units), 0.0, atol=1e-7)
    if effects["time"]:
        np.testing.assert_allclose(np.bincount(times, resid, n_times), 0.0, atol=1e-7)
    gap = np.zeros(sample.shape)
    gap[units, times] = resid
    _assert_prox(gap, gamma, threshold, rtol=1e-6)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_nuclear_norm_regression_is_convex(missing: float) -> None:
    """Any start reaches the same minimum."""
    sample = _sample(missing)
    settings = {"unit": True, "time": True, "intercept": True, "tol": 1e-12, "max_iter": 100_000}
    fits = [
        nuclear_norm_regression(sample, start=start, **settings)
        for start in (None, np.array([5.0, 5.0]))
    ]
    np.testing.assert_allclose(fits[0].beta, fits[1].beta, atol=1e-7)


def test_default_threshold_recovers_the_noise_level() -> None:
    rng = np.random.default_rng(2)
    n, t, sigma = 200, 100, 2.0
    sample = Sample(sigma * rng.normal(size=n * t), np.zeros((n * t, 0)), np.arange(n * t), (n, t))
    threshold = nuclear_threshold(sample, unit=False, time=False, intercept=False)
    assert threshold / (np.sqrt(n) + np.sqrt(t)) == pytest.approx(sigma, rel=0.03)


def test_marchenko_pastur_median_of_a_square_matrix() -> None:
    """Gavish & Donoho (2014) give the median at aspect ratio 1 as 0.6528."""
    assert _marchenko_pastur_median(1.0) == pytest.approx(0.6528, abs=1e-4)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_nuclear_start_reaches_the_least_squares_fit(missing: float) -> None:
    panel, _ = ife_panel(4, n=40, t=30, r=2, beta=(1.0, -0.5), missing=missing)
    model = LinearIFE(2, additive_unit_fe=True, cov_type=None, tol=1e-10, max_iter=20_000)
    best = model.fit(panel)
    nuclear = replace(model, start="nuclear").fit(panel)
    np.testing.assert_allclose(nuclear.params, best.params, atol=1e-6)


def test_nuclear_start_ignores_weights() -> None:
    """The weighted fit starts from the unweighted nuclear norm β."""
    panel, _ = ife_panel(4, n=40, t=30, r=2, beta=(1.0, -0.5), missing=0.3)
    settings = {"tol": 1e-10, "max_iter": 20_000}
    beta = nuclear_norm_regression(
        _sample(0.3, seed=4), unit=True, time=False, intercept=True, **settings
    ).beta
    weighted = with_weights(panel, np.random.default_rng(5).uniform(0.5, 2.0, panel.n_obs))
    model = LinearIFE(2, additive_unit_fe=True, cov_type=None, **settings)
    nuclear = replace(model, start="nuclear").fit(weighted)
    np.testing.assert_allclose(nuclear.params, replace(model, start=beta).fit(weighted).params)
