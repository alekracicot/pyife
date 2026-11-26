"""Alternating least squares for linear interactive fixed effects."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from simulate import panel_from_grid, random_mask, with_weights

from pyife import LinearIFE
from pyife.linear.solver import (
    Sample,
    accelerated_fixed_point,
    factor_step,
    iterative_least_squares,
)


def test_r0_matches_ols_and_reports_standard_errors() -> None:
    rng = np.random.default_rng(0)
    covariates = rng.normal(size=(6, 5, 2))
    beta = np.array([1.5, -0.25])
    outcome = np.einsum("ntk,k->nt", covariates, beta) + rng.normal(size=(6, 5))
    panel = panel_from_grid(outcome, covariates)
    fit = iterative_least_squares(
        Sample(panel.y, panel.X, panel.cells, panel.shape),
        n_factors=0,
        unit=False,
        time=False,
        intercept=False,
        tol=1e-10,
        max_iter=5,
    )
    estimate, *_ = np.linalg.lstsq(panel.X, panel.y, rcond=None)
    residual = panel.y - panel.X @ estimate
    sigma2 = float(residual @ residual) / (panel.n_obs - beta.size)
    expected = sigma2 * np.linalg.inv(panel.X.T @ panel.X)
    np.testing.assert_allclose(fit.beta, estimate)
    assert fit.n_iter == 0
    assert fit.converged
    assert fit.intercept is None
    assert fit.unit_fe is None and fit.time_fe is None
    results = LinearIFE(n_factors=0, intercept=False).fit(panel)
    np.testing.assert_allclose(results.cov_params(), expected)
    assert "std err" in results.summary()


def test_r0_two_way_recovers_additive_effects() -> None:
    rng = np.random.default_rng(1)
    n_units, n_times = 5, 7
    covariates = rng.normal(size=(n_units, n_times, 1))
    beta = np.array([2.0])
    alpha = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    gamma = np.linspace(-0.3, 0.3, n_times)
    gamma = gamma - gamma.mean()
    outcome = covariates[:, :, 0] * beta[0] + alpha[:, None] + gamma[None, :] + 0.4
    panel = panel_from_grid(outcome, covariates)
    fit = iterative_least_squares(
        Sample(panel.y, panel.X, panel.cells, panel.shape),
        n_factors=0,
        unit=True,
        time=True,
        intercept=True,
        tol=1e-12,
        max_iter=5,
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
    panel = panel_from_grid(outcome)
    fit = iterative_least_squares(
        Sample(panel.y, panel.X, panel.cells, panel.shape),
        n_factors=1,
        unit=False,
        time=False,
        intercept=False,
        tol=1e-10,
        max_iter=5,
    )
    scale = fit.factors.T @ fit.factors / panel.n_times
    np.testing.assert_allclose(scale, np.eye(1), atol=1e-10)
    pivot = int(np.argmax(np.abs(fit.factors[:, 0])))
    assert fit.factors[pivot, 0] > 0

    left, singular, vt = np.linalg.svd(panel.to_dense(panel.y), full_matrices=False)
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
    panel = panel_from_grid(outcome, covariates)
    fit = LinearIFE(n_factors=rank, tol=1e-10, max_iter=200).fit(panel)
    np.testing.assert_allclose(fit.params, beta, atol=1e-6)
    assert fit.converged
    assert fit.factors.shape == (n_times, rank)
    assert fit.loadings.shape == (n_units, rank)
    gram = fit.factors.T @ fit.factors / n_times
    np.testing.assert_allclose(gram, np.eye(rank), atol=1e-8)
    off_diagonal = fit.loadings.T @ fit.loadings
    np.testing.assert_allclose(off_diagonal, np.diag(np.diag(off_diagonal)), atol=1e-6)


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
    panel = panel_from_grid(outcome, covariates, mask)
    fit = LinearIFE(n_factors=rank, tol=1e-10, max_iter=300).fit(panel)
    np.testing.assert_allclose(fit.params, beta, atol=1e-5)
    assert np.isfinite(fit.cov).all()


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
        panel = panel_from_grid(outcome, covariates, mask)
        fit = LinearIFE(
            n_factors=rank,
            additive_unit_fe=unit,
            additive_time_fe=time,
            tol=1e-10,
            max_iter=400,
        ).fit(panel)
        np.testing.assert_allclose(fit.params, beta, atol=1e-5)
        assert fit.converged
        assert fit.ssr < 1e-8
        assert np.isfinite(fit.cov).all()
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
    panel = panel_from_grid(outcome, covariates, mask)
    fit = LinearIFE(n_factors=1, tol=1e-10, max_iter=500).fit(panel)
    np.testing.assert_allclose(fit.params, [1.5], atol=1e-5)
    assert fit.intercept == pytest.approx(2.5, abs=1e-5)
    assert fit.unit_fe is None and fit.time_fe is None
    assert "Intercept:       2.5000" in fit.summary()


@pytest.mark.parametrize("missing", [0.0, 0.25])
def test_intercept_beside_factors_with_a_nonzero_mean(missing: float) -> None:
    """``y = 2 + 1.5 x + λ'f`` exactly, with ``λ'f`` far from mean zero.

    "Constant plus rank R" is not "demean, then rank R": removing the mean of
    ``λ'f`` raises its rank. Least squares must still recover β and μ.
    """
    rng = np.random.default_rng(8)
    loadings = 1.0 + 0.5 * rng.normal(size=(30, 1))
    factors = 1.0 + 0.5 * rng.normal(size=(25, 1))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(30, 25, 1)) + 0.5 * interactive[:, :, None]
    outcome = 2.0 + 1.5 * covariates[:, :, 0] + interactive
    mask = random_mask(rng, 30, 25, missing) if missing else None
    fit = LinearIFE(1, cov_type=None, tol=1e-12, max_iter=20_000).fit(
        panel_from_grid(outcome, covariates, mask)
    )
    np.testing.assert_allclose(fit.params, [1.5], atol=1e-6)
    assert fit.intercept == pytest.approx(2.0, abs=1e-6)
    assert fit.ssr < 1e-10


@pytest.mark.parametrize(
    ("unit", "time", "intercept"),
    [(False, False, False), (False, False, True), (True, False, True), (True, True, True)],
)
def test_missing_cells_reach_the_em_solution(unit: bool, time: bool, intercept: bool) -> None:
    """Alternating regressions and EM minimize the same SSR; run tight, they agree."""
    from pyife.linear.solver import _em_least_squares

    rng = np.random.default_rng(10)
    loadings, factors = rng.normal(size=(30, 2)), rng.normal(size=(25, 2))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(30, 25, 1)) + interactive[:, :, None]
    outcome = 0.5 + 1.5 * covariates[:, :, 0] + interactive + 0.5 * rng.normal(size=(30, 25))
    panel = panel_from_grid(outcome, covariates, random_mask(rng, 30, 25, 0.3))
    sample = Sample(panel.y, panel.X, panel.cells, panel.shape)
    settings = {"n_factors": 2, "unit": unit, "time": time, "tol": 1e-12, "max_iter": 100_000}
    ours = iterative_least_squares(sample, intercept=intercept, **settings)

    lone = intercept and not (unit or time)  # EM fits a lone level as a column of ones
    em_sample = replace(sample, X=np.column_stack([panel.X, np.ones(panel.n_obs)]))
    em = _em_least_squares(
        em_sample if lone else sample, intercept=intercept and not lone, start=None, **settings
    )
    assert ours.converged and em.converged
    np.testing.assert_allclose(ours.beta, em.beta[:1], atol=1e-7)
    if intercept:
        assert ours.intercept == pytest.approx(em.beta[1] if lone else em.intercept, abs=1e-7)
    np.testing.assert_allclose(ours.resid @ ours.resid, em.resid @ em.resid, rtol=1e-9)


@pytest.mark.filterwarnings("ignore::pyife.ConvergenceWarning")  # stops early on purpose
def test_ssr_never_rises_with_more_sweeps() -> None:
    """Each sweep is a descent step, so a longer run is never worse."""
    rng = np.random.default_rng(9)
    loadings = 1.0 + rng.normal(size=(40, 1))
    factors = 1.0 + rng.normal(size=(40, 1))
    interactive = loadings @ factors.T
    covariates = rng.normal(size=(40, 40, 1)) + interactive[:, :, None]
    noise = rng.normal(size=(40, 40)) * np.exp(1.5 * rng.normal(size=(40, 40)) / 2)
    outcome = covariates[:, :, 0] + interactive + noise
    panel = panel_from_grid(outcome, covariates, random_mask(rng, 40, 40, 0.2))
    model = LinearIFE(1, cov_type=None, start="ols")
    ssr = [replace(model, max_iter=k).fit(panel).ssr for k in (10, 40, 160, 640, 2560)]
    assert all(b <= a * (1 + 1e-10) for a, b in zip(ssr[:-1], ssr[1:], strict=True))


def test_intercept_off_reports_none() -> None:
    rng = np.random.default_rng(7)
    outcome, covariates = _noiseless_with_level(rng, level=0.0)
    panel = panel_from_grid(outcome, covariates)
    fit = LinearIFE(n_factors=1, intercept=False, tol=1e-10).fit(panel)
    np.testing.assert_allclose(fit.params, [1.5], atol=1e-6)
    assert fit.intercept is None
    assert "Intercept:       none" in fit.summary()


# ----------------------------------------------------------------------
# Speed-ups: warm factor step, SQUAREM, weighted regressions
# ----------------------------------------------------------------------
def test_warm_factor_step_matches_the_svd() -> None:
    rng = np.random.default_rng(8)
    residual = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 25)) * 3 + rng.normal(size=(30, 25))
    factors, loadings, values = factor_step(residual, 3)
    nearby = factors + 0.05 * rng.normal(size=factors.shape)
    warm_factors, warm_loadings, warm_values = factor_step(residual, 3, start=nearby)
    np.testing.assert_allclose(warm_factors, factors, atol=1e-8)
    np.testing.assert_allclose(warm_loadings, loadings, atol=1e-8)
    np.testing.assert_allclose(warm_values, values[:3], rtol=1e-10)


def test_squarem_reaches_the_fixed_point_in_few_steps() -> None:
    rng = np.random.default_rng(9)
    basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    contraction = basis @ np.diag([0.99, 0.9, 0.5, 0.3, 0.1]) @ basis.T
    shift = rng.normal(size=5)
    target = np.linalg.solve(np.eye(5) - contraction, shift)

    def step(state: np.ndarray) -> np.ndarray:
        return contraction @ state + shift

    def objective(state: np.ndarray) -> float:
        return float((state - target) @ (state - target))

    state, n_steps, converged = accelerated_fixed_point(
        step, objective, np.zeros(5), tol=1e-10, max_iter=5000
    )
    assert converged
    np.testing.assert_allclose(state, target, atol=1e-7)
    assert n_steps < 250  # plain iteration needs about 2,500 steps


def test_weighted_two_way_r0_matches_wls_with_dummies() -> None:
    rng = np.random.default_rng(10)
    covariates = rng.normal(size=(8, 6, 2))
    outcome = covariates @ np.array([1.0, -2.0]) + rng.normal(size=(8, 6, 1))[..., 0]
    outcome += rng.normal(size=(8, 1)) + rng.normal(size=(1, 6))
    panel = panel_from_grid(outcome, covariates, random_mask(rng, 8, 6, 0.2))
    weights = rng.uniform(0.1, 10.0, panel.n_obs)
    fit = LinearIFE(0, additive_unit_fe=True, additive_time_fe=True, tol=1e-12, cov_type=None)
    fit = fit.fit(with_weights(panel, weights))
    dummies = pd.get_dummies(panel.frame[["i", "t"]].astype(str), drop_first=True)
    design = np.column_stack([panel.X, np.ones(panel.n_obs), dummies.to_numpy(float)])
    expected = sm.WLS(panel.y, design, weights=weights).fit().params[:2]
    np.testing.assert_allclose(fit.params, expected, atol=1e-8)


@pytest.mark.parametrize(("unit", "time"), [(True, False), (False, True), (True, True)])
def test_weighted_fit_meets_its_first_order_conditions(unit: bool, time: bool) -> None:
    rng = np.random.default_rng(11)
    loadings, factors = rng.normal(size=(25, 1)), rng.normal(size=(20, 1))
    covariates = rng.normal(size=(25, 20, 1)) + (loadings @ factors.T)[..., None]
    outcome = 1.5 * covariates[..., 0] + loadings @ factors.T + rng.normal(size=(25, 20))
    panel = panel_from_grid(outcome, covariates, random_mask(rng, 25, 20, 0.2))
    weights = np.exp(rng.uniform(-7, 7, panel.n_obs))  # spread over six orders of magnitude
    model = LinearIFE(1, additive_unit_fe=unit, additive_time_fe=time, tol=1e-10, max_iter=2000)
    fit = replace(model, cov_type=None).fit(with_weights(panel, weights))
    assert fit.converged
    score = np.zeros((panel.n_units, panel.n_times))
    score[panel.unit_codes, panel.time_codes] = weights * fit.resid
    scale = np.abs(score).max()
    np.testing.assert_allclose(panel.X.T @ (weights * fit.resid) / scale, 0.0, atol=1e-6)
    if unit:
        np.testing.assert_allclose(score.sum(axis=1) / scale, 0.0, atol=1e-6)
    if time:
        np.testing.assert_allclose(score.sum(axis=0) / scale, 0.0, atol=1e-6)
    np.testing.assert_allclose(score @ fit.factors / scale, 0.0, atol=1e-6)  # loadings
    np.testing.assert_allclose(score.T @ fit.loadings / scale, 0.0, atol=1e-6)  # factors
