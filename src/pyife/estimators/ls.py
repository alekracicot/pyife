"""Linear IFE by alternating least squares.

Bai's (2009, §3.2) alternating iteration: given the interactive fit, least
squares for β; given β, principal components of the residual. Missing cells
are filled with the current λ'f before the factor step. Additive unit and time
effects are removed only when requested. On an incomplete panel those effects
are re-estimated from the completed grid, together with the factors.

The algorithm, with pseudocode and references, is in ``docs/linear_ife.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyife.data.panel import PanelData

# Inner loop that rebuilds α, γ, and λ'f on a completed unbalanced panel.
_EFFECT_TOL = 1e-7
_EFFECT_ITER = 500


@dataclass
class LSFit:
    """Least-squares solution returned by :func:`iterative_least_squares`.

    ``factors`` is ``(T, R)`` with ``F.T @ F / T = I``. ``loadings`` is
    ``(N, R)``. ``unit_fe`` and ``time_fe`` are centered and present only when
    that effect was requested. ``intercept`` is the grand mean ``μ``, and is
    ``None`` when the model has no level. ``covariance`` is the
    homoskedastic covariance of ``beta``, or ``None`` when ``K = 0`` or there
    are no residual degrees of freedom.
    """

    beta: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    intercept: float | None
    unit_fe: np.ndarray | None
    time_fe: np.ndarray | None
    ssr: float
    n_iter: int
    converged: bool
    covariance: np.ndarray | None


def ols(outcome: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Least squares of an ``(n_obs,)`` outcome on an ``(n_obs, K)`` design.

    No intercept is added. ``K = 0`` returns an empty array.
    """
    if covariates.shape[1] == 0:
        return np.zeros(0, dtype=float)
    beta, *_ = np.linalg.lstsq(covariates, outcome, rcond=None)
    return np.asarray(beta, dtype=float)


def factor_step(residual: np.ndarray, n_factors: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-``R`` principal components of a complete ``(N, T)`` residual.

    Parameters
    ----------
    residual
        Dense residual with no missing cells.
    n_factors
        Number of components ``R``. ``0`` returns empty arrays.

    Returns
    -------
    factors : numpy.ndarray
        ``(T, R)``, ``sqrt(T)`` times the top right singular vectors, so
        ``F'F / T = I``. Each column is signed so its largest-magnitude entry
        is positive.
    loadings : numpy.ndarray
        ``(N, R)``, equal to ``residual @ factors / T``.
    """
    n_units, n_times = residual.shape
    if n_factors == 0:
        return np.zeros((n_times, 0)), np.zeros((n_units, 0))
    if n_factors > min(n_units, n_times):
        raise ValueError(f"n_factors={n_factors} exceeds min(N, T)={min(n_units, n_times)}")
    left, singular_values, vt = np.linalg.svd(residual, full_matrices=False)
    scale = np.sqrt(n_times)
    factors = vt[:n_factors].T * scale
    loadings = left[:, :n_factors] * (singular_values[:n_factors] / scale)
    for column in range(n_factors):
        pivot = int(np.argmax(np.abs(factors[:, column])))
        if factors[pivot, column] < 0:
            factors[:, column] *= -1
            loadings[:, column] *= -1
    return factors, loadings


def iterative_least_squares(
    panel: PanelData,
    *,
    n_factors: int,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
) -> LSFit:
    """Fit ``Y = μ + Xβ + α_i + γ_t + λ'f + ε`` on the observed cells.

    Unit or time effects contain the level, so either one implies
    ``intercept``. With all three False, nothing is demeaned. Missing
    residual cells are filled with the current interactive fit before each
    factor update. An incomplete panel with a level or additive effects
    re-estimates them on the completed grid instead of demeaning the observed
    cells once.

    Parameters
    ----------
    panel
        Balanced or unbalanced panel.
    n_factors
        Number of factors ``R``.
    unit, time
        Include additive unit and time effects.
    intercept
        Include a grand mean ``μ``.
    tol
        Stop when the largest change in ``β`` is below ``tol``.
    max_iter
        Maximum number of ``β`` updates.

    Returns
    -------
    LSFit
        The solution and its diagnostics.
    """
    if n_factors < 0:
        raise ValueError("n_factors must be >= 0")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if tol <= 0:
        raise ValueError("tol must be positive")
    intercept = intercept or unit or time
    if intercept and n_factors > 0 and not panel.is_balanced:
        return _unbalanced_effects(
            panel, n_factors=n_factors, unit=unit, time=time, tol=tol, max_iter=max_iter
        )

    outcome, covariates = _estimation_sample(panel, unit=unit, time=time, intercept=intercept)
    beta = ols(outcome, covariates)
    interactive = np.zeros((panel.n_units, panel.n_times))
    converged = n_factors == 0
    n_iter = 0

    if n_factors:
        for n_iter in range(1, max_iter + 1):
            residual = _completed_residual(outcome, covariates, beta, panel, interactive)
            factors, loadings = factor_step(residual, n_factors)
            interactive = loadings @ factors.T
            beta_new = ols(outcome - _take(interactive, panel), covariates)
            if beta.size == 0 or np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                converged = True
                break
            beta = beta_new

    residual = _completed_residual(outcome, covariates, beta, panel, interactive)
    factors, loadings = factor_step(residual, n_factors)
    interactive = loadings @ factors.T
    observed = outcome - _xb(covariates, beta) - _take(interactive, panel)
    level, unit_fe, time_fe = _additive_effects(
        panel, beta, unit=unit, time=time, intercept=intercept
    )
    return LSFit(
        beta=beta,
        loadings=loadings,
        factors=factors,
        intercept=level,
        unit_fe=unit_fe,
        time_fe=time_fe,
        ssr=float(observed @ observed),
        n_iter=n_iter,
        converged=converged,
        covariance=_covariance(
            covariates,
            observed,
            panel,
            factors,
            n_factors=n_factors,
            unit=unit,
            time=time,
            intercept=intercept,
        ),
    )


def _estimation_sample(
    panel: PanelData, *, unit: bool, time: bool, intercept: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Outcome and covariates in row order, within-transformed when requested."""
    outcome = np.array(panel.y, dtype=float, copy=True)
    covariates = np.array(panel.X, dtype=float, copy=True)
    if intercept:
        flags = {"unit": unit, "time": time, "intercept": True}
        outcome = np.asarray(panel.demean(outcome, **flags), dtype=float)
        covariates = np.asarray(panel.demean(covariates, **flags), dtype=float)
    return outcome, covariates


def _xb(covariates: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """``X @ β``, or zeros when there are no covariates."""
    if beta.size == 0:
        return np.zeros(covariates.shape[0], dtype=float)
    return covariates @ beta


def _take(grid: np.ndarray, panel: PanelData) -> np.ndarray:
    """Read the observed cells of an ``(N, T)`` grid in row order."""
    return grid[panel.unit_codes, panel.time_codes]


def _completed_residual(
    outcome: np.ndarray,
    covariates: np.ndarray,
    beta: np.ndarray,
    panel: PanelData,
    interactive: np.ndarray,
) -> np.ndarray:
    """Observed residual on the data cells, current λ'f on the missing cells."""
    completed = interactive.copy()
    completed[panel.unit_codes, panel.time_codes] = outcome - _xb(covariates, beta)
    return completed


@dataclass
class _Effects:
    """Additive effects plus λ'f on the full N×T grid."""

    fitted: np.ndarray
    factors: np.ndarray
    loadings: np.ndarray
    intercept: float
    unit_fe: np.ndarray | None
    time_fe: np.ndarray | None


def _fit_completed(grid: np.ndarray, *, unit: bool, time: bool, n_factors: int) -> _Effects:
    """Means of a completed grid, then principal components of what remains.

    The means run over every cell, including the ones just filled in. A unit
    effect is the unit mean minus the grand mean, and a time effect is the
    time mean minus the grand mean.
    """
    level = float(grid.mean())
    unit_fe = grid.mean(axis=1) - level if unit else None
    time_fe = grid.mean(axis=0) - level if time else None
    centered = np.array(grid, dtype=float, copy=True)
    centered -= level
    if unit_fe is not None:
        centered -= unit_fe[:, None]
    if time_fe is not None:
        centered -= time_fe[None, :]
    factors, loadings = factor_step(centered, n_factors)
    fitted = loadings @ factors.T + level
    if unit_fe is not None:
        fitted = fitted + unit_fe[:, None]
    if time_fe is not None:
        fitted = fitted + time_fe[None, :]
    return _Effects(
        fitted=fitted,
        factors=factors,
        loadings=loadings,
        intercept=level,
        unit_fe=unit_fe,
        time_fe=time_fe,
    )


def _effects_em(
    outcome: np.ndarray,
    covariates: np.ndarray,
    beta: np.ndarray,
    panel: PanelData,
    fitted: np.ndarray,
    *,
    unit: bool,
    time: bool,
    n_factors: int,
) -> _Effects:
    """Refill missing cells and rebuild α, γ, and λ'f until the observed cells settle."""
    observed = outcome - _xb(covariates, beta)
    for _ in range(_EFFECT_ITER):
        completed = fitted.copy()
        completed[panel.unit_codes, panel.time_codes] = observed
        effects = _fit_completed(completed, unit=unit, time=time, n_factors=n_factors)
        change = _take(effects.fitted - fitted, panel)
        fitted = effects.fitted
        if float(np.max(np.abs(change))) < _EFFECT_TOL:
            break
    return effects


def _augment_factors(
    factors: np.ndarray,
    *,
    unit: bool,
    time_fe: np.ndarray | None,
) -> np.ndarray:
    """Factor rows plus the additive directions removed from the outcome."""
    parts = [factors]
    if unit:
        parts.append(np.ones((factors.shape[0], 1)))
    if time_fe is not None:
        parts.append(np.asarray(time_fe, dtype=float).reshape(-1, 1))
    if len(parts) == 1:
        return factors
    return np.column_stack(parts)


def _unbalanced_effects(
    panel: PanelData,
    *,
    n_factors: int,
    unit: bool,
    time: bool,
    tol: float,
    max_iter: int,
) -> LSFit:
    """Least squares when a level or additive effects meet missing cells.

    Each β step fills a missing cell with the current μ + α_i + γ_t + λ'f,
    then re-estimates those effects from the completed grid. β is ordinary
    least squares of the raw outcome on the raw covariates after that fit is
    subtracted. This is the update `xtife` uses for an incomplete panel.
    """
    outcome = np.array(panel.y, dtype=float, copy=True)
    covariates = np.array(panel.X, dtype=float, copy=True)
    beta = ols(outcome, covariates)
    fitted = np.zeros((panel.n_units, panel.n_times))
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        effects = _effects_em(
            outcome,
            covariates,
            beta,
            panel,
            fitted,
            unit=unit,
            time=time,
            n_factors=n_factors,
        )
        fitted = effects.fitted
        beta_new = ols(outcome - _take(effects.fitted, panel), covariates)
        if beta.size == 0 or np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new
    effects = _effects_em(
        outcome,
        covariates,
        beta,
        panel,
        effects.fitted,
        unit=unit,
        time=time,
        n_factors=n_factors,
    )
    observed = outcome - _xb(covariates, beta) - _take(effects.fitted, panel)
    basis = _augment_factors(effects.factors, unit=unit, time_fe=effects.time_fe)
    centered = covariates - covariates.mean(axis=0)  # the level μ is always estimated here
    return LSFit(
        beta=beta,
        loadings=effects.loadings,
        factors=effects.factors,
        intercept=effects.intercept,
        unit_fe=effects.unit_fe,
        time_fe=effects.time_fe,
        ssr=float(observed @ observed),
        n_iter=n_iter,
        converged=converged,
        covariance=_covariance(
            centered,
            observed,
            panel,
            basis,
            n_factors=n_factors,
            unit=unit,
            time=time,
            intercept=True,
        ),
    )


def _rows_by_unit(panel: PanelData) -> list[np.ndarray]:
    """Row indices of each unit, in unit-code order."""
    groups: list[list[int]] = [[] for _ in range(panel.n_units)]
    for row, unit in enumerate(panel.unit_codes):
        groups[unit].append(row)
    return [np.asarray(rows, dtype=int) for rows in groups]


def _residualize_on_factors(
    covariates: np.ndarray,
    panel: PanelData,
    factors: np.ndarray,
) -> np.ndarray:
    """Project each unit's observed covariate path off the factors at those times."""
    if factors.shape[1] == 0:
        return covariates
    out = np.empty_like(covariates)
    for rows in _rows_by_unit(panel):
        basis = factors[panel.time_codes[rows]]
        coefficients, *_ = np.linalg.lstsq(basis, covariates[rows], rcond=None)
        out[rows] = covariates[rows] - basis @ coefficients
    return out


def _covariance(
    covariates: np.ndarray,
    residual: np.ndarray,
    panel: PanelData,
    factors: np.ndarray,
    *,
    n_factors: int,
    unit: bool,
    time: bool,
    intercept: bool,
) -> np.ndarray | None:
    """Homoskedastic variance of β, σ² (X̃'X̃)⁻¹.

    X̃ is the covariates after the within transform and after projection off
    ``F``, unit by unit. Bai's (2009, Thm. 2) ``Z_i`` also subtracts a
    loading-weighted average over units; that term is not applied here, so
    these standard errors run small. Degrees of freedom: one per slope,
    ``R(N+T-R)`` for the factors, one for the level, and ``N-1`` / ``T-1``
    for unit / time effects.
    """
    k = covariates.shape[1]
    if k == 0:
        return None
    regressors = _residualize_on_factors(covariates, panel, factors)
    gram = regressors.T @ regressors
    additive = (
        int(intercept) + (panel.n_units - 1 if unit else 0) + (panel.n_times - 1 if time else 0)
    )
    degrees = panel.n_obs - k - n_factors * (panel.n_units + panel.n_times - n_factors) - additive
    if degrees <= 0:
        return None
    try:
        precision = np.linalg.solve(gram, np.eye(k))
    except np.linalg.LinAlgError:
        return None
    sigma2 = float(residual @ residual) / degrees
    return sigma2 * precision


def _additive_effects(
    panel: PanelData,
    beta: np.ndarray,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    """Intercept, α, and γ of ``Y - Xβ`` on the observed cells."""
    if not intercept:
        return None, None, None
    fitted = panel.X @ beta if beta.size else 0.0
    _demeaned, info = panel.demean(
        panel.y - fitted, unit=unit, time=time, intercept=True, return_info=True
    )
    unit_fe = None if info.unit_effects is None else np.asarray(info.unit_effects, dtype=float)
    time_fe = None if info.time_effects is None else np.asarray(info.time_effects, dtype=float)
    return float(np.reshape(info.grand_mean, -1)[0]), unit_fe, time_fe
