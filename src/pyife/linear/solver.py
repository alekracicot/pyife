"""Linear IFE by alternating least squares.

On a complete panel, Bai's (2009, after eq. 13) alternating iteration: given
the interactive fit, least squares for β; given β, principal components of
the residual. With missing cells or weights, regressions of each unit and
each period on its own observed cells instead. Each is one sweep of a map,
iterated to its fixed point with SQUAREM.

The complete and EM paths take the low-rank step as a parameter
(:data:`LowRankStep`).

Three things keep a sweep cheap. The factor step starts from the previous
factors and takes a few subspace steps instead of a full SVD. β comes from a
projector computed once. And there is one loop, not one per β step.

:func:`nuclear_norm_regression` runs them with :func:`soft_thresholded`.

This module only solves for the point estimate. Standard errors and bias
corrections live in :mod:`pyife.covariance` and :mod:`pyife.linear.bias`.
The algorithm, with pseudocode and references, is in ``docs/linear_ife.md``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize

from pyife.projection import Projection, project_out, with_ones

# Warm-started factor step: subspace steps until the basis moves less than
# _SUBSPACE_TOL, else a full SVD. Near the fixed point one or two steps do.
_SUBSPACE_TOL = 1e-10
_SUBSPACE_STEPS = 10

# A low-rank step maps a complete (N, T) grid and a warm start (the factors
# of the last call, or None) to (factors, loadings, singular values), as
# factor_step does. Called with None it returns every singular value.
LowRankStep = Callable[[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Sample:
    """The observed cells of a panel as arrays: the solver's input.

    ``y`` is ``(n_obs,)`` and ``X`` is ``(n_obs, K)``, in row order.
    ``cells`` is the flat index of each row in the ``(N, T)`` grid,
    ``unit_code * T + time_code``. ``weights`` is ``(n_obs,)`` or None.
    """

    y: np.ndarray
    X: np.ndarray
    cells: np.ndarray
    shape: tuple[int, int]
    weights: np.ndarray | None = None


@dataclass
class LSFit:
    """Least-squares solution returned by :func:`iterative_least_squares`.

    ``factors`` is ``(T, R)`` with ``F'F / T = I``; ``loadings`` is
    ``(N, R)``. ``unit_fe`` and ``time_fe`` are centered and present only when
    that effect was requested. ``intercept`` is the grand mean ``μ``, or
    ``None`` when the model has no level. ``resid`` is ``ε̂`` on the
    observed rows. ``singular_values`` are all ``min(N, T)`` singular
    values of the final residual grid ``Y - Xβ`` after the additive effects.
    Missing cells hold the fitted ``λ'f`` (EM and weighted paths) or zero
    (an unbalanced panel without factors).
    """

    beta: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    intercept: float | None
    unit_fe: np.ndarray | None
    time_fe: np.ndarray | None
    resid: np.ndarray
    singular_values: np.ndarray
    n_iter: int
    converged: bool


def factor_step(
    residual: np.ndarray, n_factors: int, start: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-``R`` principal components of a complete ``(N, T)`` residual.

    Parameters
    ----------
    residual
        Dense residual with no missing cells.
    n_factors
        Number of components ``R``. ``0`` returns empty factors and loadings.
    start
        ``(T, R)`` factors from the previous iteration. Block power steps from
        ``start`` replace the full SVD when they settle within a few steps,
        giving a result close to it. Solvers use the full SVD for the final fit.

    Returns
    -------
    factors : numpy.ndarray
        ``(T, R)``, ``sqrt(T)`` times the top right singular vectors, so
        ``F'F / T = I``. Each column is signed so its largest-magnitude entry
        is positive.
    loadings : numpy.ndarray
        ``(N, R)``, equal to ``residual @ factors / T``.
    singular_values : numpy.ndarray
        All ``min(N, T)`` singular values of ``residual``, descending; only
        the top ``R`` when the warm start was used.
    """
    n_units, n_times = residual.shape
    if n_factors > min(n_units, n_times):
        raise ValueError(f"n_factors={n_factors} exceeds min(N, T)={min(n_units, n_times)}")
    basis = None if start is None or n_factors == 0 else _top_subspace(residual, start)
    if basis is None:
        left, singular_values, vt = np.linalg.svd(residual, full_matrices=False)
        right = vt[:n_factors].T
    else:
        # Rayleigh–Ritz: the SVD of residual @ basis rotates the basis onto
        # the singular vectors, as the full SVD would order them.
        left, singular_values, vt = np.linalg.svd(residual @ basis, full_matrices=False)
        right = basis @ vt.T
    factors, loadings = _normalized(left[:, :n_factors], singular_values[:n_factors], right)
    return factors, loadings, singular_values


def principal_components(n_factors: int) -> LowRankStep:
    """Return the low-rank step of least squares: :func:`factor_step` with ``R`` fixed."""

    def step(
        grid: np.ndarray, start: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return factor_step(grid, n_factors, start)

    return step


def soft_thresholded(threshold: float) -> LowRankStep:
    """Return the low-rank step of nuclear norm regression.

    The step shrinks every singular value of the grid by ``threshold`` and
    drops those that reach zero: the minimizer of
    ``½ ||grid - Γ||² + threshold ||Γ||_*`` (Mazumder, Hastie & Tibshirani
    2010, Lemma 1). The rank is set by the threshold. The step ignores its
    warm start and returns every singular value of the grid.
    """

    def step(
        grid: np.ndarray, start: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        left, singular_values, vt = np.linalg.svd(grid, full_matrices=False)
        shrunk = np.maximum(singular_values - threshold, 0.0)
        rank = int(np.count_nonzero(shrunk))
        factors, loadings = _normalized(left[:, :rank], shrunk[:rank], vt[:rank].T)
        return factors, loadings, singular_values

    return step


def _normalized(
    left: np.ndarray, singular_values: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Factors and loadings of ``U S V'`` with ``F'F / T = I``, each factor signed.

    A factor's largest-magnitude entry is positive.
    """
    scale = np.sqrt(right.shape[0])
    factors = right * scale
    loadings = left * (singular_values / scale)
    for column in range(factors.shape[1]):
        pivot = int(np.argmax(np.abs(factors[:, column])))
        if factors[pivot, column] < 0:
            factors[:, column] *= -1
            loadings[:, column] *= -1
    return factors, loadings


def _rotated(loadings: np.ndarray, factors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rewrite ``Λ F'`` in the basis :func:`factor_step` would report."""
    basis, upper = np.linalg.qr(factors)
    left, singular_values, vt = np.linalg.svd(loadings @ upper.T, full_matrices=False)
    return _normalized(left, singular_values, basis @ vt.T)


def iterative_least_squares(
    sample: Sample,
    *,
    n_factors: int,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    start: np.ndarray | None = None,
) -> LSFit:
    """Fit ``Y = μ + Xβ + α_i + γ_t + λ'f + ε`` on the observed cells.

    Unit or time effects contain the level, so either one implies
    ``intercept``. With all three False, nothing is demeaned. Three paths:

    * unweighted, complete or without factors: demean once and run Bai's
      iteration (:func:`_complete_least_squares`);
    * missing cells with factors, or weights: alternating regressions on the
      observed cells (:func:`_weighted_least_squares`), with weight 1 per cell
      when the panel has none.

    :func:`_em_least_squares` minimizes the same SSR on missing cells but can
    crawl when the factors are weakly identified; tests keep it as a reference.

    Parameters
    ----------
    sample
        The observed cells: balanced or unbalanced.
    n_factors
        Number of factors ``R``.
    unit, time
        Include additive unit and time effects.
    intercept
        Include a grand mean ``μ``.
    tol
        Stop when one sweep moves no entry of the solver state by more than
        ``tol``: ``β`` and the fitted values (observed cells only, on the EM
        path), or ``β``, ``μ``, ``F``, and ``γ`` (weighted path). Absolute,
        in the units of ``Y`` and ``β``; rescale data far from unit size.
    max_iter
        Maximum number of sweeps, counting SQUAREM's extrapolated ones.
    start
        Starting ``β``. None starts from pooled least squares.

    Returns
    -------
    LSFit
        The solution and its diagnostics.
    """
    intercept = intercept or unit or time
    settings = {
        "unit": unit,
        "time": time,
        "intercept": intercept,
        "tol": tol,
        "max_iter": max_iter,
        "start": start,
    }
    complete = sample.cells.size == sample.shape[0] * sample.shape[1]
    if sample.weights is None and n_factors and not complete:
        # Missing cells: alternating regressions on the observed cells, with
        # weight 1 each. Same objective as EM, which can crawl when the
        # factors are weakly identified (docs/linear_ife.md §2.3).
        sample = dataclasses.replace(sample, weights=np.ones(sample.y.size))
    if sample.weights is not None:
        return _weighted_least_squares(sample, n_factors=n_factors, **settings)
    if not n_factors:
        return _with_level_regressor(_within_least_squares, sample, **settings)
    low_rank = principal_components(n_factors)
    return _with_level_regressor(_complete_least_squares, sample, low_rank=low_rank, **settings)


def _with_level_regressor(
    solve: Callable[..., LSFit],
    sample: Sample,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
    start: np.ndarray | None,
    **settings,
) -> LSFit:
    """Run ``solve``, fitting a lone level ``μ`` as a column of ones.

    "Constant plus rank R" is not "remove the mean, then rank R": the mean of
    ``λ'f`` need not be zero, and removing it raises its rank. Fitting ``μ``
    beside ``β`` given the factors, and the factors given both, keeps every
    block exact, so each sweep lowers the SSR and the fixed point is least
    squares for the model (Bai 2009, eq. (1) with a level). With unit or time
    effects, or no level, ``solve`` runs as is.
    """
    if unit or time or not intercept:
        return solve(sample, unit=unit, time=time, intercept=intercept, start=start, **settings)
    augmented = dataclasses.replace(sample, X=with_ones(sample.X, True))
    if start is not None:
        start = _checked_start(start, sample.X.shape[1])
        start = np.r_[start, np.mean(sample.y - sample.X @ start)]
    fit = solve(augmented, unit=False, time=False, intercept=False, start=start, **settings)
    return dataclasses.replace(fit, beta=fit.beta[:-1], intercept=float(fit.beta[-1]))


def accelerated_fixed_point(
    step: Callable[[np.ndarray], np.ndarray],
    objective: Callable[[np.ndarray], float],
    state: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    watch: np.ndarray | None = None,
) -> tuple[np.ndarray, int, bool]:
    """Iterate ``state ← step(state)`` to a fixed point with SQUAREM.

    Each cycle takes two plain steps, extrapolates along them (Varadhan &
    Roland 2008, step length S3), and takes one step from there. The result
    is kept only when ``objective`` is no higher than after the plain steps,
    so the iteration stays monotone wherever ``step`` is. Convergence looks
    at the entries in ``watch`` (all when None).

    Returns
    -------
    state : numpy.ndarray
        The last state, an output of ``step``.
    n_steps : int
        Calls of ``step``.
    converged : bool
        Whether a plain step moved no watched entry by more than ``tol``.
    """
    watch = slice(None) if watch is None else watch

    def settled(old: np.ndarray, new: np.ndarray) -> bool:
        return bool(np.max(np.abs(new[watch] - old[watch]), initial=0.0) < tol)

    n_steps = 0
    while True:
        first = step(state)
        n_steps += 1
        if settled(state, first) or n_steps >= max_iter:
            return first, n_steps, settled(state, first)
        second = step(first)
        n_steps += 1
        if settled(first, second) or n_steps >= max_iter:
            return second, n_steps, settled(first, second)
        r = first - state
        v = second - first - r
        alpha = min(-np.sqrt((r @ r) / (v @ v)), -1.0) if v @ v > 0 else -1.0
        extrapolated = state - 2 * alpha * r + alpha**2 * v
        state = second
        if alpha < -1.0:  # at -1 the extrapolation is ``second`` itself
            jumped = step(extrapolated)
            n_steps += 1
            if objective(jumped) <= objective(second):
                state = jumped
            if n_steps >= max_iter:
                return state, n_steps, False


def _within_least_squares(
    sample: Sample,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    start: np.ndarray | None,
) -> LSFit:
    """No factors: least squares after the within transform, with no iteration.

    ``tol``, ``max_iter`` and ``start`` are unused; the signature matches the
    other paths.
    """
    outcome, covariates = _estimation_sample(sample, unit=unit, time=time, intercept=intercept)
    beta = _projector(covariates) @ outcome
    resid = outcome - covariates @ beta
    residual = np.zeros(sample.shape)
    residual.flat[sample.cells] = resid
    factors, loadings, singular_values = factor_step(residual, 0)
    level, unit_fe, time_fe = _additive_effects(
        sample, beta, unit=unit, time=time, intercept=intercept
    )
    return LSFit(
        beta=beta,
        loadings=loadings,
        factors=factors,
        intercept=level,
        unit_fe=unit_fe,
        time_fe=time_fe,
        resid=resid,
        singular_values=singular_values,
        n_iter=0,
        converged=True,
    )


def _complete_least_squares(
    sample: Sample,
    *,
    low_rank: LowRankStep,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    start: np.ndarray | None,
    penalty: float = 0.0,
) -> LSFit:
    """Bai's iteration on a complete panel, after the within transform.

    This is :func:`_em_least_squares` on the demeaned panel with no effects
    left: no cell is missing, so a sweep is the low-rank step of ``Y - Xβ``
    and then β by least squares on ``Y - λ'f``.
    """
    outcome, covariates = _estimation_sample(sample, unit=unit, time=time, intercept=intercept)
    within = Sample(outcome, covariates, sample.cells, sample.shape)
    fit = _em_least_squares(
        within,
        low_rank=low_rank,
        unit=False,
        time=False,
        intercept=False,
        tol=tol,
        max_iter=max_iter,
        start=start,
        penalty=penalty,
    )
    level, unit_fe, time_fe = _additive_effects(
        sample, fit.beta, unit=unit, time=time, intercept=intercept
    )
    return dataclasses.replace(fit, intercept=level, unit_fe=unit_fe, time_fe=time_fe)


def _em_least_squares(
    sample: Sample,
    *,
    low_rank: LowRankStep,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    start: np.ndarray | None,
    penalty: float = 0.0,
) -> LSFit:
    """EM least squares: fill the missing cells with the fit, refit, then β.

    The state is ``(β, G)``, with ``G = μ + α + γ + λ'f`` on the full grid.
    A sweep fills the grid with ``Y - Xβ`` on the observed cells and ``G`` on
    the missing ones, refits μ, α, γ, and the low-rank term on the filled
    grid (:func:`_fit_completed`), and takes β by least squares on ``Y - G``.
    This is the update `xtife` uses for an incomplete panel. On a complete
    panel nothing is filled.

    ``penalty`` adds ``2 penalty ||λ'f||_*`` to the SSR that SQUAREM checks,
    the objective of a :func:`soft_thresholded` step with that threshold.
    """
    outcome, covariates = sample.y, sample.X
    cells, shape = sample.cells, sample.shape
    project = _projector(covariates)
    beta = _starting_beta(project, outcome, start)
    k = beta.size
    effects_of = {"unit": unit, "time": time, "intercept": intercept}

    def filled(state: np.ndarray) -> np.ndarray:
        grid = state[k:].reshape(shape).copy()
        grid.flat[cells] = outcome - covariates @ state[:k]
        return grid

    warm = None  # factors of the last sweep

    def step(state: np.ndarray) -> np.ndarray:
        nonlocal warm
        effects = _fit_completed(filled(state), low_rank, **effects_of, start=warm)
        warm = effects.factors
        beta = project @ (outcome - effects.fitted.flat[cells])
        return np.concatenate([beta, effects.fitted.ravel()])

    def objective(state: np.ndarray) -> float:
        resid = outcome - covariates @ state[:k] - state[k:][cells]
        value = float(resid @ resid)
        if penalty:
            grid = state[k:].reshape(shape)
            *_, additive = _grid_means(grid, **effects_of)
            interactive = grid - additive
            value += 2 * penalty * float(np.linalg.svd(interactive, compute_uv=False).sum())
        return value

    # Stop on β and the fit of observed cells. Imputed cells can drift along
    # a factor that only fits noise long after the estimate has settled.
    complete = cells.size == shape[0] * shape[1]
    watch = None if complete else np.concatenate([np.arange(k), k + cells])
    state = np.concatenate([beta, np.zeros(shape).ravel()])
    state, n_iter, converged = accelerated_fixed_point(
        step, objective, state, tol=tol, max_iter=max_iter, watch=watch
    )
    beta = state[:k]
    effects = _fit_completed(filled(state), low_rank, **effects_of)
    return LSFit(
        beta=beta,
        loadings=effects.loadings,
        factors=effects.factors,
        intercept=effects.intercept if intercept else None,
        unit_fe=effects.unit_fe,
        time_fe=effects.time_fe,
        resid=outcome - covariates @ beta - effects.fitted.flat[cells],
        singular_values=effects.singular_values,
        n_iter=n_iter,
        converged=converged,
    )


def nuclear_norm_regression(
    sample: Sample,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    threshold: float | None = None,
    start: np.ndarray | None = None,
) -> LSFit:
    """Fit ``Y = μ + Xβ + α_i + γ_t + Γ + ε`` with a nuclear norm penalty on ``Γ``.

    Minimizes ``½ Σ (Y - μ - Xβ - α - γ - Γ)² + threshold ||Γ||_*`` over the
    observed cells (Moon & Weidner 2018). It is convex, and the threshold
    sets the rank of ``Γ``. The penalty shrinks ``Γ``, so β is biased: a
    start, not an estimate. Weights are ignored. See ``docs/linear_ife.md``
    §2.5.

    Parameters
    ----------
    sample
        The observed cells.
    threshold
        The penalty, in the units of ``Y``. None uses :func:`nuclear_threshold`.
    unit, time, intercept
        Include additive unit effects, time effects, and a grand mean.
    tol, max_iter
        As in :func:`iterative_least_squares`.
    start
        Starting ``β``. None starts from pooled least squares.

    Returns
    -------
    LSFit
        ``factors`` and ``loadings`` hold ``Γ``, with as many columns as its rank.
    """
    if threshold is None:
        threshold = nuclear_threshold(sample, unit=unit, time=time, intercept=intercept)
    complete = sample.cells.size == sample.shape[0] * sample.shape[1]
    return _with_level_regressor(
        _complete_least_squares if complete else _em_least_squares,
        sample,
        low_rank=soft_thresholded(threshold),
        penalty=threshold,
        unit=unit,
        time=time,
        intercept=intercept or unit or time,
        tol=tol,
        max_iter=max_iter,
        start=start,
    )


def nuclear_threshold(sample: Sample, *, unit: bool, time: bool, intercept: bool) -> float:
    """Default penalty for :func:`nuclear_norm_regression`: ``σ̂ (√N + √T)``.

    ``σ (√N + √T)`` is about the largest singular value of ``N × T`` noise
    with standard deviation ``σ``, so this threshold removes the noise and
    keeps what stands above it. ``σ̂`` comes from the median singular value
    of the pooled least-squares residual grid, zero at missing cells, scaled
    by the Marchenko–Pastur median (Gavish & Donoho 2014). The median
    sits in the bulk of the noise, so a few factors barely move it.
    """
    ols = iterative_least_squares(
        dataclasses.replace(sample, weights=None),
        n_factors=0,
        unit=unit,
        time=time,
        intercept=intercept,
        tol=1.0,
        max_iter=1,
    )
    singular_values = ols.singular_values
    small, large = sorted(sample.shape)
    sigma = np.median(singular_values) / np.sqrt(large * _marchenko_pastur_median(small / large))
    return float(sigma * (np.sqrt(small) + np.sqrt(large)))


def _marchenko_pastur_median(ratio: float) -> float:
    """Median of the Marchenko–Pastur law with aspect ratio ``ratio`` ≤ 1 and unit variance."""
    lower, upper = (1 - np.sqrt(ratio)) ** 2, (1 + np.sqrt(ratio)) ** 2

    def density(x: float) -> float:
        return np.sqrt((upper - x) * (x - lower)) / (2 * np.pi * ratio * x)

    def above_half(m: float) -> float:
        return integrate.quad(density, lower, m)[0] - 0.5

    return float(optimize.brentq(above_half, lower, upper))


def _weighted_least_squares(
    sample: Sample,
    *,
    n_factors: int,
    unit: bool,
    time: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
    start: np.ndarray | None,
) -> LSFit:
    """Weighted least squares by alternating regressions on the observed cells.

    A missing cell has weight 0. Given the factors and time effects, each
    unit's loadings and effect are one weighted regression on that unit's
    cells. Given those, each period's factors and effect are one regression
    on that period's cells. Then μ, then β by weighted least squares. Each
    block is solved exactly, so the weighted SSR never goes up, however
    spread the weights are.

    The state is ``(β, μ, F, γ)``; loadings and unit effects follow from it.
    After each sweep ``F`` is centered (with unit effects), ``Λ`` is centered
    (with time effects), and ``Λ F'`` is rotated as :func:`factor_step` does,
    so the split between effects and factors matches the other paths.
    """
    outcome, covariates, weights, cells = sample.y, sample.X, sample.weights, sample.cells
    (n_units, n_times), r = sample.shape, n_factors
    grid_weights = np.zeros(n_units * n_times)
    grid_weights[cells] = weights
    grid_weights = grid_weights.reshape(n_units, n_times)
    project = _projector(covariates, weights)
    beta = _starting_beta(project, outcome, start)
    k = beta.size
    level = intercept and not (unit or time)  # else μ sits inside α or γ

    def remainder(beta: np.ndarray, mu: float) -> np.ndarray:
        grid = np.zeros(n_units * n_times)
        grid[cells] = outcome - covariates @ beta - mu
        return grid.reshape(n_units, n_times)

    def unpack(state: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        factors = state[k + 1 : k + 1 + n_times * r].reshape(n_times, r)
        return state[:k], float(state[k]), factors, state[k + 1 + n_times * r :]

    def units_given(
        beta: np.ndarray, mu: float, factors: np.ndarray, gamma: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        design = np.column_stack([factors, np.ones(n_times)]) if unit else factors
        coef = _weighted_rows(remainder(beta, mu) - gamma, grid_weights, design)
        alpha = coef[:, r] if unit else np.zeros(n_units)
        return coef[:, :r], alpha

    def fitted(
        loadings: np.ndarray, factors: np.ndarray, alpha: np.ndarray, gamma: np.ndarray
    ) -> np.ndarray:
        """``α + γ + λ'f`` on the grid, without μ."""
        return alpha[:, None] + gamma[None, :] + loadings @ factors.T

    def step(state: np.ndarray) -> np.ndarray:
        beta, mu, factors, gamma = unpack(state)
        loadings, alpha = units_given(beta, mu, factors, gamma)
        design = np.column_stack([loadings, np.ones(n_units)]) if time else loadings
        coef = _weighted_rows((remainder(beta, mu) - alpha[:, None]).T, grid_weights.T, design)
        factors = coef[:, :r]
        gamma = coef[:, r] if time else np.zeros(n_times)
        fit = fitted(loadings, factors, alpha, gamma).flat[cells]
        if level:
            mu = float(weights @ (outcome - covariates @ beta - fit) / weights.sum())
        beta = project @ (outcome - mu - fit)
        if unit:
            factors = factors - factors.mean(axis=0)
        if time:
            gamma = gamma + factors @ loadings.mean(axis=0)
            loadings = loadings - loadings.mean(axis=0)
        if r:
            factors = _rotated(loadings, factors)[0]
        return np.concatenate([beta, [mu], factors.ravel(), gamma])

    def objective(state: np.ndarray) -> float:
        beta, mu, factors, gamma = unpack(state)
        loadings, alpha = units_given(beta, mu, factors, gamma)
        fit = fitted(loadings, factors, alpha, gamma).flat[cells]
        resid = outcome - covariates @ beta - mu - fit
        return float(weights @ resid**2)

    mu = float(weights @ (outcome - covariates @ beta) / weights.sum()) if level else 0.0
    factors = factor_step(remainder(beta, mu), r)[0]
    state = np.concatenate([beta, [mu], factors.ravel(), np.zeros(n_times)])
    state, n_iter, converged = accelerated_fixed_point(
        step, objective, state, tol=tol, max_iter=max_iter
    )

    beta, mu, factors, gamma = unpack(state)
    loadings, alpha = units_given(beta, mu, factors, gamma)
    if r:
        factors, loadings = _rotated(loadings, factors)
    fit = mu + fitted(loadings, factors, alpha, gamma)
    # Residual grid after the additive effects: data on observed cells, λ'f on missing ones.
    residual = loadings @ factors.T
    residual.flat[cells] = (remainder(beta, mu) - alpha[:, None] - gamma[None, :]).flat[cells]
    if unit:
        mu, alpha = mu + alpha.mean(), alpha - alpha.mean()
    if time:
        mu, gamma = mu + gamma.mean(), gamma - gamma.mean()
    return LSFit(
        beta=beta,
        loadings=loadings,
        factors=factors,
        intercept=mu if intercept else None,
        unit_fe=alpha if unit else None,
        time_fe=gamma if time else None,
        resid=outcome - covariates @ beta - fit.flat[cells],
        singular_values=np.linalg.svd(residual, compute_uv=False),
        n_iter=n_iter,
        converged=converged,
    )


def _weighted_rows(values: np.ndarray, weights: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Weighted least squares of each row of ``values`` on ``design``.

    ``values`` and ``weights`` are ``(rows, cols)``, ``design`` is
    ``(cols, p)``; returns ``(rows, p)``. All rows are solved at once.
    """
    if design.shape[1] == 0:
        return np.zeros((values.shape[0], 0))
    gram = np.einsum("ic,cp,cq->ipq", weights, design, design)
    rhs = (weights * values) @ design
    try:
        return np.linalg.solve(gram, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:  # a row with too few cells
        return (np.linalg.pinv(gram) @ rhs[..., None])[..., 0]


def _top_subspace(residual: np.ndarray, start: np.ndarray) -> np.ndarray | None:
    """Orthonormal ``(T, R)`` basis of the top right singular subspace, or None.

    Block power steps from ``start``. None when the basis still moves after
    ``_SUBSPACE_STEPS`` steps, which happens when the R-th and (R+1)-th
    singular values are close.
    """
    basis, _ = np.linalg.qr(start)
    for _ in range(_SUBSPACE_STEPS):
        new, _ = np.linalg.qr(residual.T @ (residual @ basis))
        moved = new - basis @ (basis.T @ new)
        basis = new
        if np.max(np.abs(moved)) < _SUBSPACE_TOL:
            return basis
    return None


def _starting_beta(
    project: np.ndarray, outcome: np.ndarray, start: np.ndarray | None
) -> np.ndarray:
    """Pooled least squares, or ``start`` after checking it has one entry per covariate."""
    if start is None:
        return project @ outcome
    return _checked_start(start, project.shape[0])


def _checked_start(start: np.ndarray, k: int) -> np.ndarray:
    """``start`` as floats, checked to have one entry per covariate."""
    beta = np.asarray(start, dtype=float)
    if beta.shape != (k,):
        raise ValueError(f"start must have one entry per covariate ({k}), got shape {beta.shape}")
    return beta


def _projector(covariates: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """``(K, n_obs)`` matrix ``P`` with ``β̂ = P y``: (weighted) least squares on ``covariates``."""
    if covariates.shape[1] == 0:
        return np.zeros((0, covariates.shape[0]))
    if weights is None:
        return np.linalg.pinv(covariates)
    root = np.sqrt(weights)
    return np.linalg.pinv(covariates * root[:, None]) * root


def _estimation_sample(
    sample: Sample, *, unit: bool, time: bool, intercept: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Outcome and covariates in row order, within-transformed when requested."""
    if not intercept:
        return sample.y, sample.X
    values = np.column_stack([sample.y, sample.X])
    within = _additive_fit(sample, values, unit=unit, time=time).resid
    within = within.reshape(-1, values.shape[1])[sample.cells]
    return within[:, 0], within[:, 1:]


def _additive_fit(sample: Sample, values: np.ndarray, *, unit: bool, time: bool) -> Projection:
    """Fit unit and time means of long ``values`` ``(n_obs, K)``, or their grand mean.

    Means run over the observed cells. Two-way means alternate until flat.
    """
    n_units, n_times = sample.shape
    grid = np.zeros((n_units * n_times, values.shape[1]))
    grid[sample.cells] = values
    mask = np.zeros(n_units * n_times)
    mask[sample.cells] = 1.0
    fit = project_out(
        grid.reshape(n_units, n_times, -1),
        mask.reshape(n_units, n_times),
        np.ones((n_times, int(unit))),
        np.ones((n_units, int(time))),
        constant=not (unit or time),
        tol=1e-12,
        max_sweeps=1000,
    )
    if not fit.converged:
        raise RuntimeError(
            "Two-way demeaning did not converge in 1000 passes. "
            "Rescale the data or check for units and periods that barely overlap."
        )
    return fit


@dataclass
class _Effects:
    """Additive effects plus λ'f on the full N×T grid."""

    fitted: np.ndarray
    factors: np.ndarray
    loadings: np.ndarray
    singular_values: np.ndarray
    intercept: float
    unit_fe: np.ndarray | None
    time_fe: np.ndarray | None


def _fit_completed(
    grid: np.ndarray,
    low_rank: LowRankStep,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
    start: np.ndarray | None = None,
) -> _Effects:
    """Means of a completed grid, then the low-rank step on what remains.

    The means run over every cell, including the ones just filled in. A unit
    effect is the unit mean minus the grand mean, and a time effect is the
    time mean minus the grand mean. Without a level, nothing is removed.
    ``start`` warm-starts the low-rank step.
    """
    level, unit_fe, time_fe, additive = _grid_means(grid, unit=unit, time=time, intercept=intercept)
    factors, loadings, singular_values = low_rank(grid - additive, start)
    return _Effects(
        fitted=additive + loadings @ factors.T,
        factors=factors,
        loadings=loadings,
        singular_values=singular_values,
        intercept=level,
        unit_fe=unit_fe,
        time_fe=time_fe,
    )


def _grid_means(
    grid: np.ndarray, *, unit: bool, time: bool, intercept: bool
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Grand mean, unit and time effects of a full grid, and their sum on the grid."""
    level = float(grid.mean()) if intercept else 0.0
    unit_fe = grid.mean(axis=1) - level if unit else None
    time_fe = grid.mean(axis=0) - level if time else None
    additive = np.full(grid.shape, level)
    if unit_fe is not None:
        additive += unit_fe[:, None]
    if time_fe is not None:
        additive += time_fe[None, :]
    return level, unit_fe, time_fe, additive


def _additive_effects(
    sample: Sample,
    beta: np.ndarray,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    """Intercept, α, and γ of ``Y - Xβ`` on the observed cells.

    α and γ are centered with observation counts, so on a balanced panel
    each sums to zero; the intercept carries the level.
    """
    if not intercept:
        return None, None, None
    fit = _additive_fit(sample, (sample.y - sample.X @ beta)[:, None], unit=unit, time=time)
    n_units, n_times = sample.shape
    level = float(fit.constant[0])
    unit_fe = time_fe = None
    if unit:
        alpha = fit.unit_coef[:, 0, 0]
        shift = alpha @ np.bincount(sample.cells // n_times, minlength=n_units) / sample.cells.size
        level, unit_fe = level + shift, alpha - shift
    if time:
        gamma = fit.time_coef[:, 0, 0]
        shift = gamma @ np.bincount(sample.cells % n_times, minlength=n_times) / sample.cells.size
        level, time_fe = level + shift, gamma - shift
    return level, unit_fe, time_fe
