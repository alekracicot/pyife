"""Diagnostics for the estimated factors and loadings.

Functions
---------
factor_standard_errors
    Pointwise standard errors of each ``f̂_t`` and ``λ̂_i`` (Bai 2003).
varimax
    Varimax rotation of the loadings, with the factors rotated to match.
observed_factor_r2
    How well observed series and the estimated factors explain each other
    (Bai and Ng 2006).

References
----------
Bai, J. (2003). Inferential theory for factor models of large dimensions.
Econometrica, 71(1), 135-171.

Bai, J. (2009). Panel data models with interactive fixed effects.
Econometrica, 77(4), 1229-1279.

Bai, J., and Ng, S. (2006). Evaluating latent and observed factors in
macroeconomics and finance. Journal of Econometrics, 131(1-2), 507-537.

Kaiser, H. F. (1958). The varimax criterion for analytic rotation in
factor analysis. Psychometrika, 23(3), 187-200.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from pyife.exceptions import ConvergenceWarning

if TYPE_CHECKING:
    from pyife.results import IFEResults

__all__ = ["ObservedFactorR2", "factor_standard_errors", "observed_factor_r2", "varimax"]


def factor_standard_errors(results: IFEResults) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Heteroskedasticity-robust standard errors of ``f̂_t`` and ``λ̂_i``.

    Bai (2003, Theorems 1 and 2), using the observed cells only. For period
    ``t`` with ``N_t`` observed units, and unit ``i`` with ``T_i`` observed
    periods,

    ``Var(f̂_t) = (1/N_t) (Λ'Λ/N)^{-1} Γ_t (Λ'Λ/N)^{-1}``,
    ``Γ_t = (1/N_t) Σ_i λ_i λ_i' ε̂_it²``,

    ``Var(λ̂_i) = (1/T_i) (F'F/T)^{-1} Φ_i (F'F/T)^{-1}``,
    ``Φ_i = (1/T_i) Σ_t f_t f_t' ε̂_it²``,

    where the sums run over observed cells. ``Λ'Λ/N`` is the loadings Gram
    over all units, not only those observed at ``t``; ``F'F/T = I`` by the
    normalization.

    The factors are identified only up to a rotation ``H``, and these
    results hold for ``f̂_t - H'f_t``: read them as pointwise bands on the
    estimated, normalized factors, not on any one true factor. The
    estimation error in ``β̂`` is ignored, which does not matter
    asymptotically (Bai 2009, Remark 5).

    Parameters
    ----------
    results
        A fitted model with ``n_factors >= 1``.

    Returns
    -------
    factors : pandas.DataFrame
        Standard errors of ``F̂``, labeled like ``results.factors_frame()``.
    loadings : pandas.DataFrame
        Standard errors of ``Λ̂``, labeled like ``results.loadings_frame()``.

    Raises
    ------
    ValueError
        If the model has no factors.
    """
    _require_factors(results)
    panel = results.panel
    factors, loadings = results.factors, results.loadings
    squared = results.resid**2
    factor_se = _sandwich_se(
        gram=loadings.T @ loadings / panel.n_units,
        vectors=loadings[panel.unit_codes],
        weights=squared,
        groups=panel.time_codes,
        n_groups=panel.n_times,
    )
    loading_se = _sandwich_se(
        gram=factors.T @ factors / panel.n_times,
        vectors=factors[panel.time_codes],
        weights=squared,
        groups=panel.unit_codes,
        n_groups=panel.n_units,
    )
    factor_frame = results.factors_frame()
    loading_frame = results.loadings_frame()
    return (
        pd.DataFrame(factor_se, index=factor_frame.index, columns=factor_frame.columns),
        pd.DataFrame(loading_se, index=loading_frame.index, columns=loading_frame.columns),
    )


def _sandwich_se(
    gram: np.ndarray,
    vectors: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Square root of the diagonal of ``(1/n_g²) A (Σ_g v v' w) A`` per group ``g``.

    ``A`` is the inverse of ``gram``, ``v`` the rows of ``vectors``, ``w``
    the matching ``weights``, and ``n_g`` the number of rows in group ``g``.
    """
    inverse = np.linalg.inv(gram)
    meat = np.zeros((n_groups, gram.shape[0], gram.shape[0]))
    np.add.at(meat, groups, np.einsum("na,nb,n->nab", vectors, vectors, weights))
    count = np.bincount(groups, minlength=n_groups)
    variance = np.einsum("ra,gab,rb->gr", inverse, meat, inverse) / count[:, None] ** 2
    return np.sqrt(variance)


def varimax(
    results: IFEResults, max_iter: int = 500, tol: float = 1e-8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Varimax rotation of the loadings, with the factors rotated to match.

    Finds the orthogonal ``Q`` that maximizes the variance of the squared
    loadings in each column of ``Λ Q`` (Kaiser 1958), by the standard
    SVD iteration, without row normalization. The factors become ``F Q``,
    so ``Λ F'`` and ``F'F/T = I`` are unchanged. Rotated factors are often
    easier to name, since each unit tends to load on few of them.

    Parameters
    ----------
    results
        A fitted model.
    max_iter
        Maximum number of iterations.
    tol
        Stop when the criterion grows by less than this fraction.

    Returns
    -------
    loadings : pandas.DataFrame
        ``Λ Q``, labeled like ``results.loadings_frame()``.
    factors : pandas.DataFrame
        ``F Q``, labeled like ``results.factors_frame()``.

    Warns
    -----
    ConvergenceWarning
        If the criterion is still growing after ``max_iter`` iterations.
    """
    loadings, factors = results.loadings_frame(), results.factors_frame()
    if results.n_factors <= 1:
        return loadings, factors
    rotation = _varimax_rotation(loadings.to_numpy(), max_iter, tol)
    return (
        pd.DataFrame(
            loadings.to_numpy() @ rotation, index=loadings.index, columns=loadings.columns
        ),
        pd.DataFrame(factors.to_numpy() @ rotation, index=factors.index, columns=factors.columns),
    )


def _varimax_rotation(loadings: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
    """Orthogonal ``Q`` that maximizes the varimax criterion of ``loadings @ Q``."""
    n_units, n_factors = loadings.shape
    rotation = np.eye(n_factors)
    criterion = 0.0
    for n_iter in range(max_iter):
        rotated = loadings @ rotation
        target = rotated**3 - rotated * (rotated**2).sum(axis=0) / n_units
        left, values, right = np.linalg.svd(loadings.T @ target)
        rotation = left @ right
        previous, criterion = criterion, values.sum()
        if previous > 0 and criterion < previous * (1 + tol):
            return rotation
    warnings.warn(
        f"varimax did not converge in {max_iter} iterations; raise max_iter.",
        ConvergenceWarning,
        stacklevel=3,
    )
    return rotation


@dataclass(frozen=True)
class ObservedFactorR2:
    """R² between observed series and the estimated factors.

    Parameters
    ----------
    observed
        For each observed series, the R² of regressing it on a constant and
        all ``R`` estimated factors. Invariant to the rotation of the factors.
    factors
        For each estimated factor ``f1 .. fR``, the R² of regressing it on a
        constant and all observed series.
    periods
        The periods used, in panel order.
    """

    observed: pd.Series
    factors: pd.Series
    periods: pd.Index


def observed_factor_r2(results: IFEResults, series: pd.DataFrame) -> ObservedFactorR2:
    """Check how well observed series match the space of the estimated factors.

    Bai and Ng (2006) ask whether an observed variable is one of the latent
    factors. An R² near one for a series means it lies in the factor space;
    since the space is what the model identifies, this R² does not depend on
    the rotation of ``F̂``. An R² near one for a factor means the observed
    series together span it.

    Parameters
    ----------
    results
        A fitted model with ``n_factors >= 1``.
    series
        One column per observed variable, indexed by period labels from
        ``results.panel.times``. Labels that are not panel periods are
        ignored, and rows with any missing value are dropped.

    Returns
    -------
    ObservedFactorR2
        R² per observed series and per estimated factor, and the periods used.

    Raises
    ------
    ValueError
        If the model has no factors, ``series`` shares no complete period with
        the panel, or there are too few periods to fit the regressions.
    """
    _require_factors(results)
    factors = results.factors_frame()
    series = series.dropna()
    periods = factors.index[factors.index.isin(series.index)]
    if periods.empty:
        raise ValueError(
            "series has no complete rows on the panel's periods; index it by "
            "labels from results.panel.times"
        )
    factors, series = factors.loc[periods], series.loc[periods]
    needed = max(factors.shape[1], series.shape[1]) + 2
    if periods.size < needed:
        raise ValueError(f"Need at least {needed} common periods, got {periods.size}")
    return ObservedFactorR2(
        observed=_r2(series, factors.to_numpy()),
        factors=_r2(factors, series.to_numpy()),
        periods=periods,
    )


def _r2(outcomes: pd.DataFrame, regressors: np.ndarray) -> pd.Series:
    """R² of each column of ``outcomes`` on a constant and ``regressors``."""
    design = np.column_stack([np.ones(len(regressors)), regressors])
    values = outcomes.to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ coef
    centered = values - values.mean(axis=0)
    r2 = 1.0 - (resid**2).sum(axis=0) / (centered**2).sum(axis=0)
    return pd.Series(r2, index=outcomes.columns, name="r2")


def _require_factors(results: IFEResults) -> None:
    if results.n_factors == 0:
        raise ValueError("The model has no factors (n_factors=0)")
