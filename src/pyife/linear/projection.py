"""Bai's ``Z``: the regressors projected off the fitted factor model.

The least-squares fit profiles out ``Λ``, ``F`` and the additive effects. The
part of ``X`` that identifies ``β`` is ``X`` minus its projection, on the
observed cells, on the directions those nuisance parameters can move the fit
in::

    λ_i' a_t + b_i' f_t   (+ c_i with unit effects) (+ d_t with time effects)
                          (+ a constant when the level is the only effect)

On a balanced panel the residual is ``M_Λ X M_F``, which is Bai's (2009, §6)
``Z_i = M_F X_i - (1/N) Σ_k a_ik M_F X_k``. On an unbalanced panel the
projection alternates between the unit side and the time side until it
settles; on a balanced, unweighted panel the two commute and one sweep is
exact. With observation weights every regression is weighted, which gives the
``Z`` of weighted least squares.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np

from pyife.exceptions import ConvergenceWarning
from pyife.panel import PanelData

_TOL = 1e-10
_MAX_SWEEPS = 5000


def project_out_factors(
    values: np.ndarray,
    panel: PanelData,
    loadings: np.ndarray,
    factors: np.ndarray,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
) -> np.ndarray:
    """Bai's ``Z``: ``values`` minus their projection on the factor model's tangent space.

    Parameters
    ----------
    values
        Long array, ``(n_obs,)`` or ``(n_obs, K)``, in ``panel`` row order.
    panel
        The panel the factors were fitted on.
    loadings, factors
        Fitted ``Λ`` ``(N, R)`` and ``F`` ``(T, R)``.
    unit, time, intercept
        The additive effects in the model.

    Weights come from ``panel.weights``; without them every observed cell
    counts once.

    Returns
    -------
    numpy.ndarray
        Same shape as ``values``.
    """
    array = np.asarray(values, dtype=float)
    weight = panel.to_dense(np.ones(panel.n_obs) if panel.weights is None else panel.weights, 0.0)
    grid = panel.to_dense(array.reshape(panel.n_obs, -1), fill=0.0)

    steps = []
    unit_basis = with_ones(factors, unit)
    if unit_basis.shape[1]:
        steps.append(_regression(weight, unit_basis, per="unit"))
    time_basis = with_ones(loadings, time)
    if time_basis.shape[1]:
        steps.append(_regression(weight, time_basis, per="time"))
    if intercept and not (unit or time):
        observed = (weight > 0)[:, :, None]
        steps.append(lambda g: observed * (np.einsum("it,itk->k", weight, g) / weight.sum()))

    scale = max(1.0, float(np.max(np.abs(array), initial=0.0)))
    for _ in range(_MAX_SWEEPS):
        moved = 0.0
        for fit in steps:
            step = fit(grid)
            grid -= step
            moved = max(moved, float(np.max(np.abs(step), initial=0.0)))
        if moved <= _TOL * scale:
            break
    else:
        warnings.warn(
            "Projecting X off the factors did not settle; standard errors may be off.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return grid[panel.unit_codes, panel.time_codes].reshape(array.shape)


def with_ones(basis: np.ndarray, add: bool) -> np.ndarray:
    """``basis`` with a column of ones appended when ``add`` is True."""
    return np.column_stack([basis, np.ones(basis.shape[0])]) if add else basis


def _regression(
    weight: np.ndarray, basis: np.ndarray, *, per: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Weighted least-squares fit of a grid on ``basis``, one regression per unit or period.

    ``per="unit"`` regresses each unit's observed path on a ``(T, q)`` basis;
    ``per="time"`` regresses each period's observed cross section on an
    ``(N, q)`` basis. ``weight`` is zero on missing cells. The Gram matrices
    depend only on the weights, so their pseudo-inverses are computed once.
    """
    observed = (weight > 0)[:, :, None]
    if per == "unit":
        inverse = np.linalg.pinv(np.einsum("it,tq,tr->iqr", weight, basis, basis))

        def fit(grid: np.ndarray) -> np.ndarray:
            coef = inverse @ np.einsum("it,itk,tq->iqk", weight, grid, basis)
            return observed * np.einsum("tq,iqk->itk", basis, coef)

    else:
        inverse = np.linalg.pinv(np.einsum("it,iq,ir->tqr", weight, basis, basis))

        def fit(grid: np.ndarray) -> np.ndarray:
            coef = inverse @ np.einsum("it,itk,iq->tqk", weight, grid, basis)
            return observed * np.einsum("iq,tqk->itk", basis, coef)

    return fit
