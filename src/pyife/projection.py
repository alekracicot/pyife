"""Project values off additive effects and factors, on the observed cells.

One kernel serves three uses. Each fits, by weighted least squares over the
cells with positive weight,

    x_it ≈ δ_i' g_t + ω_t' h_i  (+ μ)

with a unit-side basis ``g_t`` and a time-side basis ``h_i``, and returns the
residual and the coefficients:

* the within transform: ``g_t = 1`` (unit effects), ``h_i = 1`` (time
  effects), or only ``μ`` (a grand mean);
* Bai's (2009, §6) ``Z``: ``g_t = (f_t, 1)`` and ``h_i = (λ_i, 1)``, the
  directions the factor model can move the fit in;
* the bias correction's tangent fit (Su, Wang & Wang 2025, eq. 4.3), which
  uses the coefficients ``δ`` and ``ω`` of that same fit.

The fit alternates one regression per unit on ``g`` and one per period on
``h`` until the residual settles (alternating projections). On a balanced,
unweighted panel the two sides commute and one sweep is exact. The
coefficients are identified only up to moves that leave the fit unchanged
(for example ``δ_i + A λ_i`` with ``ω_t - A' f_t``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOL = 1e-10
MAX_SWEEPS = 5000


@dataclass(frozen=True)
class Projection:
    """Result of :func:`project_out`.

    ``resid`` is ``(N, T, K)`` and zero on unobserved cells. ``unit_coef``
    is ``δ``, ``(N, q, K)``; ``time_coef`` is ``ω``, ``(T, p, K)``;
    ``constant`` is ``μ``, ``(K,)``, zero unless asked for.
    """

    resid: np.ndarray
    unit_coef: np.ndarray
    time_coef: np.ndarray
    constant: np.ndarray
    converged: bool


def project_out(
    values: np.ndarray,
    weight: np.ndarray,
    unit_basis: np.ndarray,
    time_basis: np.ndarray,
    *,
    constant: bool = False,
    tol: float = TOL,
    max_sweeps: int = MAX_SWEEPS,
) -> Projection:
    """Residual of ``values`` on ``δ_i' g_t + ω_t' h_i (+ μ)``, and the coefficients.

    Parameters
    ----------
    values
        ``(N, T, K)``. Unobserved cells are ignored.
    weight
        ``(N, T)`` weights, zero on unobserved cells.
    unit_basis
        ``g``, ``(T, q)``; ``q = 0`` leaves out the unit side.
    time_basis
        ``h``, ``(N, p)``; ``p = 0`` leaves out the time side.
    constant
        Also fit a common ``μ``.
    tol
        Stop when a sweep moves no residual by more than ``tol`` times the
        largest ``|values|`` (at least 1).
    max_sweeps
        Most sweeps before giving up; ``converged`` is then False.

    Returns
    -------
    Projection
        The residual, ``δ``, ``ω``, ``μ``, and whether it settled.
    """
    observed = weight > 0
    resid = np.where(observed[:, :, None], values, 0.0)
    n_units, n_times, k = resid.shape
    unit_coef = np.zeros((n_units, unit_basis.shape[1], k))
    time_coef = np.zeros((n_times, time_basis.shape[1], k))
    level = np.zeros(k)
    unit_inverse = inverse_grams(weight, unit_basis)
    time_inverse = inverse_grams(weight.T, time_basis)
    scale = max(1.0, float(np.max(np.abs(resid), initial=0.0)))

    for _ in range(max_sweeps):
        moved = 0.0
        if unit_basis.shape[1]:
            coef, fit = _regress_rows(resid, weight, unit_basis, unit_inverse)
            resid -= fit
            unit_coef += coef
            moved = max(moved, float(np.max(np.abs(fit), initial=0.0)))
        if time_basis.shape[1]:
            coef, fit = _regress_rows(resid.transpose(1, 0, 2), weight.T, time_basis, time_inverse)
            resid -= fit.transpose(1, 0, 2)
            time_coef += coef
            moved = max(moved, float(np.max(np.abs(fit), initial=0.0)))
        if constant:
            mean = np.einsum("it,itk->k", weight, resid) / weight.sum()
            resid -= observed[:, :, None] * mean
            level += mean
            moved = max(moved, float(np.max(np.abs(mean), initial=0.0)))
        if moved <= tol * scale:
            return Projection(resid, unit_coef, time_coef, level, True)
    return Projection(resid, unit_coef, time_coef, level, False)


def with_ones(basis: np.ndarray, add: bool) -> np.ndarray:
    """``basis`` with a column of ones appended when ``add`` is True."""
    return np.column_stack([basis, np.ones(basis.shape[0])]) if add else basis


def inverse_grams(weight: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``(Σ_s w_js b_s b_s')⁺`` for each row ``j`` of ``weight``, ``(J, q, q)``."""
    return np.linalg.pinv(np.einsum("js,sa,sb->jab", weight, basis, basis))


def _regress_rows(
    values: np.ndarray, weight: np.ndarray, basis: np.ndarray, inverse: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted regression of each row of ``values`` ``(J, S, K)`` on ``basis`` ``(S, q)``.

    Returns the coefficients ``(J, q, K)`` and the fit ``(J, S, K)``, zero
    where ``weight`` is zero. ``inverse`` holds each row's inverse Gram.
    """
    coef = inverse @ np.einsum("js,jsk,sq->jqk", weight, values, basis)
    fit = (weight > 0)[:, :, None] * np.einsum("sq,jqk->jsk", basis, coef)
    return coef, fit
