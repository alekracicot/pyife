"""Analytic bias corrections for the linear least-squares estimator.

The corrected estimator is ``β† = β̂ + D̂⁻¹ (b/N + c/T + b₁/T)`` with
``D̂ = Z'Z / NT`` (Bai's ``Z``, from :mod:`pyife.linear.projection`):

- ``b`` — heteroskedasticity across units: Bai (2009, §7, eq. 23), term
  ``-B``; Su, Wang & Wang (2025, Thm 4.1 and §4.2), ``-(b₃ + b₅)``.
- ``c`` — heteroskedasticity over time: Bai eq. (24), term ``-C``; SWW
  ``-(b₄ + b₆)``. With ``lags > 0`` the error covariance over time gets a
  Bartlett kernel (Bai Remark 6).
- ``b₁`` — predetermined regressors: Moon & Weidner (2017, §4.3,
  Definition 1 and Corollary 4.5), term ``B̂₁``; SWW ``-b₂``.

SWW write the terms for unbalanced panels; with every cell observed they
equal Bai's and Moon & Weidner's (SWW Remark 4.2), so one code path covers
both. Additive effects enter the bases as known columns of ones: ``(f_t, 1)``
for the unit-specific parameters ``(λ_i, α_i)`` and ``(λ_i, 1)`` for the
time-specific parameters ``(f_t, γ_t)``.
"""

from __future__ import annotations

import numpy as np

from pyife.linear.projection import with_ones
from pyife.panel import PanelData


def analytic_bias_correction(
    panel: PanelData,
    beta: np.ndarray,
    loadings: np.ndarray,
    factors: np.ndarray,
    resid: np.ndarray,
    z: np.ndarray,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
    lags: int = 0,
    dynamic: bool = False,
) -> np.ndarray:
    """Bias-corrected ``β† = β̂ + D̂⁻¹ (b/N + c/T + b₁/T)``, with ``D̂ = Z'Z / NT``.

    Works on balanced and unbalanced panels. ``X`` enters within-transformed
    when the model has additive effects (Bai 2009, §8). See
    :func:`bias_numerators` for ``b``, ``c`` and ``b₁``.

    Parameters
    ----------
    panel
        The panel the model was fitted on.
    beta, loadings, factors, resid
        The fit: ``β̂`` ``(K,)``, ``Λ`` ``(N, R)``, ``F`` ``(T, R)``, and the
        residuals in ``panel`` row order.
    z
        Bai's ``Z``, ``(n_obs, K)``.
    unit, time, intercept
        The additive effects in the model.
    lags
        Bartlett lags for serial correlation in ``c`` (0: none), and the
        truncation ``max(lags, 1)`` of ``b₁``.
    dynamic
        Add Moon & Weidner's ``b₁`` for predetermined regressors.

    Returns
    -------
    numpy.ndarray
        ``β†``, shape ``(K,)``.
    """
    if beta.size == 0 or factors.shape[1] == 0:
        return beta.copy()
    covariates = panel.X
    if intercept or unit or time:
        covariates = panel.demean(covariates, unit=unit, time=time, intercept=True)
    x = panel.to_dense(np.asarray(covariates, dtype=float), fill=0.0)
    e = panel.to_dense(np.asarray(resid, dtype=float), fill=0.0)
    b, c, b1 = bias_numerators(
        x,
        e,
        panel.observation_mask(),
        loadings,
        factors,
        unit=unit,
        time=time,
        constant=intercept and not (unit or time),
        lags=lags,
        dynamic=dynamic,
    )
    n_units, n_times = panel.n_units, panel.n_times
    z = np.asarray(z, dtype=float).reshape(panel.n_obs, -1)
    d = z.T @ z / (n_units * n_times)
    return beta + np.linalg.solve(d, b / n_units + c / n_times + b1 / n_times)


def bias_numerators(
    x: np.ndarray,
    e: np.ndarray,
    mask: np.ndarray,
    loadings: np.ndarray,
    factors: np.ndarray,
    *,
    unit: bool = False,
    time: bool = False,
    constant: bool = False,
    lags: int = 0,
    dynamic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(b, c, b₁)``, the vectors inside the bias terms, before ``D̂⁻¹``.

    Write ``d_it`` for the observation mask, ``g_t = (f_t, 1)`` and
    ``h_i = (λ_i, 1)`` for the unit-side and time-side bases (the ones only
    with unit or time effects), ``G_i = Σ_t d_it g_t g_t'`` and
    ``H_t = Σ_i d_it h_i h_i'``. Project each regressor on the tangent space
    of the fit (SWW eq. 4.3)::

        x_it ≈ δ_i' g_t + ω_t' h_i  (+ μ when ``constant``)

    and let ``δ*_i`` be the part of ``δ_i`` on ``f_t`` (zero on the ones) and
    ``ω*_t`` the part of ``ω_t`` on ``λ_i``. ``M_{Λ,t} δ*`` is the residual
    of ``δ*_j`` regressed on ``h_j`` over the units seen at ``t``;
    ``M_{F,i} ω*`` the residual of ``ω*_s`` on ``g_s`` over the periods
    of unit ``i``. Then, with ``k_ℓ = 1 - |ℓ|/(lags + 1)``::

        b  = (1/T) Σ_it  e_it² (M_{Λ,t} δ*)_i' H_t⁻¹ h_i              (SWW b₃ + b₅)
        c  = (1/N) Σ_i Σ_{|s-t|≤lags} k_{s-t} e_it e_is (M_{F,i} ω*)_t' G_i⁻¹ g_s
                                                                      (SWW b₄ + b₆)
        b₁ = (1/N) Σ_i Σ_{0<s-t≤M} e_it x_is g_t' G_i⁻¹ g_s,  M = max(lags, 1)
                                                                      (SWW b₂)

    ``b₁`` is zero unless ``dynamic``. On a balanced panel ``b`` and ``c``
    are Bai's (2009) eq. (23)–(24) numerators, ``c`` with ``lags > 0`` is
    his Remark 6 with ``Ω̂_ts = k_{s-t} (1/N) Σ_i e_it e_is``, and ``b₁`` is
    Moon & Weidner's (2017) ``B̂₁``. These are SWW's ``-b̂_l`` (§4.2) times
    ``√NT/T`` or ``√NT/N``; their sign convention for ``L⁻¹`` is negative.
    SWW truncate the serial terms with a flat kernel; ``c`` uses Bartlett
    weights, as xtife does with ``L_T = lags + 1``.

    Parameters
    ----------
    x
        Regressors ``(N, T, K)``, zero at unobserved cells.
    e
        Residuals ``(N, T)``, zero at unobserved cells.
    mask
        Observed cells ``(N, T)``.
    loadings, factors
        ``Λ`` ``(N, R)`` and ``F`` ``(T, R)``.
    unit, time, constant
        Additive unit effects, time effects, and a lone intercept.
    lags
        Bartlett lags in ``c``, and the truncation of ``b₁``.
    dynamic
        Compute ``b₁``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(b, c, b₁)``, each ``(K,)``.
    """
    if lags < 0:
        raise ValueError(f"lags must be non-negative, got {lags}.")
    mask = np.asarray(mask, dtype=float)
    n_units, n_times, n_cov = x.shape
    n_factors = factors.shape[1]
    unit_basis = with_ones(factors, unit)
    time_basis = with_ones(loadings, time)
    unit_inverse = _inverse_grams(mask, unit_basis)
    time_inverse = _inverse_grams(mask.T, time_basis)
    delta, omega = _tangent_coefficients(
        x, mask, unit_basis, time_basis, unit_inverse, constant=constant
    )
    delta_f = _pad(delta[:, :n_factors], time_basis.shape[1])
    omega_l = _pad(omega[:, :n_factors], unit_basis.shape[1])

    # H_t⁻¹ h_i and G_i⁻¹ g_t: the leverage directions, (N, T, q).
    time_lever = np.einsum("tab,ib->ita", time_inverse, time_basis)
    unit_lever = np.einsum("iab,tb->ita", unit_inverse, unit_basis)

    coef = np.einsum("jt,jta,jbk->tabk", mask, time_lever, delta_f)
    delta_resid = delta_f[:, None] - np.einsum("tabk,ia->itbk", coef, time_basis)
    b = np.einsum("it,itak,ita->k", e**2, delta_resid, time_lever) / n_times

    coef = np.einsum("is,isa,sbk->iabk", mask, unit_lever, omega_l)
    omega_resid = omega_l[None] - np.einsum("iabk,ta->itbk", coef, unit_basis)
    c = np.zeros(n_cov)
    for lag in range(-lags, lags + 1):
        t, s = _lag_slices(n_times, lag)
        weight = 1.0 - abs(lag) / (lags + 1)
        products = e[:, t] * e[:, s]
        c += weight * np.einsum("it,itak,ita->k", products, omega_resid[:, t], unit_lever[:, s])
    c /= n_units

    b1 = np.zeros(n_cov)
    if dynamic:
        for lag in range(1, max(lags, 1) + 1):
            t, s = _lag_slices(n_times, lag)
            hat = np.einsum("ta,ita->it", unit_basis[t], unit_lever[:, s])
            b1 += np.einsum("it,it,itk->k", e[:, t], hat, x[:, s])
        b1 /= n_units
    return b, c, b1


def _tangent_coefficients(
    x: np.ndarray,
    mask: np.ndarray,
    unit_basis: np.ndarray,
    time_basis: np.ndarray,
    unit_inverse: np.ndarray,
    *,
    constant: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares ``x_it ≈ δ_i' g_t + ω_t' h_i (+ μ)`` on the observed cells.

    Profiles out ``δ_i`` unit by unit and solves the normal equations for
    ``(ω, μ)`` directly, so the fit is exact. ``(δ, ω)`` is identified only
    up to moves that leave the fit unchanged (e.g. ``δ_i + A λ_i``,
    ``ω_t - A' f_t``); the bias terms do not depend on the choice, so the
    minimum-norm solution is used.

    Returns
    -------
    tuple of numpy.ndarray
        ``δ`` ``(N, q_unit, K)`` and ``ω`` ``(T, q_time, K)``.
    """
    n_units, n_times, n_cov = x.shape
    n_time_coef = time_basis.shape[1]
    size = n_times * n_time_coef + constant
    gram = np.zeros((size, size))
    rhs = np.zeros((size, n_cov))

    def design_of(i: int, seen: np.ndarray) -> np.ndarray:
        # Rebuilt on use: keeping all N designs would take N·T²·q memory.
        design = np.kron(np.eye(n_times)[seen], time_basis[i])
        return np.column_stack([design, np.ones(design.shape[0])]) if constant else design

    for i in range(n_units):
        seen = mask[i] > 0
        basis = unit_basis[seen]
        resid_maker = np.eye(basis.shape[0]) - basis @ unit_inverse[i] @ basis.T
        design = design_of(i, seen)
        gram += design.T @ resid_maker @ design
        rhs += design.T @ resid_maker @ x[i, seen]
    solution = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    delta = np.zeros((n_units, unit_basis.shape[1], n_cov))
    for i in range(n_units):
        seen = mask[i] > 0
        left = x[i, seen] - design_of(i, seen) @ solution
        delta[i] = unit_inverse[i] @ unit_basis[seen].T @ left
    omega = solution[: n_times * n_time_coef].reshape(n_times, n_time_coef, n_cov)
    return delta, omega


def _inverse_grams(mask: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``(Σ_s mask_js b_s b_s')⁻¹`` for each row ``j`` of ``mask``, ``(J, q, q)``."""
    return np.linalg.pinv(np.einsum("js,sa,sb->jab", mask, basis, basis))


def _pad(coef: np.ndarray, width: int) -> np.ndarray:
    """Pad axis 1 of ``coef`` with zeros up to ``width`` (the ones columns)."""
    extra = width - coef.shape[1]
    return np.pad(coef, ((0, 0), (0, extra), (0, 0))) if extra else coef


def _lag_slices(n_times: int, lag: int) -> tuple[slice, slice]:
    """Slices ``t`` and ``s = t + lag`` over the periods where both exist."""
    if lag >= 0:
        return slice(0, n_times - lag), slice(lag, n_times)
    return slice(-lag, n_times), slice(0, n_times + lag)
