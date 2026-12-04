"""Linear interactive fixed effects estimator.

Bai (2009) least squares, solved in :mod:`pyife.linear.solver`. Its scores
use Bai's ``Z`` (:func:`bai_z`), the shared :mod:`pyife.covariance` turns
them into any covariance, and :mod:`pyife.linear.bias` holds the analytic
bias corrections. See ``docs/linear_ife.md``.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from pyife.covariance import CovType, check_cov_type
from pyife.exceptions import ConvergenceWarning
from pyife.linear.bias import analytic_bias_correction, identifying_spread
from pyife.linear.solver import (
    LSFit,
    Sample,
    iterative_least_squares,
    nuclear_norm_regression,
)
from pyife.panel import PanelData
from pyife.projection import project_out, with_ones
from pyife.resampling import split_panel_jackknife
from pyife.results import IFEResults

BiasCorrection = Literal["analytic", "dynamic", "jackknife"]
Start = Literal["best", "ols", "zero", "nuclear"]
_BIAS_CORRECTIONS = ("analytic", "dynamic", "jackknife")
_STARTS = ("best", "ols", "zero", "nuclear")
# Fewest effective units or periods behind a β for a bias correction. Net of
# time effects, a unit-specific control is that unit against the reference
# unit: at most 2. Pairs of units give about 4 (2.4 at least in 200 draws of
# the pair_trends benchmark), groups of four about 8.
_MIN_SPREAD = 2.2


@dataclass(frozen=True, eq=False)
class LinearIFE:
    """Linear panel regression with interactive fixed effects.

    The model is::

        Y_it = μ + X_it' β + α_i + γ_t + λ_i' f_t + ε_it

    on the observed cells. Each additive term is included only when its flag
    is set. The intercept is a flag, not a column of ones in ``X``: a constant
    regressor is not identified next to the factors (Bai 2009, §4).

    The model holds settings only. :meth:`fit` returns an
    :class:`~pyife.results.IFEResults` and changes nothing on the model; use
    :func:`dataclasses.replace` for a copy with other settings.

    Parameters
    ----------
    n_factors
        Number of interactive factors ``R``. ``0`` gives pooled OLS, or the
        within estimator when additive effects are on.
    intercept, additive_unit_fe, additive_time_fe
        Include ``μ``, ``α_i``, ``γ_t``. Unit or time effects contain ``μ``.
    cov_type, cov_kwds
        Covariance of ``β̂``, as in statsmodels: ``"nonrobust"``, ``"HC0"``,
        ``"HC1"``, ``"cluster"`` (``groups=``), ``"hac-panel"``,
        ``"hac-groupsum"`` (``maxlags=``), or ``"bootstrap"`` (``reps=``).
        None skips it. See :mod:`pyife.covariance`.
    bias_correction
        ``"analytic"`` (Bai 2009 §7; Su, Wang & Wang 2025 on unbalanced
        panels), ``"dynamic"`` (adds Moon & Weidner 2017's term for
        predetermined regressors such as a lagged outcome), ``"jackknife"``
        (split panel), or None. The analytic forms do not take weights.
    bias_lags
        Lags of serial correlation in the analytic correction (Bai 2009,
        Remark 6), and the truncation of the dynamic term. 0 assumes none.
    start
        Starting ``β``: ``"ols"`` (pooled least squares), ``"zero"`` (factors
        of ``Y`` first), ``"best"`` (both, keep the lower SSR), ``"nuclear"``
        (nuclear norm regression, Moon & Weidner 2018), or an array. The
        objective is not convex; ``"best"`` avoids the local optimum pooled
        OLS falls into when ``X`` loads heavily on the factors, and
        ``"nuclear"`` does not (``docs/linear_ife.md`` §2.5). The nuclear
        start ignores weights.
    max_iter
        Maximum number of solver sweeps (one ``β`` update each, counting
        SQUAREM's extrapolated sweeps).
    tol
        Stop when a sweep moves no entry of the solver state by more than
        ``tol``: ``β`` and the fitted values on the unweighted paths, ``β``
        and the factors on the weighted path (``docs/linear_ife.md`` §2.5).
        Absolute, in the units of ``Y`` and ``β``.
    random_state
        Default seed for ``cov_type="bootstrap"``.

    Examples
    --------
    >>> model = LinearIFE(2, cov_type="cluster", cov_kwds={"groups": "route"})
    >>> fit = model.fit(panel)  # doctest: +SKIP
    >>> print(fit.summary())  # doctest: +SKIP
    """

    n_factors: int = 1
    _: KW_ONLY
    intercept: bool = True
    additive_unit_fe: bool = False
    additive_time_fe: bool = False
    cov_type: CovType | None = "nonrobust"
    cov_kwds: Mapping[str, Any] | None = field(default_factory=dict)
    bias_correction: BiasCorrection | None = None
    bias_lags: int = 0
    start: Start | np.ndarray = "best"
    max_iter: int = 1000
    tol: float = 1e-8
    random_state: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cov_kwds", dict(self.cov_kwds or {}))
        if self.n_factors < 0:
            raise ValueError("n_factors must be >= 0")
        if self.cov_type is not None:
            check_cov_type(self.cov_type, self.cov_kwds)
        if self.bias_correction not in (None, *_BIAS_CORRECTIONS):
            raise ValueError(
                f"Unknown bias_correction {self.bias_correction!r}. "
                f"Expected one of {_BIAS_CORRECTIONS} or None."
            )
        if self.bias_lags < 0:
            raise ValueError("bias_lags must be >= 0")
        if isinstance(self.start, str) and self.start not in _STARTS:
            raise ValueError(
                f"Unknown start: {self.start!r}. Expected one of {_STARTS} or an array."
            )
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if self.tol <= 0:
            raise ValueError("tol must be positive")

    def fit(self, panel: PanelData) -> IFEResults:
        """Fit the model on ``panel``.

        A weight column in the panel gives weighted least squares.

        Raises
        ------
        ValueError
            If a covariate is collinear with the others or absorbed by the
            additive effects, so its ``β`` is not identified.
        """
        self._check_identified(panel)
        solution = self._solve(panel)
        if not solution.converged:
            warnings.warn(
                f"LinearIFE did not converge in {self.max_iter} iterations; "
                "raise max_iter or loosen tol.",
                ConvergenceWarning,
                stacklevel=2,
            )
        results = IFEResults(
            params=pd.Series(solution.beta, index=list(panel.spec.covariates), dtype=float),
            resid=solution.resid,
            loadings=solution.loadings,
            factors=solution.factors,
            model=self,
            panel=panel,
            df_resid=self.df_resid(panel),
            intercept=solution.intercept,
            unit_fe=solution.unit_fe,
            time_fe=solution.time_fe,
            singular_values=solution.singular_values,
            n_iter=solution.n_iter,
            converged=solution.converged,
        )
        if self.bias_correction is not None:
            results = self._bias_corrected(results)
        if self.cov_type is not None:
            results = results.get_robustcov_results(self.cov_type, **self.cov_kwds)
        return results

    def scores_and_bread(self, results: IFEResults) -> tuple[np.ndarray, np.ndarray] | None:
        """``w_it z_it ε̂_it`` and ``(Z'WZ)⁻¹``, with Bai's ``Z`` (``w = 1`` unweighted).

        Returns None when ``β`` has no covariance (``K = 0`` or a singular bread).
        """
        if results.params.size == 0:
            return None
        z, weights = self._z(results), results.weights
        try:
            bread = np.linalg.inv(z.T @ (weights[:, None] * z))
        except np.linalg.LinAlgError:
            return None
        return z * (weights * results.resid)[:, None], bread

    def df_resid(self, panel: PanelData) -> int:
        """Observations minus every estimated parameter.

        One per slope, ``R(N+T-R)`` for the factors, one for the level, and
        ``N-1`` / ``T-1`` for unit / time effects. Unit effects take the mean
        of each factor (``ι'F = 0``) and time effects the mean of each loading
        (``ι'Λ = 0``), so each gives ``R`` back. This is the dimension of the
        space ``Z`` is projected off (``docs/linear_ife.md`` §3.1).
        """
        n_units, n_times, r = panel.n_units, panel.n_times, self.n_factors
        unit, time = self.additive_unit_fe, self.additive_time_fe
        level = int(self.intercept or unit or time)
        additive = (n_units - 1 - r) * unit + (n_times - 1 - r) * time
        return panel.n_obs - panel.n_covariates - r * (n_units + n_times - r) - level - additive

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _effects(self) -> dict[str, bool]:
        return {
            "unit": self.additive_unit_fe,
            "time": self.additive_time_fe,
            "intercept": self.intercept,
        }

    def _within(self, panel: PanelData, values: np.ndarray) -> np.ndarray:
        """``values`` with the model's additive effects swept out (Bai 2009, §8)."""
        if not (self.intercept or self.additive_unit_fe or self.additive_time_fe):
            return values
        unit, time = self.additive_unit_fe, self.additive_time_fe
        return panel.demean(values, unit=unit, time=time, intercept=True)

    def _check_identified(self, panel: PanelData) -> None:
        """Raise when ``X``, after the within transform, has deficient column rank.

        Least squares would give such a ``β`` an arbitrary value and an
        infinite standard error. Columns are scaled to unit norm first, so
        the check does not depend on their units. A covariate absorbed by
        the factors (Bai 2009, §4) is not caught here.
        """
        if panel.n_covariates == 0:
            return
        norms = np.linalg.norm(panel.X, axis=0)
        scaled = self._within(panel, panel.X) / np.where(norms > 0, norms, 1.0)
        names = list(panel.spec.covariates)
        gone = np.linalg.norm(scaled, axis=0) < 1e-10
        absorbed = [name for name, out in zip(names, gone, strict=True) if out]
        if absorbed:
            raise ValueError(
                f"Covariates {absorbed} are constant within the additive effects "
                "(or all zero), so their β is not identified. Drop them."
            )
        if np.linalg.svd(scaled, compute_uv=False)[-1] < 1e-10:
            raise ValueError(
                f"Covariates {names} are collinear after the within transform; "
                "drop the redundant ones."
            )

    def _solve(self, panel: PanelData) -> LSFit:
        """Run the solver from each start and keep the lowest (weighted) SSR."""
        sample = Sample(panel.y, panel.X, panel.cells, panel.shape, panel.weights)
        if not isinstance(self.start, str):
            starts = [np.asarray(self.start, dtype=float)]
        elif not (self.n_factors and panel.n_covariates):
            starts = [None]  # nothing to choose between
        elif self.start == "nuclear":
            nuclear = nuclear_norm_regression(
                sample, **self._effects(), tol=self.tol, max_iter=self.max_iter
            )
            starts = [nuclear.beta]
        else:
            zero = np.zeros(panel.n_covariates)
            starts = {"ols": [None], "zero": [zero], "best": [None, zero]}[self.start]
        weights = np.ones(panel.n_obs) if panel.weights is None else panel.weights
        fits = [
            iterative_least_squares(
                sample,
                n_factors=self.n_factors,
                **self._effects(),
                tol=self.tol,
                max_iter=self.max_iter,
                start=start,
            )
            for start in starts
        ]
        return min(fits, key=lambda fit: float(weights @ fit.resid**2))

    def _z(self, results: IFEResults) -> np.ndarray:
        return bai_z(
            results.panel.X, results.panel, results.loadings, results.factors, **self._effects()
        )

    def _check_spread(self, results: IFEResults) -> None:
        """Raise when a ``β`` is identified by too few units or periods to bias-correct."""
        panel = results.panel
        z = self._z(results) * np.sqrt(results.weights)[:, None]
        units, periods = identifying_spread(z, panel.unit_codes, panel.time_codes, panel.shape)
        narrow = [
            name
            for name, n_units, n_times in zip(results.params.index, units, periods, strict=True)
            if min(n_units, n_times) < _MIN_SPREAD
        ]
        if narrow:
            more = f" and {len(narrow) - 3} more" if len(narrow) > 3 else ""
            raise ValueError(
                f"bias_correction={self.bias_correction!r} needs every β identified by many "
                f"units and periods, but {narrow[:3]}{more} rest on fewer than "
                f"{_MIN_SPREAD:g}. Unit- or period-specific controls, such as unit trends, "
                "are incidental parameters the correction does not cover. Fit without a "
                "bias correction, or project those controls out of Y and X first."
            )

    def _bias_corrected(self, results: IFEResults) -> IFEResults:
        if self.n_factors or self.bias_correction == "jackknife":
            self._check_spread(results)
        if self.bias_correction == "jackknife":
            beta = split_panel_jackknife(results)
        else:
            if results.panel.weights is not None:
                raise NotImplementedError(
                    "The analytic bias correction does not take weights. "
                    "Use bias_correction='jackknife'."
                )
            panel = results.panel
            beta = analytic_bias_correction(
                panel.to_dense(self._within(panel, panel.X), fill=0.0),
                panel.to_dense(results.resid, fill=0.0),
                panel.observation_mask(),
                results.params.to_numpy(),
                results.loadings,
                results.factors,
                self._z(results),
                **self._effects(),
                lags=self.bias_lags,
                dynamic=self.bias_correction == "dynamic",
            )
        return dataclasses.replace(
            results,
            params=pd.Series(beta, index=results.params.index),
            bias_correction=self.bias_correction,
            params_uncorrected=results.params,
        )


def bai_z(
    values: np.ndarray,
    panel: PanelData,
    loadings: np.ndarray,
    factors: np.ndarray,
    *,
    unit: bool,
    time: bool,
    intercept: bool,
) -> np.ndarray:
    """Bai's ``Z``: ``values`` projected off the fitted factor model, on the observed cells.

    The least-squares fit profiles out ``Λ``, ``F`` and the additive effects.
    The part of ``X`` that identifies ``β`` is ``X`` minus its projection on
    the directions those parameters can move the fit in:
    ``λ_i' a_t + b_i' f_t`` (+ ``c_i`` with unit effects) (+ ``d_t`` with time
    effects) (+ a constant when the level is the only effect). On a balanced
    panel this is ``M_Λ X M_F``, Bai's (2009, §6)
    ``Z_i = M_F X_i - (1/N) Σ_k a_ik M_F X_k``. With observation weights every
    regression is weighted, which gives the ``Z`` of weighted least squares.

    Parameters
    ----------
    values
        Long array, ``(n_obs,)`` or ``(n_obs, K)``, in ``panel`` row order.
    panel
        The panel the factors were fitted on; its weights are used.
    loadings, factors
        Fitted ``Λ`` ``(N, R)`` and ``F`` ``(T, R)``.
    unit, time, intercept
        The additive effects in the model.

    Returns
    -------
    numpy.ndarray
        Same shape as ``values``.
    """
    array = np.asarray(values, dtype=float)
    weight = panel.to_dense(np.ones(panel.n_obs) if panel.weights is None else panel.weights, 0.0)
    fit = project_out(
        panel.to_dense(array.reshape(panel.n_obs, -1), fill=0.0),
        weight,
        with_ones(factors, unit),
        with_ones(loadings, time),
        constant=intercept and not (unit or time),
    )
    if not fit.converged:
        warnings.warn(
            "Projecting X off the factors did not settle; standard errors may be off.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return fit.resid[panel.unit_codes, panel.time_codes].reshape(array.shape)
