"""Base class shared by all IFE estimators.

The interface blends scikit-learn (constructor settings, ``fit``,
``get_params``) and statsmodels (``cov_type``, ``cov_kwds``, a results object).

An estimator implements two things:

* ``fit(panel)`` returns an :class:`~pyife.results.IFEResults`.
* ``scores_and_bread(results)`` returns per-observation scores and the bread
  of the sandwich. :mod:`pyife.covariance` builds every analytic covariance
  from them, for any estimator. The bootstrap and the jackknife in
  :mod:`pyife.resampling` refit through :meth:`IFEEstimator.clone` instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pyife.covariance import CovType, check_cov_type
from pyife.panel import PanelData

if TYPE_CHECKING:
    from pyife.results import IFEResults

BiasCorrection = Literal["analytic", "dynamic", "jackknife"]
BIAS_CORRECTIONS = ("analytic", "dynamic", "jackknife")


class IFEEstimator(ABC):
    """Abstract base for interactive fixed effects estimators.

    Parameters
    ----------
    n_factors
        Number of interactive factors ``R``. Zero is allowed.
    intercept
        Include a grand mean ``μ``. Unit or time effects already contain it.
    additive_unit_fe
        Include additive unit effects ``α_i``.
    additive_time_fe
        Include additive time effects ``γ_t``.
    cov_type
        Covariance of ``β̂``; see :mod:`pyife.covariance`. None skips it.
    cov_kwds
        Options for ``cov_type``, such as ``{"groups": "route"}``.
    bias_correction
        ``"analytic"``, ``"dynamic"``, ``"jackknife"``, or None.
    max_iter
        Maximum number of solver iterations; each estimator says what one is.
    tol
        Convergence tolerance; each estimator says what it is checked on.
    random_state
        Seed for the bootstrap and for solvers that use randomness.

    Attributes
    ----------
    results_
        The last :class:`~pyife.results.IFEResults`, or None before :meth:`fit`.
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        intercept: bool = True,
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        cov_type: CovType | None = "nonrobust",
        cov_kwds: Mapping[str, Any] | None = None,
        bias_correction: BiasCorrection | None = None,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
    ) -> None:
        if n_factors < 0:
            raise ValueError("n_factors must be >= 0")
        if cov_type is not None:
            check_cov_type(cov_type, dict(cov_kwds or {}))
        if bias_correction is not None and bias_correction not in BIAS_CORRECTIONS:
            raise ValueError(
                f"Unknown bias_correction {bias_correction!r}. "
                f"Expected one of {BIAS_CORRECTIONS} or None."
            )
        self.n_factors = n_factors
        self.intercept = intercept
        self.additive_unit_fe = additive_unit_fe
        self.additive_time_fe = additive_time_fe
        self.cov_type = cov_type
        self.cov_kwds = dict(cov_kwds or {})
        self.bias_correction = bias_correction
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.results_: IFEResults | None = None

    @abstractmethod
    def fit(self, panel: PanelData) -> IFEResults:
        """Estimate the model on ``panel`` and store the result on ``results_``."""

    def scores_and_bread(self, results: IFEResults) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-observation scores ``(n_obs, K)`` and the bread ``(K, K)``.

        Returns None when ``β`` has no covariance (``K = 0`` or a singular bread).
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide scores yet")

    def df_resid(self, panel: PanelData) -> int:
        """Observations minus every estimated parameter.

        One per slope, ``R(N+T-R)`` for the factors, one for the level, and
        ``N-1`` / ``T-1`` for unit / time effects. Unit effects take the mean
        of each factor (``ι'F = 0``) and time effects the mean of each loading
        (``ι'Λ = 0``), so each gives ``R`` back. This is the dimension of the
        space ``Z`` is projected off (``docs/linear_ife.md`` §4.1).
        """
        n_units, n_times, r = panel.n_units, panel.n_times, self.n_factors
        unit, time = self.additive_unit_fe, self.additive_time_fe
        level = int(self.intercept or unit or time)
        additive = (n_units - 1 - r) * unit + (n_times - 1 - r) * time
        return panel.n_obs - panel.n_covariates - r * (n_units + n_times - r) - level - additive

    def clone(self, **changes: Any) -> IFEEstimator:
        """Return a new estimator with the same settings, except ``changes``."""
        return type(self)(**{**self.get_params(), **changes})

    def summary(self) -> str:
        """Return the summary of the last fit.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called.
        """
        if self.results_ is None:
            raise RuntimeError("Call fit() before summary()")
        return self.results_.summary()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor arguments, as in scikit-learn."""
        del deep  # no nested estimators
        return {
            "n_factors": self.n_factors,
            "intercept": self.intercept,
            "additive_unit_fe": self.additive_unit_fe,
            "additive_time_fe": self.additive_time_fe,
            "cov_type": self.cov_type,
            "cov_kwds": dict(self.cov_kwds),
            "bias_correction": self.bias_correction,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> IFEEstimator:
        """Set constructor arguments, as in scikit-learn, with the constructor's checks."""
        unknown = set(params) - set(self.get_params())
        if unknown:
            raise ValueError(f"Invalid parameters: {', '.join(sorted(unknown))}")
        checked = self.clone(**params)
        for key in params:
            setattr(self, key, getattr(checked, key))
        return self
