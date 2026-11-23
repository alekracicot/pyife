"""Estimator base class and results container shared by all IFE models.

The interface blends scikit-learn (``fit``, ``get_params``, ``set_params``)
and statsmodels (a results object with ``summary``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pyife.data.panel import PanelData


@dataclass
class IFEResults:
    """Fitted interactive fixed effects model.

    Parameters
    ----------
    params
        Slope coefficients ``β``, shape ``(K,)``.
    loadings
        Factor loadings ``Λ``, shape ``(N, R)``.
    factors
        Factors ``F``, shape ``(T, R)``, normalized so ``F'F / T = I``.
    n_factors
        Number of interactive factors ``R``.
    model
        The estimator that produced this result.
    panel
        The panel the model was fitted on.
    intercept
        Grand mean ``μ``, or None when the model has no level.
    unit_fe
        Additive unit effects ``α``, shape ``(N,)``, or None.
    time_fe
        Additive time effects ``γ``, shape ``(T,)``, or None.
    cov_params
        Covariance matrix of ``params``, shape ``(K, K)``, or None.
    ape
        Average partial effects by covariate name, or None.
    fit_meta
        Solver details such as ``ssr``, ``n_iter``, and ``converged``.
    """

    params: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    n_factors: int
    model: IFEEstimator
    panel: PanelData
    intercept: float | None = None
    unit_fe: np.ndarray | None = None
    time_fe: np.ndarray | None = None
    cov_params: np.ndarray | None = None
    ape: Mapping[str, float] | None = None
    fit_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def param_names(self) -> Sequence[str]:
        """Covariate names, in the order of ``params``."""
        return tuple(self.panel.spec.covariates)

    def summary(self, float_format: str = "{:>10.4f}") -> str:
        """Return a statsmodels-style coefficient table.

        Standard errors, ``z``, and two-sided normal p-values are shown when
        ``cov_params`` is available.
        """
        level = "none" if self.intercept is None else float_format.format(self.intercept).strip()
        lines = [
            "Interactive Fixed Effects Results",
            "=" * 60,
            f"Model:           {type(self.model).__name__}",
            f"N units:         {self.panel.n_units}",
            f"T periods:       {self.panel.n_times}",
            f"Observations:    {self.panel.n_obs}",
            f"Factors (R):     {self.n_factors}",
            f"Balanced:        {self.panel.is_balanced}",
            f"Intercept:       {level}",
            "-" * 60,
            f"{'coef':>16} {'std err':>10} {'z':>10} {'P>|z|':>10}",
        ]
        se = None if self.cov_params is None else np.sqrt(np.diag(self.cov_params))
        names = self.param_names or [f"x{j}" for j in range(len(self.params))]
        for j, name in enumerate(names):
            coef = self.params[j]
            if se is None:
                lines.append(f"{name:>16} {float_format.format(coef)}")
                continue
            z = coef / se[j] if se[j] > 0 else np.nan
            p = 2.0 * stats.norm.sf(abs(z))
            lines.append(
                f"{name:>16} {float_format.format(coef)} "
                f"{float_format.format(se[j])} "
                f"{float_format.format(z)} "
                f"{float_format.format(p)}"
            )
        if self.ape:
            lines.append("-" * 60)
            lines.append("Average partial effects:")
            for name, value in self.ape.items():
                lines.append(f"  {name}: {float_format.format(value)}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"IFEResults(model={type(self.model).__name__}, "
            f"R={self.n_factors}, K={len(self.params)}, n_obs={self.panel.n_obs})"
        )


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
    max_iter
        Maximum number of outer iterations.
    tol
        Convergence tolerance on the largest change in ``β``.
    random_state
        Seed for solvers that use randomness.

    Attributes
    ----------
    results_
        The last :class:`IFEResults`, or None before :meth:`fit`.
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        intercept: bool = True,
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
    ) -> None:
        if n_factors < 0:
            raise ValueError("n_factors must be >= 0")
        self.n_factors = n_factors
        self.intercept = intercept
        self.additive_unit_fe = additive_unit_fe
        self.additive_time_fe = additive_time_fe
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.results_: IFEResults | None = None

    @abstractmethod
    def fit(self, panel: PanelData) -> IFEResults:
        """Estimate the model on ``panel``.

        Parameters
        ----------
        panel
            Balanced or unbalanced panel.

        Returns
        -------
        IFEResults
            The fit. Also stored on ``results_``.
        """

    def predict(
        self,
        panel: PanelData | None = None,
        *,
        X: np.ndarray | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Predict conditional means or indices. Not implemented yet.

        Parameters
        ----------
        panel
            Panel providing the ``(i, t)`` structure and covariates.
        X
            Covariates aligned with ``panel`` rows.
        """
        raise NotImplementedError(f"{type(self).__name__}.predict is not implemented yet")

    def average_partial_effects(
        self,
        panel: PanelData | None = None,
        *,
        covariates: Sequence[str] | None = None,
    ) -> Mapping[str, float]:
        """Average partial effects of selected covariates. Not implemented yet.

        For nonlinear single-index models this averages the derivative of the
        conditional mean over observed cells (Chen, Fernández-Val & Weidner,
        2021).
        """
        raise NotImplementedError(
            f"{type(self).__name__}.average_partial_effects is not implemented yet"
        )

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
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> IFEEstimator:
        """Set constructor arguments, as in scikit-learn."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter: {key}")
            setattr(self, key, value)
        return self
