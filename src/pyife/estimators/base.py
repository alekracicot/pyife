"""sklearn/statsmodels-style estimator API stubs for IFE models.

Phase 1 ships structure only: ``fit``, ``summary``, ``predict``, and
``average_partial_effects`` raise :class:`NotImplementedError` until solvers
are implemented. Subclasses document the intended interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pyife.data.panel import PanelData


@dataclass
class IFEResults:
    """Container for fitted interactive fixed effects results.

    Attributes
    ----------
    params
        Estimated slope coefficients ``β`` (length ``K``).
    loadings
        Estimated factor loadings ``Λ`` with shape ``(N, R)``.
    factors
        Estimated factors ``F`` with shape ``(T, R)``.
    unit_fe
        Optional additive unit effects ``α`` with shape ``(N,)``.
    time_fe
        Optional additive time effects ``γ`` with shape ``(T,)``.
    n_factors
        Number of interactive factors ``R`` used in estimation.
    model
        Back-reference to the estimator instance.
    panel
        Panel used for fitting.
    cov_params
        Optional covariance matrix for ``params``.
    ape
        Optional average partial effects by covariate name.
    fit_meta
        Free-form metadata (iterations, objective, bias corrections, …).
    """

    params: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    n_factors: int
    model: IFEEstimator
    panel: PanelData
    unit_fe: np.ndarray | None = None
    time_fe: np.ndarray | None = None
    cov_params: np.ndarray | None = None
    ape: Mapping[str, float] | None = None
    fit_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def param_names(self) -> Sequence[str]:
        return tuple(self.panel.spec.covariates)

    def summary(self, float_format: str = "{:>10.4f}") -> str:
        """Return a statsmodels-like text summary."""
        lines = [
            "Interactive Fixed Effects Results",
            "=" * 60,
            f"Model:           {type(self.model).__name__}",
            f"N units:         {self.panel.n_units}",
            f"T periods:       {self.panel.n_times}",
            f"Observations:    {self.panel.n_obs}",
            f"Factors (R):     {self.n_factors}",
            f"Balanced:        {self.panel.is_balanced}",
            "-" * 60,
            f"{'coef':>16} {'std err':>10} {'z':>10} {'P>|z|':>10}",
        ]
        se = None
        if self.cov_params is not None:
            se = np.sqrt(np.diag(self.cov_params))
        names = self.param_names or [f"x{j}" for j in range(len(self.params))]
        for j, name in enumerate(names):
            coef = self.params[j]
            if se is None:
                lines.append(f"{name:>16} {float_format.format(coef)}")
            else:
                z = coef / se[j] if se[j] > 0 else np.nan
                # two-sided normal p-value placeholder (no scipy required here)
                from math import erfc, sqrt

                p = erfc(abs(z) / sqrt(2.0)) if np.isfinite(z) else np.nan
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

    Mimics a blend of scikit-learn (``fit`` / ``predict``) and statsmodels
    (``summary``, results objects, average partial effects).
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
    ) -> None:
        if n_factors < 0:
            raise ValueError("n_factors must be >= 0")
        self.n_factors = n_factors
        self.additive_unit_fe = additive_unit_fe
        self.additive_time_fe = additive_time_fe
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.results_: IFEResults | None = None

    @abstractmethod
    def fit(self, panel: PanelData, **kwargs: Any) -> IFEResults:
        """Estimate the model on ``panel`` and return :class:`IFEResults`."""

    def predict(
        self,
        panel: PanelData | None = None,
        *,
        X: np.ndarray | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Predict conditional means / indices for new or in-sample data.

        Parameters
        ----------
        panel
            Optional panel providing ``(i, t)`` structure and covariates.
        X
            Optional covariate matrix aligned with ``panel`` rows.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.predict is not implemented in Phase 1 stubs"
        )

    def average_partial_effects(
        self,
        panel: PanelData | None = None,
        *,
        covariates: Sequence[str] | None = None,
    ) -> Mapping[str, float]:
        """Compute average partial effects (APEs) for selected covariates.

        For nonlinear single-index models this averages the derivative of the
        conditional mean with respect to each covariate across observed cells
        (Chen, Fernández-Val & Weidner, 2021).
        """
        raise NotImplementedError(
            f"{type(self).__name__}.average_partial_effects is not implemented "
            "in Phase 1 stubs"
        )

    def summary(self) -> str:
        """Return a text summary of the fitted model."""
        if self.results_ is None:
            raise RuntimeError("Call fit() before summary()")
        return self.results_.summary()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """sklearn-compatible parameter getter."""
        del deep  # no nested estimators yet
        return {
            "n_factors": self.n_factors,
            "additive_unit_fe": self.additive_unit_fe,
            "additive_time_fe": self.additive_time_fe,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> IFEEstimator:
        """sklearn-compatible parameter setter."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter: {key}")
            setattr(self, key, value)
        return self
