"""Nonlinear single-index IFE estimators. Planned, not implemented.

The classes sketch the planned interface and are not exported from
:mod:`pyife`. ``fit``, ``predict``, and ``average_partial_effects`` raise
:class:`NotImplementedError`. Use :class:`~pyife.LinearIFE` for linear models.
Planned solvers:

* ``"fe_mle"``: fixed-effects MLE (Chen, Fernández-Val & Weidner 2021).
* ``"nnr_two_step"``: nuclear-norm start, then likelihood polish
  (Zeleneev & Zhang 2025).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from pyife.base import BiasCorrection, IFEEstimator
from pyife.covariance import CovType
from pyife.panel import PanelData
from pyife.results import IFEResults

LinkName = Literal["logit", "probit", "poisson", "ordered_probit"]
NonlinearMethod = Literal["fe_mle", "nnr_two_step"]
_LINKS = ("logit", "probit", "poisson", "ordered_probit")
_METHODS = ("fe_mle", "nnr_two_step")


class NonlinearIFE(IFEEstimator):
    """Nonlinear single-index model with interactive factors. Not implemented yet.

    The likelihood depends on the index::

        η_it = X_it' β + α_i + γ_t + λ_i' f_t + offset_it

    For Poisson with exposure ``o_it``, ``offset_it = log(o_it)``.

    Parameters
    ----------
    link
        Link and likelihood family.
    n_factors
        Number of interactive factors ``R``.
    method
        Planned solver, ``"fe_mle"`` or ``"nnr_two_step"``.
    intercept, additive_unit_fe, additive_time_fe, cov_type, cov_kwds
        See :class:`~pyife.base.IFEEstimator`.
    bias_correction, max_iter, tol, random_state
        See :class:`~pyife.base.IFEEstimator`.
    nuclear_penalty
        Penalty for the nuclear-norm step.
    """

    def __init__(
        self,
        link: LinkName = "logit",
        n_factors: int = 1,
        *,
        method: NonlinearMethod = "nnr_two_step",
        intercept: bool = True,
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        cov_type: CovType | None = "nonrobust",
        cov_kwds: Mapping[str, Any] | None = None,
        bias_correction: BiasCorrection | None = None,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
        nuclear_penalty: float | None = None,
    ) -> None:
        super().__init__(
            n_factors,
            intercept=intercept,
            additive_unit_fe=additive_unit_fe,
            additive_time_fe=additive_time_fe,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            bias_correction=bias_correction,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )
        if link not in _LINKS:
            raise ValueError(f"Unknown link: {link!r}. Expected one of {_LINKS}.")
        if method not in _METHODS:
            raise ValueError(f"Unknown method: {method!r}. Expected one of {_METHODS}.")
        self.link = link
        self.method = method
        self.nuclear_penalty = nuclear_penalty

    def fit(self, panel: PanelData) -> IFEResults:
        """Fit the model. Not implemented yet.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(self._planned("fit"))

    def predict(self, panel: PanelData | None = None) -> np.ndarray:
        """Predict conditional means. Not implemented yet."""
        raise NotImplementedError(self._planned("predict"))

    def average_partial_effects(self, panel: PanelData | None = None) -> Mapping[str, float]:
        """Average partial effects (Chen, Fernández-Val & Weidner 2021). Not implemented yet."""
        raise NotImplementedError(self._planned("average_partial_effects"))

    def _planned(self, what: str) -> str:
        return (
            f"{type(self).__name__}.{what} is not implemented yet; nonlinear IFE is planned "
            "(see the status table in docs/README.md). Use pyife.LinearIFE for linear models."
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor arguments, as in scikit-learn."""
        params = super().get_params(deep=deep)
        params.update(
            {"link": self.link, "method": self.method, "nuclear_penalty": self.nuclear_penalty}
        )
        return params


class PoissonIFE(NonlinearIFE):
    """Poisson IFE with optional exposure. Not implemented yet.

    Same parameters as :class:`NonlinearIFE`, with ``link="poisson"``.
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        method: NonlinearMethod = "nnr_two_step",
        intercept: bool = True,
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        cov_type: CovType | None = "nonrobust",
        cov_kwds: Mapping[str, Any] | None = None,
        bias_correction: BiasCorrection | None = None,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
        nuclear_penalty: float | None = None,
    ) -> None:
        super().__init__(
            link="poisson",
            n_factors=n_factors,
            method=method,
            intercept=intercept,
            additive_unit_fe=additive_unit_fe,
            additive_time_fe=additive_time_fe,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            bias_correction=bias_correction,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            nuclear_penalty=nuclear_penalty,
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor arguments; the link is fixed to Poisson."""
        params = super().get_params(deep=deep)
        del params["link"]
        return params
