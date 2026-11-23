"""Nonlinear single-index IFE estimators. Not implemented yet.

The classes fix the public interface. ``fit`` raises
:class:`NotImplementedError`. Planned solvers:

* ``"fe_mle"``: fixed-effects MLE (Chen, Fernández-Val & Weidner 2021).
* ``"nnr_two_step"``: nuclear-norm start, then likelihood polish
  (Zeleneev & Zhang 2025).
"""

from __future__ import annotations

from typing import Any, Literal

from pyife.data.panel import PanelData
from pyife.estimators.base import IFEEstimator, IFEResults

LinkName = Literal["logit", "probit", "poisson", "ordered_probit", "identity"]
NonlinearMethod = Literal["fe_mle", "nnr_two_step"]
_LINKS = ("logit", "probit", "poisson", "ordered_probit", "identity")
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
    intercept, additive_unit_fe, additive_time_fe, max_iter, tol, random_state
        See :class:`~pyife.estimators.base.IFEEstimator`.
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
        raise NotImplementedError(
            f"{type(self).__name__}(method={self.method!r}) is not implemented yet."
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
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            nuclear_penalty=nuclear_penalty,
        )
