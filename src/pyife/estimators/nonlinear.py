"""Nonlinear single-index IFE estimator stubs (Chen et al. 2021).

Planned backends:

* Direct fixed-effects MLE with interactive factors (Chen, Fernández-Val &
  Weidner, 2021) for logit, probit, ordered probit, Poisson.
* Tractable two-step nuclear-norm + gradient descent (Zeleneev & Zhang, 2025).
"""

from __future__ import annotations

from typing import Any, Literal

from pyife.data.panel import PanelData
from pyife.estimators.base import IFEEstimator, IFEResults

LinkName = Literal["logit", "probit", "poisson", "ordered_probit", "identity"]


class NonlinearIFE(IFEEstimator):
    """Nonlinear panel / network single-index model with interactive factors.

    Conditional mean / likelihood depends on the index::

        η_it = X_it' β + α_i + γ_t + λ_i' f_t + offset_it

    For Poisson with exposure ``o_it``, ``offset_it = log(o_it)``.

    Parameters
    ----------
    link
        Single-index link / likelihood family.
    n_factors
        Number of interactive factors ``R``.
    method
        Planned solver:

        * ``"fe_mle"`` — Chen–Fernández-Val–Weidner fixed-effects MLE.
        * ``"nnr_two_step"`` — Zeleneev–Zhang NNR initialization + GD.
    """

    def __init__(
        self,
        link: LinkName = "logit",
        n_factors: int = 1,
        *,
        method: Literal["fe_mle", "nnr_two_step"] = "nnr_two_step",
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-8,
        random_state: int | None = None,
        nuclear_penalty: float | None = None,
    ) -> None:
        super().__init__(
            n_factors,
            additive_unit_fe=additive_unit_fe,
            additive_time_fe=additive_time_fe,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )
        allowed = {"logit", "probit", "poisson", "ordered_probit", "identity"}
        if link not in allowed:
            raise ValueError(f"Unknown link: {link}")
        if method not in {"fe_mle", "nnr_two_step"}:
            raise ValueError(f"Unknown method: {method}")
        self.link = link
        self.method = method
        self.nuclear_penalty = nuclear_penalty

    def fit(self, panel: PanelData, **kwargs: Any) -> IFEResults:
        """Fit the nonlinear IFE model (solver not yet implemented)."""
        del kwargs
        _ = panel
        raise NotImplementedError(
            "NonlinearIFE.fit solvers are not implemented in Phase 1. "
            "Planned backends: Chen–Fernández-Val–Weidner FE-MLE and "
            "Zeleneev–Zhang nuclear-norm two-step."
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = super().get_params(deep=deep)
        params.update(
            {
                "link": self.link,
                "method": self.method,
                "nuclear_penalty": self.nuclear_penalty,
            }
        )
        return params


class PoissonIFE(NonlinearIFE):
    """Poisson IFE convenience wrapper with optional exposure/offset."""

    def __init__(
        self,
        n_factors: int = 1,
        *,
        method: Literal["fe_mle", "nnr_two_step"] = "nnr_two_step",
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
            additive_unit_fe=additive_unit_fe,
            additive_time_fe=additive_time_fe,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            nuclear_penalty=nuclear_penalty,
        )
