"""Linear interactive fixed effects estimator stubs.

Target methods (to be implemented in later phases):

* Bai (2009) least-squares IFE with known ``R``.
* Moon & Weidner (2015) over-factorization robustness.
* Moon & Weidner (2018) nuclear-norm regularization + LS refinement.
* Unbalanced-panel extensions (Bai/Liao/Yang; Czarnowske–Stammann; Su–Wang–Wang).
"""

from __future__ import annotations

from typing import Any, Literal

from pyife.data.panel import PanelData
from pyife.estimators.base import IFEEstimator, IFEResults


class LinearIFE(IFEEstimator):
    """Linear panel regression with interactive fixed effects.

    Model (see ``docs/MATH_SPEC.md``)::

        Y_it = X_it' β + α_i + γ_t + λ_i' f_t + ε_it

    Additive effects ``α_i``, ``γ_t`` are optional and nested in the factor
    structure when loadings/factors contain a column of ones.

    Parameters
    ----------
    n_factors
        Number of interactive factors ``R`` (or upper bound under over-
        factorization).
    method
        Planned solver backend:

        * ``"ls"`` — Bai (2009) / Moon–Weidner alternating least squares.
        * ``"nuclear"`` — nuclear-norm regularized initialization (Moon–Weidner
          2018) followed by LS refinement.
        * ``"two_step"`` — convex NNR step then local LS polish.
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        method: Literal["ls", "nuclear", "two_step"] = "ls",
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
        if method not in {"ls", "nuclear", "two_step"}:
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.nuclear_penalty = nuclear_penalty

    def fit(self, panel: PanelData, **kwargs: Any) -> IFEResults:
        """Fit the linear IFE model (solver not yet implemented)."""
        del kwargs
        _ = panel  # validate signature; solvers land in Phase 2+
        raise NotImplementedError(
            "LinearIFE.fit solvers are not implemented in Phase 1. "
            "Planned backends: Bai (2009) LS, Moon–Weidner nuclear-norm / "
            "two-step refinement."
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = super().get_params(deep=deep)
        params.update(
            {
                "method": self.method,
                "nuclear_penalty": self.nuclear_penalty,
            }
        )
        return params
