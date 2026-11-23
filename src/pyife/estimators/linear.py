"""Linear interactive fixed effects estimator.

``method="ls"`` is implemented: Bai (2009) least squares, solved by the
alternating scheme in ``pyife.estimators.ls``. ``"nuclear"`` and
``"two_step"`` (Moon & Weidner 2018) are reserved and raise
:class:`NotImplementedError`. See ``docs/linear_ife.md``.
"""

from __future__ import annotations

from typing import Any, Literal

from pyife.data.panel import PanelData
from pyife.estimators.base import IFEEstimator, IFEResults
from pyife.estimators.ls import iterative_least_squares

LinearMethod = Literal["ls", "nuclear", "two_step"]
_METHODS = ("ls", "nuclear", "two_step")


class LinearIFE(IFEEstimator):
    """Linear panel regression with interactive fixed effects.

    The model is::

        Y_it = μ + X_it' β + α_i + γ_t + λ_i' f_t + ε_it

    on the observed cells. Each additive term is included only when its flag
    is set. The intercept is a flag, not a column of ones in ``X``: a constant
    regressor is not identified next to the factors (Bai 2009, §4), so it is
    removed by the within transform like the other additive effects.

    Parameters
    ----------
    n_factors
        Number of interactive factors ``R``. ``0`` gives pooled OLS, or the
        within estimator when additive effects are on.
    method
        Solver. Only ``"ls"`` is implemented: Bai (2009) least squares by
        alternating iteration. Missing cells are filled with the current fit.
        ``"nuclear"`` and ``"two_step"`` are reserved for Moon & Weidner
        (2018).
    intercept
        Include a grand mean ``μ``. Unit or time effects already contain it.
    additive_unit_fe
        Include additive unit effects ``α_i``.
    additive_time_fe
        Include additive time effects ``γ_t``.
    max_iter
        Maximum number of outer iterations.
    tol
        Stop when the largest change in ``β`` is below ``tol``.
    random_state
        Unused by ``"ls"``, which is deterministic.
    nuclear_penalty
        Penalty for the reserved nuclear-norm methods. Unused by ``"ls"``.

    Examples
    --------
    >>> fit = LinearIFE(n_factors=2).fit(panel)  # doctest: +SKIP
    >>> print(fit.summary())  # doctest: +SKIP
    """

    def __init__(
        self,
        n_factors: int = 1,
        *,
        method: LinearMethod = "ls",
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
        if method not in _METHODS:
            raise ValueError(f"Unknown method: {method!r}. Expected one of {_METHODS}.")
        self.method = method
        self.nuclear_penalty = nuclear_penalty

    def fit(self, panel: PanelData) -> IFEResults:
        """Fit the model on ``panel``.

        Parameters
        ----------
        panel
            Balanced or unbalanced panel.

        Returns
        -------
        IFEResults
            ``fit_meta`` holds ``ssr``, ``n_iter``, ``converged``, and
            ``method``.

        Raises
        ------
        NotImplementedError
            If ``method`` is not ``"ls"``.
        """
        if self.method != "ls":
            raise NotImplementedError(
                f"LinearIFE(method={self.method!r}) is not implemented yet. Use method='ls'."
            )
        solution = iterative_least_squares(
            panel,
            n_factors=self.n_factors,
            unit=self.additive_unit_fe,
            time=self.additive_time_fe,
            intercept=self.intercept,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self.results_ = IFEResults(
            params=solution.beta,
            loadings=solution.loadings,
            factors=solution.factors,
            n_factors=self.n_factors,
            model=self,
            panel=panel,
            intercept=solution.intercept,
            unit_fe=solution.unit_fe,
            time_fe=solution.time_fe,
            cov_params=solution.covariance,
            fit_meta={
                "ssr": solution.ssr,
                "n_iter": solution.n_iter,
                "converged": solution.converged,
                "method": self.method,
            },
        )
        return self.results_

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor arguments, as in scikit-learn."""
        params = super().get_params(deep=deep)
        params.update({"method": self.method, "nuclear_penalty": self.nuclear_penalty})
        return params
