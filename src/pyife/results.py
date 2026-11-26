"""Results of a fitted IFE model.

Names follow statsmodels: ``params``, ``bse``, ``tvalues``, ``pvalues``,
``conf_int()``, ``cov_params()``, ``resid``, ``fittedvalues``, ``ssr``,
``scale``, ``rsquared``, ``nobs``, ``df_resid``, ``summary()``,
``get_robustcov_results()``, ``predict()``, ``t_test()``, ``wald_test()``, and
``f_test()``. Coefficient output is labeled with the covariate names; factor
output with the panel's unit and period labels. With observation weights,
``ssr``, ``scale``, and ``rsquared`` are weighted, as in statsmodels' WLS.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
from scipy import stats

from pyife.covariance import cov_params
from pyife.panel import PanelData

if TYPE_CHECKING:
    from statsmodels.stats.contrast import ContrastResults

Constraint = str | np.ndarray | tuple[np.ndarray, np.ndarray]


class Estimator(Protocol):
    """What shared code needs from an estimator.

    Estimators are frozen dataclasses of settings. :mod:`pyife.covariance`
    builds every analytic covariance from :meth:`scores_and_bread`, and
    :mod:`pyife.resampling` refits copies made with :func:`dataclasses.replace`.
    """

    random_state: int | None

    def fit(self, panel: PanelData) -> IFEResults:
        """Estimate the model on ``panel``."""
        ...

    def scores_and_bread(self, results: IFEResults) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-observation scores ``(n_obs, K)`` and the bread ``(K, K)``, or None."""
        ...


@dataclass
class IFEResults:
    """Fitted interactive fixed effects model.

    Parameters
    ----------
    params
        Slopes ``β̂`` by covariate name. Bias-corrected when the model asked
        for it; the raw estimate is ``params_uncorrected``.
    resid
        ``ε̂`` on the observed rows, in ``panel`` row order.
    loadings
        ``Λ̂``, shape ``(N, R)``.
    factors
        ``F̂``, shape ``(T, R)``, normalized so ``F'F / T = I``.
    model
        The estimator that produced this result.
    panel
        The panel the model was fitted on.
    df_resid
        Residual degrees of freedom; see :meth:`LinearIFE.df_resid`.
    intercept
        Grand mean ``μ̂``, or None when the model has no level.
    unit_fe, time_fe
        Centered additive effects ``α̂`` ``(N,)`` and ``γ̂`` ``(T,)``, or None.
    singular_values
        Singular values of the residual grid after ``Xβ̂`` and the additive
        effects, before truncation to ``R``.
    cov_type, cov_kwds
        The covariance held by :meth:`cov_params`, or None.
    bias_correction
        The bias correction applied to ``params``, or None.
    n_iter, converged
        Solver sweeps, and whether the solver met ``tol`` before ``max_iter``.
    params_uncorrected
        The least-squares ``β̂`` before the bias correction, or None.
    cov
        ``(K, K)`` covariance of ``params``, or None; read it through
        :meth:`cov_params`.
    """

    params: pd.Series
    resid: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    model: Estimator
    panel: PanelData
    df_resid: int
    intercept: float | None = None
    unit_fe: np.ndarray | None = None
    time_fe: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    cov_type: str | None = None
    cov_kwds: dict[str, Any] = field(default_factory=dict)
    bias_correction: str | None = None
    n_iter: int = 0
    converged: bool = True
    params_uncorrected: pd.Series | None = None
    cov: np.ndarray | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Coefficients
    # ------------------------------------------------------------------
    @property
    def nobs(self) -> int:
        """Number of observed cells."""
        return self.panel.n_obs

    @property
    def n_factors(self) -> int:
        """Number of interactive factors ``R``."""
        return self.factors.shape[1]

    def cov_params(self) -> pd.DataFrame:
        """Covariance of ``params`` of type ``cov_type``; NaN when there is none."""
        names = self.params.index
        values = np.full((names.size, names.size), np.nan) if self.cov is None else self.cov
        return pd.DataFrame(values, index=names, columns=names)

    @property
    def bse(self) -> pd.Series:
        """Standard errors of ``params``."""
        return pd.Series(np.sqrt(np.diag(self.cov_params())), index=self.params.index)

    @property
    def tvalues(self) -> pd.Series:
        """``params / bse``."""
        return self.params / self.bse

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values from the normal distribution."""
        return pd.Series(2 * stats.norm.sf(np.abs(self.tvalues)), index=self.params.index)

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Return normal confidence intervals, one row per coefficient."""
        half = stats.norm.ppf(1 - alpha / 2) * self.bse
        return pd.DataFrame({"lower": self.params - half, "upper": self.params + half})

    def tidy(self, alpha: float = 0.05) -> pd.DataFrame:
        """Return the coefficient table: estimate, standard error, z, p-value, interval."""
        interval = self.conf_int(alpha)
        return pd.DataFrame(
            {
                "estimate": self.params,
                "std_err": self.bse,
                "z": self.tvalues,
                "p_value": self.pvalues,
                "ci_lower": interval["lower"],
                "ci_upper": interval["upper"],
            }
        )

    def get_robustcov_results(self, cov_type: str, **cov_kwds: Any) -> IFEResults:
        """Return the same fit with another covariance, as in statsmodels.

        Parameters
        ----------
        cov_type
            Any type in :data:`pyife.covariance.COV_TYPES`.
        **cov_kwds
            Its options, such as ``groups="route"`` or ``maxlags=4``.
        """
        cov = cov_params(self, cov_type, cov_kwds)
        return dataclasses.replace(self, cov=cov, cov_type=cov_type, cov_kwds=cov_kwds)

    # ------------------------------------------------------------------
    # Hypothesis tests
    # ------------------------------------------------------------------
    def t_test(self, r_matrix: Constraint) -> ContrastResults:
        """Test each linear restriction ``Rβ = q`` with a normal z, as in statsmodels.

        ``r_matrix`` is a string such as ``"x1 = x2, x3 = 0.5"``, a matrix
        ``R`` (then ``q = 0``), or a pair ``(R, q)``.
        """
        from statsmodels.stats.contrast import ContrastResults

        r, q = self._constraints(r_matrix)
        effect = r @ self.params.to_numpy()
        sd = np.sqrt(np.diag(r @ self._cov_or_raise() @ r.T))
        return ContrastResults(
            effect=effect, sd=sd, statistic=(effect - q) / sd, distribution="norm"
        )

    def wald_test(self, r_matrix: Constraint) -> ContrastResults:
        """Joint chi-squared test of ``Rβ = q``; same ``r_matrix`` forms as :meth:`t_test`."""
        from statsmodels.stats.contrast import ContrastResults

        r, q = self._constraints(r_matrix)
        gap = r @ self.params.to_numpy() - q
        statistic = float(gap @ np.linalg.solve(r @ self._cov_or_raise() @ r.T, gap))
        return ContrastResults(statistic=statistic, df_denom=len(q), distribution="chi2")

    def f_test(self, r_matrix: Constraint) -> ContrastResults:
        """Joint F test of ``Rβ = q``: the Wald statistic over ``J`` on ``(J, df_resid)``."""
        from statsmodels.stats.contrast import ContrastResults

        wald = self.wald_test(r_matrix)
        n_restrictions = int(wald.df_denom)
        return ContrastResults(
            F=wald.statistic / n_restrictions, df_num=n_restrictions, df_denom=self.df_resid
        )

    def _constraints(self, r_matrix: Constraint) -> tuple[np.ndarray, np.ndarray]:
        """``(R, q)`` from a constraint string, a matrix, or a pair."""
        if isinstance(r_matrix, str):
            from patsy import DesignInfo

            constraint = DesignInfo(list(self.params.index)).linear_constraint(r_matrix)
            return constraint.coefs, constraint.constants.ravel()
        if isinstance(r_matrix, tuple):
            r, q = r_matrix
            return np.atleast_2d(np.asarray(r, float)), np.atleast_1d(np.asarray(q, float))
        r = np.atleast_2d(np.asarray(r_matrix, float))
        return r, np.zeros(r.shape[0])

    def _cov_or_raise(self) -> np.ndarray:
        if self.cov is None:
            raise ValueError("This result has no covariance; refit with a cov_type")
        return self.cov

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, data: pd.DataFrame | None = None) -> pd.Series:
        """``μ̂ + α̂_i + γ̂_t + λ̂_i'f̂_t + X'β̂`` for each row of ``data``.

        Parameters
        ----------
        data
            Rows with the panel's unit, time, and covariate columns. The cells
            need not be observed: any unit and period seen in the fit works,
            so this fills missing cells and gives counterfactuals (for example
            the treated cells of a model fitted on controls only, as in
            ``gsynth``). None predicts the estimation rows.

        After a bias correction the prediction still uses the least-squares
        ``β̂`` (``params_uncorrected``), which the factors and
        effects were fitted with. The correction is for inference on ``β``.

        Raises
        ------
        KeyError
            If a row names a unit or period the fit has not seen.
        """
        spec = self.panel.spec
        data = self.panel.frame if data is None else data
        units = self._codes(self.panel.units, data[spec.unit], "units")
        times = self._codes(self.panel.times, data[spec.time], "periods")
        value = np.einsum("nr,nr->n", self.loadings[units], self.factors[times])
        beta = self.params if self.params_uncorrected is None else self.params_uncorrected
        value += data[list(spec.covariates)].to_numpy(float) @ beta.to_numpy()
        value += 0.0 if self.intercept is None else self.intercept
        if self.unit_fe is not None:
            value += self.unit_fe[units]
        if self.time_fe is not None:
            value += self.time_fe[times]
        return pd.Series(value, index=data.index, name=spec.outcome)

    @staticmethod
    def _codes(known: np.ndarray, labels: pd.Series, what: str) -> np.ndarray:
        codes = pd.Index(known).get_indexer(labels)
        if (codes < 0).any():
            unknown = pd.unique(labels[codes < 0])[:5]
            raise KeyError(f"{what} not in the fit: {list(unknown)}")
        return codes

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    @property
    def fittedvalues(self) -> np.ndarray:
        """``Y - ε̂`` on the observed rows."""
        return self.panel.y - self.resid

    @property
    def weights(self) -> np.ndarray:
        """Observation weights; ones when the panel has none."""
        return np.ones(self.nobs) if self.panel.weights is None else self.panel.weights

    @property
    def ssr(self) -> float:
        """(Weighted) sum of squared residuals."""
        return float(self.weights @ self.resid**2)

    @property
    def scale(self) -> float:
        """Residual variance ``SSR / df_resid``."""
        return self.ssr / self.df_resid if self.df_resid > 0 else np.nan

    @property
    def rsquared(self) -> float:
        """``1 - SSR / TSS``; counts ``Xβ``, the additive effects, and the factors.

        TSS is centered when the model has a level and uncentered otherwise,
        as in statsmodels.
        """
        y, w = self.panel.y, self.weights
        if self.intercept is not None:
            y = y - (w @ y) / w.sum()
        return 1.0 - self.ssr / float(w @ y**2)

    @property
    def factor_shares(self) -> np.ndarray:
        """Each factor's share of the variance of ``Y - Xβ̂`` net of additive effects."""
        if self.singular_values is None:
            return np.full(self.n_factors, np.nan)
        power = self.singular_values**2
        return power[: self.n_factors] / power.sum()

    def factors_frame(self) -> pd.DataFrame:
        """``F̂`` with periods as the index and ``f1 .. fR`` as columns."""
        index = pd.Index(self.panel.times, name=self.panel.spec.time)
        return pd.DataFrame(self.factors, index=index, columns=self._factor_names())

    def loadings_frame(self) -> pd.DataFrame:
        """``Λ̂`` with units as the index and ``f1 .. fR`` as columns."""
        index = pd.Index(self.panel.units, name=self.panel.spec.unit)
        return pd.DataFrame(self.loadings, index=index, columns=self._factor_names())

    def _factor_names(self) -> list[str]:
        return [f"f{r + 1}" for r in range(self.n_factors)]

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Return a statsmodels-style coefficient table.

        Standard errors, z statistics, and p-values appear only when the fit
        has a covariance.
        """
        number = "{:>10.4f}".format
        header = [
            ("Model", type(self.model).__name__),
            ("N units", self.panel.n_units),
            ("T periods", self.panel.n_times),
            ("Observations", self.nobs),
            ("Factors (R)", self.n_factors),
            ("Balanced", self.panel.is_balanced),
            ("Intercept", "none" if self.intercept is None else number(self.intercept).strip()),
            ("R-squared", number(self.rsquared).strip()),
        ]
        if self.n_factors and self.singular_values is not None:
            header.append(("Factor shares", ", ".join(f"{s:.3f}" for s in self.factor_shares)))
        if self.cov_type is not None:
            options = ", ".join(f"{k}={v}" for k, v in self.cov_kwds.items())
            label = f"{self.cov_type} ({options})" if options else self.cov_type
            header.append(("Covariance", label))
        if self.bias_correction is not None:
            header.append(("Bias correction", self.bias_correction))
        header.append(("Converged", f"{self.converged} ({self.n_iter} iter)"))

        columns = [("coef", "estimate")]
        if self.cov is not None:
            columns += [("std err", "std_err"), ("z", "z"), ("P>|z|", "p_value")]

        lines = ["Interactive Fixed Effects Results", "=" * 60]
        lines += [f"{label + ':':<17}{value}" for label, value in header]
        lines += ["-" * 60, f"{'':>16} " + " ".join(f"{label:>10}" for label, _ in columns)]
        table = self.tidy()
        for name, row in table.iterrows():
            cells = [row[key] for _, key in columns]
            lines.append(f"{name:>16} " + " ".join(number(value) for value in cells))
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"IFEResults(model={type(self.model).__name__}, "
            f"R={self.n_factors}, K={self.params.size}, nobs={self.nobs})"
        )
