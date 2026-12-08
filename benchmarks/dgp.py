"""Parametric data-generating process for the linear interactive fixed effects model.

One draw follows

    lambda_i ~ N(m, I_R),   f_t ~ N(m, I_R),   m = factor_mean
    e_it ~ N(0, I_K),       v_it ~ N(0, 1)

    X_it = x_loading * (lambda_i' f_t)
           + x_unit_loading * sum_r lambda_ir + x_time_loading * sum_r f_tr + eta_it
    Y_it = X_it' beta + alpha_i + gamma_t + lambda_i' f_t + epsilon_it

    epsilon_it = sigma * s_i * g_t * u_it
    s_i = exp(hetero_unit * lambda_i1 / 2),   g_t = exp(hetero_time * f_t1 / 2)

``eta_it`` and ``u_it`` are AR(1) over time within a unit with coefficient
``ar1`` and a stationary start, built from the shocks ``e_it`` and ``v_it``
and scaled so that each has variance 1. At ``ar1 = 0`` they equal the shocks.

``alpha_i`` and ``gamma_t`` are standard normal when the matching flag is set,
and zero otherwise. Those flags add the additive effects beside the ``R``
interactive factors. They do not replace the factors. Two-way fixed effects
are the special case ``R = 0`` with both flags on, which drops ``lambda_i' f_t``.

``x_loading`` is the endogeneity knob: at zero, ``X`` is independent of the
factors and ordinary least squares is consistent for ``beta``. ``missing_rate``
drops that share of cells at random. Every unit and every time keeps at least
one cell, so ``N`` and ``T`` stay the design dimensions. There is no extra
intercept in the outcome equation.

The other knobs target the inference (Bai 2009, §7). ``x_time_loading``
with ``hetero_unit`` gives the cross-section bias ``B / N``: ``X`` then
loads on ``f_t``, and the noise variance rises with ``lambda_i1``.
``x_unit_loading`` with ``hetero_time`` gives the time bias ``C / T``.
``ar1`` makes ``X`` and the noise serially correlated, so standard errors
must cluster by unit.

Four knobs target the newer features:

- ``factor_mean``: shifts every loading and factor by ``m``, so ``lambda_i' f_t``
  has mean about ``R m²``. Removing the grand mean of ``Y`` then raises the
  rank of the interactive term, so only an estimator that fits the level
  beside the factors is least squares for the model.

- ``cell_hetero``: each cell's noise is scaled by ``h_it = exp(cell_hetero ·
  z_it / 2)`` with ``z_it ~ N(0, 1)``, and the panel carries the precision
  weights ``w = 1 / h_it²``, so weighted least squares is efficient.
- ``lag_y``: ``Y_it = lag_y · Y_i,t-1 + (the equation above)``, with the
  lagged outcome as the first regressor ``ylag``. The first period only
  supplies the lag, so the panel has ``t - 1`` periods. ``ylag`` is
  predetermined, not strictly exogenous (Moon & Weidner 2017).
- ``missing_on_shock``: a cell is dropped with probability
  ``2 · missing_rate · Φ(-missing_on_shock · u_it)``, so bad shocks go
  missing more often: missing not at random.
- ``trend_group``: units form groups of this size (interleaved,
  ``i mod N/size``), and each group gets its own linear and quadratic trend
  in ``Y``, ``c_g1 s + c_g2 s²`` with ``s = t / (T - 1)``. The panel carries
  the trends as controls ``g1_*`` and ``g2_*``, one per group but the first
  (time effects hold the common trend); only ``x1 .. xK`` are scored.
  ``x_trend_loading`` adds that trend to ``X``, so ``X`` and the controls are
  correlated, as a staggered reform is with state trends. Size 1 gives unit
  trends. The trends come from a separate stream, ``default_rng([seed, 1])``.

Three knobs target the solver, where the factor structure is hard to find:

- ``factor_strength``: scales the loadings of the last factor, so at 0.3
  that factor is weak beside the noise. None leaves every factor at full
  strength.
- ``fit_r``: the number of factors the estimators fit, when it differs from
  the true ``r``. None fits ``r``.
- ``unit_slope_sd``: the slope on ``x1`` differs by unit,
  ``beta_i = beta_1 + unit_slope_sd · N(0, 1)``, drawn from a separate
  stream, ``default_rng([seed, 2])``. The panel carries ``x1_0 .. x1_{N-1}``,
  ``x1`` times the indicator of each unit, in place of ``x1``, as a price
  elasticity per market is fitted.

Every knob defaults to zero or None, adds no random draws, and leaves the
default draw unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyife import PanelData


def _ar1(shocks: np.ndarray, rho: float) -> np.ndarray:
    """Stationary AR(1) along axis 1 with unit variance, from standard normal shocks."""
    if rho == 0.0:
        return shocks
    series = shocks.copy()
    scale = np.sqrt(1.0 - rho**2)
    for time in range(1, shocks.shape[1]):
        series[:, time] = rho * series[:, time - 1] + scale * shocks[:, time]
    return series


def _accumulate(static: np.ndarray, rho: float) -> np.ndarray:
    """``Y_t = rho · Y_{t-1} + static_t`` along axis 1, from ``Y_{-1} = 0``."""
    outcome = static.copy()
    for time in range(1, static.shape[1]):
        outcome[:, time] += rho * outcome[:, time - 1]
    return outcome


def _shock_mask(
    rng: np.random.Generator, noise: np.ndarray, rate: float, strength: float
) -> np.ndarray:
    """Drop cells with probability ``2 · rate · Φ(-strength · noise)``: bad shocks go missing."""
    from scipy.stats import norm

    mask = rng.random(noise.shape) >= 2 * rate * norm.cdf(-strength * noise)
    mask[:, rng.integers(0, noise.shape[1])] = True  # every unit keeps a cell
    mask[rng.integers(0, noise.shape[0]), :] = True  # every period keeps a cell
    return mask


def _observed_mask(rng: np.random.Generator, n: int, t: int, missing_rate: float) -> np.ndarray:
    """Cells kept in the estimation sample. A zero rate keeps the full panel."""
    if missing_rate == 0.0:
        return np.ones((n, t), dtype=bool)
    mask = rng.random((n, t)) >= missing_rate
    for i in range(n):
        if not mask[i].any():
            mask[i, int(rng.integers(0, t))] = True
    for time in range(t):
        if not mask[:, time].any():
            mask[int(rng.integers(0, n)), time] = True
    return mask


@dataclass(frozen=True)
class LinearIFEDGP:
    """Linear interactive fixed effects design, balanced or with missing cells."""

    n: int
    t: int
    r: int
    beta: tuple[float, ...]
    x_loading: float = 1.0
    x_unit_loading: float = 0.0
    x_time_loading: float = 0.0
    sigma: float = 1.0
    hetero_unit: float = 0.0
    hetero_time: float = 0.0
    ar1: float = 0.0
    cell_hetero: float = 0.0
    factor_mean: float = 0.0
    lag_y: float = 0.0
    missing_on_shock: float = 0.0
    trend_group: int = 0
    x_trend_loading: float = 0.0
    factor_strength: float | None = None
    fit_r: int | None = None
    unit_slope_sd: float = 0.0
    additive_unit_fe: bool = False
    additive_time_fe: bool = False
    missing_rate: float = 0.0
    name: str = "linear_ife"

    def __post_init__(self) -> None:
        if self.n < 2 or self.t < 2:
            raise ValueError("n and t must be >= 2")
        if self.r < 0:
            raise ValueError("r must be >= 0")
        if len(self.beta) < 1:
            raise ValueError("beta must contain at least one coefficient")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= self.missing_rate < 1.0:
            raise ValueError("missing_rate must be in [0, 1)")
        if not -1.0 < self.ar1 < 1.0:
            raise ValueError("ar1 must be in (-1, 1)")
        if not -1.0 < self.lag_y < 1.0:
            raise ValueError("lag_y must be in (-1, 1)")
        if self.missing_on_shock and not 0.0 < self.missing_rate <= 0.5:
            raise ValueError("missing_on_shock needs missing_rate in (0, 0.5]")
        if self.trend_group and (
            self.n % self.trend_group or not (self.additive_unit_fe and self.additive_time_fe)
        ):
            raise ValueError("trend_group must divide n and needs unit and time effects")
        if self.r == 0 and (self.hetero_unit or self.hetero_time):
            raise ValueError("hetero_unit and hetero_time scale by the first factor; need r >= 1")
        if self.r == 0 and self.factor_strength is not None:
            raise ValueError("factor_strength scales the last factor; need r >= 1")
        if self.fit_r is not None and self.fit_r < 0:
            raise ValueError("fit_r must be >= 0")
        if self.unit_slope_sd and self.lag_y:
            raise ValueError("unit_slope_sd needs x1 as the first regressor; drop lag_y")

    @property
    def n_factors(self) -> int:
        """Number of factors the estimators fit: ``fit_r``, or the true ``r``."""
        return self.r if self.fit_r is None else self.fit_r

    def simulate(self, seed: int) -> SimulatedPanel:
        """Draw one panel and the quantities that generated it."""
        rng = np.random.default_rng(seed)
        beta = np.asarray(self.beta, dtype=float)
        k = beta.size

        loadings = rng.normal(size=(self.n, self.r)) + self.factor_mean
        factors = rng.normal(size=(self.t, self.r)) + self.factor_mean
        if self.factor_strength is not None:
            loadings[:, -1] *= self.factor_strength
        interactive = loadings @ factors.T

        unit_fe = rng.normal(size=self.n) if self.additive_unit_fe else np.zeros(self.n)
        time_fe = rng.normal(size=self.t) if self.additive_time_fe else np.zeros(self.t)
        eta = _ar1(rng.normal(size=(self.n, self.t, k)), self.ar1)
        noise = _ar1(rng.normal(size=(self.n, self.t)), self.ar1)

        unit_scale = np.ones(self.n)
        if self.hetero_unit:
            unit_scale = np.exp(self.hetero_unit * loadings[:, 0] / 2)
        time_scale = np.ones(self.t)
        if self.hetero_time:
            time_scale = np.exp(self.hetero_time * factors[:, 0] / 2)
        epsilon = self.sigma * unit_scale[:, None] * time_scale[None, :] * noise

        covariates = (
            self.x_loading * interactive[:, :, None]
            + self.x_unit_loading * loadings.sum(axis=1)[:, None, None]
            + self.x_time_loading * factors.sum(axis=1)[None, :, None]
            + eta
        )
        trend, controls = self._group_trends(seed)
        covariates = covariates + self.x_trend_loading * trend[:, :, None]
        shifts = self._slope_shifts(seed)
        weights = None
        if self.cell_hetero:
            cell_scale = np.exp(self.cell_hetero * rng.normal(size=(self.n, self.t)) / 2)
            epsilon = epsilon * cell_scale
            weights = cell_scale**-2
        outcome = (
            np.einsum("ntk,k->nt", covariates, beta)
            + unit_fe[:, None]
            + time_fe[None, :]
            + interactive
            + trend
            + shifts[:, None] * covariates[:, :, 0]
            + epsilon
        )

        covariate_names = tuple(f"x{j}" for j in range(1, k + 1))
        if self.unit_slope_sd:
            per_unit = covariates[:, :, :1] * np.eye(self.n)[:, None, :]
            covariates = np.concatenate([per_unit, covariates[:, :, 1:]], axis=2)
            covariate_names = (*(f"x1_{i}" for i in range(self.n)), *covariate_names[1:])
            beta = np.r_[beta[0] + shifts, beta[1:]]
        if self.lag_y:
            outcome = _accumulate(outcome, self.lag_y)
            lagged = np.concatenate([np.zeros((self.n, 1)), outcome[:, :-1]], axis=1)
            covariates = np.concatenate([lagged[:, :, None], covariates], axis=2)
            covariate_names = ("ylag", *covariate_names)
            beta = np.r_[self.lag_y, beta]
        if self.missing_on_shock:
            observed = _shock_mask(rng, noise, self.missing_rate, self.missing_on_shock)
        else:
            observed = _observed_mask(rng, self.n, self.t, self.missing_rate)
        if self.lag_y:
            observed[:, 0] = False  # the first period only supplies the lag
        unit_index, time_index = np.where(observed)
        frame = {
            "i": unit_index,
            "t": time_index,
            "y": outcome[unit_index, time_index],
        }
        for j, name in enumerate(covariate_names):
            frame[name] = covariates[unit_index, time_index, j]
        for name, values in controls.items():
            frame[name] = values[unit_index, time_index]
        if weights is not None:
            frame["w"] = weights[unit_index, time_index]

        panel = PanelData(
            frame,
            unit="i",
            time="t",
            outcome="y",
            covariates=(*covariate_names, *controls),
            weights=None if weights is None else "w",
        )
        first = 1 if self.lag_y else 0
        return SimulatedPanel(
            panel=panel,
            covariates=covariates[:, first:],
            signal=(outcome - epsilon)[:, first:],
            beta=beta,
            loadings=loadings,
            factors=factors,
            unit_fe=unit_fe,
            time_fe=time_fe,
            epsilon=epsilon[:, first:],
            dgp=self,
            seed=seed,
        )

    def _slope_shifts(self, seed: int) -> np.ndarray:
        """Each unit's ``beta_i - beta_1`` on ``x1``, or zeros without unit slopes."""
        if not self.unit_slope_sd:
            return np.zeros(self.n)
        return self.unit_slope_sd * np.random.default_rng([seed, 2]).normal(size=self.n)

    def _group_trends(self, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Each group's trend on the grid, and the control columns, or zeros and none."""
        if not self.trend_group:
            return np.zeros((self.n, self.t)), {}
        n_groups = self.n // self.trend_group
        groups = np.arange(self.n) % n_groups
        s = np.arange(self.t) / (self.t - 1)
        slopes = np.random.default_rng([seed, 1]).normal(size=(n_groups, 2))
        trend = slopes[groups, :1] * s + slopes[groups, 1:] * s**2
        controls = {
            f"g{power}_{g}": np.outer(groups == g, s**power).astype(float)
            for power in (1, 2)
            for g in range(1, n_groups)
        }
        return trend, controls


@dataclass
class SimulatedPanel:
    """One draw from :class:`LinearIFEDGP`, including the ground truth.

    ``covariates`` ``(N, T', K)`` and ``signal`` ``(N, T')`` cover every cell
    of the panel's periods, observed or not; ``signal`` is ``Y - ε``.
    """

    panel: PanelData
    covariates: np.ndarray
    signal: np.ndarray
    beta: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    unit_fe: np.ndarray
    time_fe: np.ndarray
    epsilon: np.ndarray
    dgp: LinearIFEDGP
    seed: int

    @property
    def covariate_names(self) -> tuple[str, ...]:
        """Scored covariates: ``ylag`` first with a lagged outcome, then ``x1 .. xK``.

        With unit slopes, ``x1_0 .. x1_{N-1}`` stand in for ``x1``. The panel's
        own list adds the trend controls after these.
        """
        return tuple(self.panel.spec.covariates)[: self.beta.size]

    def force(self) -> str:
        """Additive-effect switch in the vocabulary used by the R estimators."""
        unit = self.dgp.additive_unit_fe
        time = self.dgp.additive_time_fe
        if unit and time:
            return "two-way"
        if unit:
            return "unit"
        if time:
            return "time"
        return "none"
