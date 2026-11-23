"""Parametric data-generating process for the linear interactive fixed effects model.

One draw follows

    lambda_i ~ N(0, I_R),   f_t ~ N(0, I_R)
    eta_it ~ N(0, I_K),     epsilon_it ~ N(0, sigma^2)

    X_it = x_loading * (lambda_i' f_t) + eta_it
    Y_it = X_it' beta + alpha_i + gamma_t + lambda_i' f_t + epsilon_it

``alpha_i`` and ``gamma_t`` are standard normal when the matching flag is set,
and zero otherwise. Those flags add the additive effects beside the ``R``
interactive factors. They do not replace the factors. Two-way fixed effects
are the special case ``R = 0`` with both flags on, which drops ``lambda_i' f_t``.

``x_loading`` is the endogeneity knob: at zero, ``X`` is independent of the
factors and ordinary least squares is consistent for ``beta``. ``missing_rate``
drops that share of cells at random. Every unit and every time keeps at least
one cell, so ``N`` and ``T`` stay the design dimensions. There is no extra
intercept in the outcome equation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyife import PanelData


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
    sigma: float = 1.0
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

    def simulate(self, seed: int) -> SimulatedPanel:
        """Draw one panel and the quantities that generated it."""
        rng = np.random.default_rng(seed)
        beta = np.asarray(self.beta, dtype=float)
        k = beta.size

        loadings = rng.normal(size=(self.n, self.r))
        factors = rng.normal(size=(self.t, self.r))
        interactive = loadings @ factors.T

        unit_fe = rng.normal(size=self.n) if self.additive_unit_fe else np.zeros(self.n)
        time_fe = rng.normal(size=self.t) if self.additive_time_fe else np.zeros(self.t)
        eta = rng.normal(size=(self.n, self.t, k))
        epsilon = rng.normal(scale=self.sigma, size=(self.n, self.t))

        covariates = self.x_loading * interactive[:, :, None] + eta
        outcome = (
            np.einsum("ntk,k->nt", covariates, beta)
            + unit_fe[:, None]
            + time_fe[None, :]
            + interactive
            + epsilon
        )

        covariate_names = tuple(f"x{j}" for j in range(1, k + 1))
        observed = _observed_mask(rng, self.n, self.t, self.missing_rate)
        unit_index, time_index = np.where(observed)
        frame = {
            "i": unit_index,
            "t": time_index,
            "y": outcome[unit_index, time_index],
        }
        for j, name in enumerate(covariate_names):
            frame[name] = covariates[unit_index, time_index, j]

        panel = PanelData.from_long(
            frame,
            unit="i",
            time="t",
            outcome="y",
            covariates=covariate_names,
        )
        return SimulatedPanel(
            panel=panel,
            beta=beta,
            loadings=loadings,
            factors=factors,
            unit_fe=unit_fe,
            time_fe=time_fe,
            epsilon=epsilon,
            dgp=self,
            seed=seed,
        )


@dataclass
class SimulatedPanel:
    """One draw from :class:`LinearIFEDGP`, including the ground truth."""

    panel: PanelData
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
        """Covariate column names, ``x1 .. xK``."""
        return tuple(self.panel.spec.covariates)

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


if __name__ == "__main__":
    world = LinearIFEDGP(n=100, t=240, r=1, beta=(1.0,), x_loading=1.0).simulate(0)
    print(world.panel.summary())
