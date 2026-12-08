"""Monte Carlo checks of what the β tables do not see, run by ``benchmark.py``.

* **Choosing R**: share of draws where each criterion of ``select_n_factors``
  picks the true number of factors. Cross-validation is left out: one CV
  draw costs 80 to 300 times the information criteria.
* **Factor bands**: share of periods where the 95% band of ``f̂_t`` from
  ``factor_standard_errors`` covers the true factor, rotated into the
  estimated basis (Bai 2003 bands are for ``H'f_t``).
* **Imputation**: error of ``predict`` on missing cells against the true
  signal ``Xβ + α + γ + λ'f``, relative to the noise SD.

Each study takes one design and returns one row of its table. Draw ``rep``
uses seed ``seed + rep``, as in the main benchmark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from designs import DESIGNS
from dgp import SimulatedPanel

from pyife import LinearIFE, factor_standard_errors, select_n_factors


def selection(name: str, reps: int, seed: int, max_iter: int) -> dict:
    """Share of draws where each criterion picks the true ``R``."""
    dgp = DESIGNS[name].dgp
    hits: dict[str, list[bool]] = {}
    for rep in range(reps):
        choice = select_n_factors(
            dgp.simulate(seed + rep).panel,
            r_max=4,
            additive_unit_fe=dgp.additive_unit_fe,
            additive_time_fe=dgp.additive_time_fe,
            max_iter=max_iter,
        )
        for criterion, r in choice.selected.items():
            hits.setdefault(criterion, []).append(r == dgp.r)
    return {"design": name, **{k: float(np.mean(v)) for k, v in hits.items()}}


def bands(name: str, reps: int, seed: int, max_iter: int) -> dict:
    """Coverage of the 95% pointwise bands of ``f̂_t``."""
    covered = []
    for rep in range(reps):
        world = DESIGNS[name].dgp.simulate(seed + rep)
        fit = _model(world, max_iter).fit(world.panel)
        se, _ = factor_standard_errors(fit)
        rotation, *_ = np.linalg.lstsq(world.factors, fit.factors, rcond=None)
        target = world.factors @ rotation
        covered.append(np.abs(fit.factors - target) <= 1.96 * se.to_numpy())
    return {"design": name, "coverage": float(np.mean(covered))}


def imputation(name: str, reps: int, seed: int, max_iter: int) -> dict:
    """RMSE of the predicted signal on missing and observed cells, over the noise SD."""
    dgp = DESIGNS[name].dgp
    missing, observed = [], []
    for rep in range(reps):
        world = dgp.simulate(seed + rep)
        fit = _model(world, max_iter).fit(world.panel)
        cells, signal = _every_cell(world)
        error = (fit.predict(cells).to_numpy() - signal) / dgp.sigma
        seen = world.panel.observation_mask().ravel()
        missing.append(error[~seen])
        observed.append(error[seen])
    return {
        "design": name,
        "rmse_missing": float(np.sqrt(np.mean(np.concatenate(missing) ** 2))),
        "rmse_observed": float(np.sqrt(np.mean(np.concatenate(observed) ** 2))),
    }


# (title, study, designs), in report order.
STUDIES = (
    (
        "Choosing R: share of draws picking the true R",
        selection,
        ("baseline", "k2_r2", "miss20", "twoway_fe", "hetero_both"),
    ),
    (
        "Factor bands: coverage of the 95% band of f_t",
        bands,
        ("baseline", "miss20", "hetero_both"),
    ),
    (
        "Imputation: RMSE / sigma of the predicted signal",
        imputation,
        ("miss20", "miss40", "weighted_miss20", "mnar"),
    ),
)


def _model(world: SimulatedPanel, max_iter: int) -> LinearIFE:
    dgp = world.dgp
    return LinearIFE(
        n_factors=dgp.n_factors,
        additive_unit_fe=dgp.additive_unit_fe,
        additive_time_fe=dgp.additive_time_fe,
        cov_type=None,
        max_iter=max_iter,
    )


def _every_cell(world: SimulatedPanel) -> tuple[pd.DataFrame, np.ndarray]:
    """All cells of the panel's grid in (unit, period) order, and their true signal."""
    panel = world.panel
    units, times = np.meshgrid(np.arange(panel.n_units), np.arange(panel.n_times), indexing="ij")
    units, times = units.ravel(), times.ravel()
    cells = pd.DataFrame({"i": panel.units[units], "t": panel.times[times]})
    for j, name in enumerate(world.covariate_names):
        cells[name] = world.covariates[units, times, j]
    return cells, world.signal[units, times]
