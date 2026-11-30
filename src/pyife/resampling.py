"""Inference by refitting: the unit bootstrap and the split-panel jackknife.

Both work for any estimator, because they only refit a copy of
``results.model`` on other panels.

* :func:`unit_bootstrap` resamples whole units with replacement, so a unit
  keeps its time path, and each draw re-estimates ``Λ`` and ``F``. It allows
  serial correlation within a unit, like clustering by unit. This is the
  nonparametric bootstrap of ``fect`` and ``gsynth``.
* :func:`split_panel_jackknife` removes the ``O(1/N)`` and ``O(1/T)`` biases
  by refitting on half panels (Fernández-Val & Weidner 2016).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pyife.results import IFEResults


def unit_bootstrap(results: IFEResults, *, reps: int, seed: int | None) -> np.ndarray | None:
    """Covariance of ``β̂`` over ``reps`` unit-resampled refits.

    Each refit starts from the full-sample least-squares ``β̂``, when the
    estimator takes a ``start``. The objective has local minima, and from
    fresh starts some refits land in another one, which inflates the spread
    (SE/SD 2.4 on the benchmark's ``strong_x`` design). Duplicated units get
    new labels. Warnings inside draws are silenced. Draws that fail are
    skipped, with one warning that counts them. Returns None when fewer than
    two draws succeed.
    """
    if reps < 2:
        raise ValueError("reps must be >= 2")
    panel = results.panel
    changes: dict = {"cov_type": None}
    if "start" in {field.name for field in dataclasses.fields(results.model)}:
        fitted = (
            results.params if results.params_uncorrected is None else results.params_uncorrected
        )
        changes["start"] = fitted.to_numpy()
    model = dataclasses.replace(results.model, **changes)
    rng = np.random.default_rng(seed)
    counts = np.bincount(panel.unit_codes, minlength=panel.n_units)
    rows_of = np.split(np.argsort(panel.unit_codes, kind="stable"), np.cumsum(counts)[:-1])

    draws = []
    for _ in range(reps):
        picks = rng.integers(0, panel.n_units, size=panel.n_units)
        rows = np.concatenate([rows_of[i] for i in picks])
        labels = np.repeat(np.arange(panel.n_units), counts[picks])
        frame = panel.frame.iloc[rows].assign(**{panel.spec.unit: labels})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                draws.append(model.fit(panel.with_frame(frame)).params.to_numpy())
            except (ValueError, np.linalg.LinAlgError):
                continue
    if len(draws) < reps:
        warnings.warn(
            f"{reps - len(draws)} of {reps} bootstrap draws failed and were skipped",
            RuntimeWarning,
            stacklevel=3,
        )
    if len(draws) < 2:
        return None
    return np.atleast_2d(np.cov(np.asarray(draws), rowvar=False))


def split_panel_jackknife(results: IFEResults) -> np.ndarray:
    """Split-panel jackknife ``β̃ = 3β̂ - β̄_units - β̄_time``.

    ``β̄_units`` averages the fits on the first and second half of the units
    (in code order, all periods kept); ``β̄_time`` averages the fits on the
    first and second half of the periods (all units kept). Contiguous time
    halves keep serial dependence intact.
    """
    panel = results.panel
    model = dataclasses.replace(results.model, cov_type=None, bias_correction=None)

    def mean_of_halves(first: np.ndarray) -> np.ndarray:
        try:
            fits = [model.fit(panel.subset(rows)).params.to_numpy() for rows in (first, ~first)]
        except ValueError as exc:
            raise ValueError(
                "The split-panel jackknife refits on half the units and half the periods, "
                f"and a half panel cannot be fitted: {exc} Controls specific to a block of "
                "units or periods vanish from some halves."
            ) from exc
        return (fits[0] + fits[1]) / 2

    by_units = mean_of_halves(panel.unit_codes < panel.n_units // 2)
    by_time = mean_of_halves(panel.time_codes < panel.n_times // 2)
    return 3 * results.params.to_numpy() - by_units - by_time
