"""Long-format ``(i, t)`` panel container.

Notation follows ``docs/linear_ife.md`` §1: units ``i = 1, …, N``, periods
``t = 1, …, T``, outcome ``Y_it``, covariates ``X_it``, and optional
observation weights. The class holds the table, integer codes, and dense
views. The math it offers (:meth:`PanelData.demean`) lives in
:mod:`pyife.projection`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from pyife.projection import project_out

_DEMEAN_TOL = 1e-12
_DEMEAN_SWEEPS = 1000


@dataclass(frozen=True)
class PanelSpec:
    """Column roles of a panel table; see :class:`PanelData`."""

    unit: str
    time: str
    outcome: str
    covariates: tuple[str, ...] = ()
    weights: str | None = None


class PanelData:
    """Balanced or unbalanced panel stored in long format.

    The constructor validates the table, then fixes an integer code for every
    unit and time. Long arrays (``y``, ``X``, ...) are in ``frame`` row order.
    Dense ``(N, T)`` and ``(N, T, K)`` views fill unobserved cells. A missing
    ``(i, t)`` row means the cell is not observed. A NaN inside an observed
    row is an error.

    Parameters
    ----------
    frame
        Long-format table with one row per observed ``(i, t)``: a DataFrame
        or a mapping of column name to values.
    unit, time
        Unit (``i``) and time (``t``) identifier columns.
    outcome
        Dependent variable column (``Y_it``).
    covariates
        Regressor columns (``X_it``). Empty means no regressors.
    weights
        Optional observation weight column.

    Raises
    ------
    ValueError
        If a required column is missing, a ``(unit, time)`` pair repeats, or
        a required column holds NaN.
    """

    def __init__(
        self,
        frame: pd.DataFrame | Mapping[str, Iterable[Any]],
        *,
        unit: str,
        time: str,
        outcome: str,
        covariates: Sequence[str] = (),
        weights: str | None = None,
    ) -> None:
        spec = PanelSpec(unit, time, outcome, tuple(covariates), weights)
        frame = pd.DataFrame(frame)
        required = [unit, time, outcome, *spec.covariates]
        if weights is not None:
            required.append(weights)
        missing_cols = [c for c in required if c not in frame.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        if frame.duplicated([unit, time]).any():
            raise ValueError("Duplicate (unit, time) pairs are not allowed")
        if frame[required].isna().any().any():
            raise ValueError(
                "Observed rows contain NaN in outcome/covariates/weights; "
                "drop or impute before constructing PanelData"
            )

        self.frame = frame.reset_index(drop=True).copy()
        self.spec = spec
        self._units = pd.Index(self.frame[unit]).unique().to_numpy()
        self._times = pd.Index(self.frame[time]).unique().sort_values().to_numpy()
        self._unit_codes = pd.Index(self._units).get_indexer(self.frame[unit])
        self._time_codes = pd.Index(self._times).get_indexer(self.frame[time])

    def with_frame(self, frame: pd.DataFrame) -> PanelData:
        """Panel of another table with the same column roles."""
        return PanelData(frame, **dataclasses.asdict(self.spec))

    def subset(self, rows: np.ndarray) -> PanelData:
        """Panel of the selected rows: a boolean mask or positions in ``frame``.

        Units and periods with no selected row drop out, and codes are rebuilt.
        """
        return self.with_frame(self.frame.iloc[np.asarray(rows)])

    # ------------------------------------------------------------------
    # Sizes
    # ------------------------------------------------------------------
    @property
    def n_obs(self) -> int:
        """Number of observed ``(i, t)`` cells."""
        return len(self.frame)

    @property
    def n_units(self) -> int:
        """Number of units ``N``."""
        return len(self._units)

    @property
    def n_times(self) -> int:
        """Number of time periods ``T``."""
        return len(self._times)

    @property
    def n_covariates(self) -> int:
        """Number of covariates ``K``."""
        return len(self.spec.covariates)

    @property
    def units(self) -> np.ndarray:
        """Unit labels in code order (order of first appearance)."""
        return self._units

    @property
    def times(self) -> np.ndarray:
        """Time labels in code order (sorted)."""
        return self._times

    @property
    def is_balanced(self) -> bool:
        """Whether every ``(i, t)`` cell is observed."""
        return self.n_obs == self.n_units * self.n_times

    @property
    def balance_ratio(self) -> float:
        """Share of the ``N × T`` grid that is observed."""
        cells = self.n_units * self.n_times
        return 1.0 if cells == 0 else self.n_obs / cells

    # ------------------------------------------------------------------
    # Long arrays, in row order
    # ------------------------------------------------------------------
    @cached_property
    def y(self) -> np.ndarray:
        """Outcome, shape ``(n_obs,)``. Read once and read-only."""
        return _read_only(self.frame[self.spec.outcome])

    @cached_property
    def X(self) -> np.ndarray:
        """Covariates, shape ``(n_obs, K)``. Read once and read-only."""
        return _read_only(self.frame[list(self.spec.covariates)])

    @cached_property
    def weights(self) -> np.ndarray | None:
        """Observation weights, shape ``(n_obs,)``, or None. Read once and read-only."""
        if self.spec.weights is None:
            return None
        return _read_only(self.frame[self.spec.weights])

    @property
    def unit_codes(self) -> np.ndarray:
        """Unit code ``0..N-1`` of each row."""
        return self._unit_codes

    @property
    def time_codes(self) -> np.ndarray:
        """Time code ``0..T-1`` of each row."""
        return self._time_codes

    @property
    def cells(self) -> np.ndarray:
        """Flat index of each row in the ``(N, T)`` grid: ``unit_code * T + time_code``."""
        return self.unit_codes * self.n_times + self.time_codes

    @property
    def shape(self) -> tuple[int, int]:
        """``(N, T)``."""
        return self.n_units, self.n_times

    # ------------------------------------------------------------------
    # Dense views
    # ------------------------------------------------------------------
    def observation_mask(self) -> np.ndarray:
        """Boolean ``(N, T)`` mask of observed cells."""
        mask = np.zeros((self.n_units, self.n_times), dtype=bool)
        mask[self.unit_codes, self.time_codes] = True
        return mask

    def to_dense(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Scatter a long array into an ``(N, T)`` or ``(N, T, K)`` grid.

        Indexing the grid with ``[unit_codes, time_codes]`` reads it back.

        Parameters
        ----------
        values
            Array in ``frame`` row order, shape ``(n_obs,)`` or ``(n_obs, K)``.
        fill
            Value for unobserved cells.
        """
        array = self._long(values)
        out = np.full((self.n_units, self.n_times, *array.shape[1:]), fill, dtype=float)
        out[self.unit_codes, self.time_codes] = array
        return out

    # ------------------------------------------------------------------
    # Within transform
    # ------------------------------------------------------------------
    def demean(
        self,
        values: np.ndarray,
        *,
        unit: bool = False,
        time: bool = False,
        intercept: bool = False,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Remove additive unit effects, time effects, or a grand mean.

        Each column is demeaned with its own (weighted) means, on the
        observed cells. Two-way demeaning alternates unit and time means
        until both are flat (:func:`pyife.projection.project_out`); on a
        balanced, unweighted panel the first pass is already exact.

        Parameters
        ----------
        values
            Values in ``frame`` row order, shape ``(n_obs,)`` or ``(n_obs, K)``.
        unit, time
            Subtract each unit's or each period's mean.
        intercept
            Subtract the grand mean. Only acts when ``unit`` and ``time`` are
            both False; either of those already removes the level.
        weights
            Optional strictly positive weights, shape ``(n_obs,)``. Pass
            ``panel.weights`` to use the panel's weight column.

        Returns
        -------
        numpy.ndarray
            Same shape as ``values``.

        Raises
        ------
        ValueError
            If ``values`` has the wrong number of rows or is not finite, or
            ``weights`` is invalid.
        RuntimeError
            If two-way demeaning does not converge.
        """
        array = self._long(values)
        if not np.isfinite(array).all():
            raise ValueError("demean input must be finite")
        if weights is None:
            weights = np.ones(self.n_obs)
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (self.n_obs,):
            raise ValueError(f"weights must have shape ({self.n_obs},), got {weights.shape}")
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("weights must be strictly positive and finite")
        fit = project_out(
            self.to_dense(array.reshape(self.n_obs, -1), fill=0.0),
            self.to_dense(weights, fill=0.0),
            np.ones((self.n_times, int(unit))),
            np.ones((self.n_units, int(time))),
            constant=intercept and not (unit or time),
            tol=_DEMEAN_TOL,
            max_sweeps=_DEMEAN_SWEEPS,
        )
        if not fit.converged:
            raise RuntimeError(
                f"Two-way demeaning did not converge in {_DEMEAN_SWEEPS} passes. "
                "Rescale the data or check for units and periods that barely overlap."
            )
        return fit.resid[self.unit_codes, self.time_codes].reshape(array.shape)

    def _long(self, values: np.ndarray) -> np.ndarray:
        """``values`` as floats, checked to have one row per observation."""
        array = np.asarray(values, dtype=float)
        if array.ndim not in (1, 2) or array.shape[0] != self.n_obs:
            raise ValueError(
                f"Expected {self.n_obs} rows in observation order, got shape {array.shape}"
            )
        return array

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"PanelData(N={self.n_units}, T={self.n_times}, n_obs={self.n_obs}, "
            f"K={self.n_covariates}, balanced={self.is_balanced}, "
            f"balance={self.balance_ratio:.3f})"
        )


def _read_only(values: pd.Series | pd.DataFrame) -> np.ndarray:
    """Copy ``values`` to a float array and lock it, so a cached array cannot change."""
    array = values.to_numpy(dtype=float, copy=True)
    array.flags.writeable = False
    return array
