"""Long-format ``(i, t)`` panel container and the within transform.

Notation follows ``docs/notation.md``:

* Units ``i = 1, …, N`` and time periods ``t = 1, …, T``.
* Outcome ``Y_it``, covariates ``X_it``, optional exposure/offset ``o_it``.
* Multiplicative factors ``λ_i' f_t`` and optional additive FEs ``α_i``, ``γ_t``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd


def _squeeze_effect(effects: np.ndarray | None, squeezed: bool) -> np.ndarray | None:
    """Copy of ``effects``, flattened to 1d when the input was 1d."""
    if effects is None:
        return None
    return effects[:, 0].copy() if squeezed else effects.copy()


def _as_columns(values: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return ``(n_obs, K)`` and whether the input was one-dimensional."""
    if values.ndim == 1:
        return values.reshape(-1, 1), True
    if values.ndim == 2:
        return values, False
    raise ValueError("demean expects a 1d or 2d array in observation order")


def _group_means(
    values: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
    mass: np.ndarray,
    weights: np.ndarray | None,
) -> np.ndarray:
    """Observation-weighted mean of each column inside each group."""
    sums = np.zeros((n_groups, values.shape[1]), dtype=float)
    if values.shape[1] == 0 or values.shape[0] == 0:
        return sums
    weighted = values if weights is None else values * weights[:, None]
    np.add.at(sums, codes, weighted)
    means = np.zeros_like(sums)
    np.divide(sums, mass[:, None], out=means, where=mass[:, None] > 0)
    return means


def _weighted_average(effects: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Column means of ``effects`` weighted by each group's ``mass``."""
    total = mass.sum()
    if total == 0:
        return np.zeros(effects.shape[1], dtype=float)
    return (effects * mass[:, None]).sum(axis=0) / total


def _center_effects(
    unit_effects: np.ndarray | None,
    time_effects: np.ndarray | None,
    unit_mass: np.ndarray,
    time_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Split a constant out of the unit and time effects.

    The sum ``grand + unit_effects[i] + time_effects[t]`` is unchanged.
    On a balanced panel the centered effects sum to zero, which is the
    decomposition in ``docs/linear_ife.md``.
    """
    if unit_effects is None and time_effects is None:
        return np.zeros(0, dtype=float), None, None
    reference = unit_effects if unit_effects is not None else time_effects
    assert reference is not None
    width = reference.shape[1]
    grand_unit = np.zeros(width, dtype=float)
    grand_time = np.zeros(width, dtype=float)
    if unit_effects is not None:
        grand_unit = _weighted_average(unit_effects, unit_mass)
        unit_effects = unit_effects - grand_unit
    if time_effects is not None:
        grand_time = _weighted_average(time_effects, time_mass)
        time_effects = time_effects - grand_time
    return grand_unit + grand_time, unit_effects, time_effects


@dataclass
class _WrappedValues:
    """Remember whether demean should hand back an array, Series, or DataFrame."""

    array: np.ndarray
    index: pd.Index | None = None
    columns: pd.Index | None = None
    name: Any = None

    @classmethod
    def parse(cls, values: np.ndarray | pd.Series | pd.DataFrame) -> _WrappedValues:
        """Split ``values`` into an array and its pandas labels."""
        if isinstance(values, pd.DataFrame):
            return cls(values.to_numpy(dtype=float), index=values.index, columns=values.columns)
        if isinstance(values, pd.Series):
            return cls(values.to_numpy(dtype=float), index=values.index, name=values.name)
        return cls(np.asarray(values))

    def wrap(self, array: np.ndarray) -> np.ndarray | pd.Series | pd.DataFrame:
        """Put the stored pandas labels back on ``array``."""
        if self.columns is not None:
            return pd.DataFrame(array, index=self.index, columns=self.columns)
        if self.index is not None:
            return pd.Series(array, index=self.index, name=self.name)
        return array


@dataclass(frozen=True)
class DemeanInfo:
    """Means removed by :meth:`PanelData.demean`.

    On observed rows the transform inverts as

    ``value = demeaned + grand_mean + unit_effects[i] + time_effects[t]``,

    with a missing effect omitted. ``unit_effects`` and ``time_effects`` are
    centered at zero with the same observation weights used to demean, so on a
    balanced panel they sum to zero. ``grand_mean`` carries the level.
    """

    grand_mean: np.ndarray
    unit_effects: np.ndarray | None
    time_effects: np.ndarray | None
    unit: bool
    time: bool
    intercept: bool


@dataclass(frozen=True)
class PanelSpec:
    """Column roles for a long-format panel table.

    Parameters
    ----------
    unit
        Cross-section identifier column (``i``).
    time
        Time identifier column (``t``).
    outcome
        Dependent variable column (``Y_it``).
    covariates
        Regressor columns (``X_it``). Empty means no regressors.
    exposure
        Optional exposure or offset column for count models. Read as raw
        ``o_it`` when ``log_exposure`` is False, or as ``log(o_it)`` when it
        is True.
    log_exposure
        If True, ``exposure`` already holds ``log(o_it)``. If False, the raw
        exposure is logged internally.
    weights
        Optional observation weight column.
    """

    unit: str
    time: str
    outcome: str
    covariates: tuple[str, ...] = ()
    exposure: str | None = None
    log_exposure: bool = False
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
        Long-format table with one row per observed ``(i, t)``.
    spec
        Column roles.

    Raises
    ------
    ValueError
        If a required column is missing, a ``(unit, time)`` pair repeats, or
        a required column holds NaN.
    """

    def __init__(self, frame: pd.DataFrame, spec: PanelSpec) -> None:
        required = [spec.unit, spec.time, spec.outcome, *spec.covariates]
        if spec.exposure is not None:
            required.append(spec.exposure)
        if spec.weights is not None:
            required.append(spec.weights)

        missing_cols = [c for c in required if c not in frame.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        if frame.duplicated([spec.unit, spec.time]).any():
            raise ValueError("Duplicate (unit, time) pairs are not allowed")
        if frame[required].isna().any().any():
            raise ValueError(
                "Observed rows contain NaN in outcome/covariates/exposure/weights; "
                "drop or impute before constructing PanelData"
            )

        self.frame = frame.reset_index(drop=True).copy()
        self.spec = spec

        self._units = pd.Index(self.frame[spec.unit]).unique().to_numpy()
        self._times = pd.Index(self.frame[spec.time]).unique().sort_values().to_numpy()
        unit_index = {u: j for j, u in enumerate(self._units)}
        time_index = {t: j for j, t in enumerate(self._times)}
        self._unit_codes = self.frame[spec.unit].map(unit_index).to_numpy(dtype=int)
        self._time_codes = self.frame[spec.time].map(time_index).to_numpy(dtype=int)

    @classmethod
    def from_long(
        cls,
        data: pd.DataFrame | Mapping[str, Iterable[Any]],
        *,
        unit: str,
        time: str,
        outcome: str,
        covariates: Sequence[str] = (),
        exposure: str | None = None,
        log_exposure: bool = False,
        weights: str | None = None,
    ) -> PanelData:
        """Build a panel from a long-format table.

        Parameters
        ----------
        data
            DataFrame, or a mapping of column name to values.
        unit, time, outcome, covariates, exposure, log_exposure, weights
            Column roles. See :class:`PanelSpec`.

        Returns
        -------
        PanelData
            The validated panel.
        """
        spec = PanelSpec(
            unit=unit,
            time=time,
            outcome=outcome,
            covariates=tuple(covariates),
            exposure=exposure,
            log_exposure=log_exposure,
            weights=weights,
        )
        return cls(frame=pd.DataFrame(data), spec=spec)

    # ------------------------------------------------------------------
    # Dimensions and balance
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
        denom = self.n_units * self.n_times
        return 1.0 if denom == 0 else self.n_obs / denom

    # ------------------------------------------------------------------
    # Long-format accessors
    # ------------------------------------------------------------------
    @cached_property
    def y(self) -> np.ndarray:
        """Outcome, shape ``(n_obs,)``. Read once and read-only."""
        return _read_only(self.frame[self.spec.outcome].to_numpy(dtype=float))

    @cached_property
    def X(self) -> np.ndarray:
        """Covariates, shape ``(n_obs, K)``. Read once and read-only."""
        if not self.spec.covariates:
            return _read_only(np.empty((self.n_obs, 0), dtype=float))
        return _read_only(self.frame.loc[:, list(self.spec.covariates)].to_numpy(dtype=float))

    @cached_property
    def exposure(self) -> np.ndarray | None:
        """Log exposure ``log(o_it)``, shape ``(n_obs,)``, or None. Read once and read-only.

        Raises
        ------
        ValueError
            If a raw exposure is not strictly positive.
        """
        if self.spec.exposure is None:
            return None
        values = self.frame[self.spec.exposure].to_numpy(dtype=float)
        if self.spec.log_exposure:
            return _read_only(values)
        if np.any(values <= 0):
            raise ValueError("Raw exposure must be strictly positive")
        return _read_only(np.log(values))

    @cached_property
    def weights(self) -> np.ndarray | None:
        """Observation weights, shape ``(n_obs,)``, or None. Read once and read-only."""
        if self.spec.weights is None:
            return None
        return _read_only(self.frame[self.spec.weights].to_numpy(dtype=float))

    @property
    def unit_codes(self) -> np.ndarray:
        """Unit code ``0..N-1`` of each row."""
        return self._unit_codes

    @property
    def time_codes(self) -> np.ndarray:
        """Time code ``0..T-1`` of each row."""
        return self._time_codes

    # ------------------------------------------------------------------
    # Dense panel views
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

        Returns
        -------
        numpy.ndarray
            Shape ``(N, T)`` for 1d input, ``(N, T, K)`` for 2d input.
        """
        array = np.asarray(values, dtype=float)
        if array.shape[0] != self.n_obs:
            raise ValueError(
                f"Expected {self.n_obs} rows in observation order, got shape {array.shape}"
            )
        if array.ndim == 1:
            out = np.full((self.n_units, self.n_times), fill, dtype=float)
            out[self.unit_codes, self.time_codes] = array
            return out
        if array.ndim == 2:
            out = np.full((self.n_units, self.n_times, array.shape[1]), fill, dtype=float)
            if array.shape[1]:
                out[self.unit_codes, self.time_codes, :] = array
            return out
        raise ValueError("values must be 1d or 2d in observation order")

    def to_dense_outcome(self, fill: float = np.nan) -> np.ndarray:
        """Return ``Y`` as an ``(N, T)`` array; unobserved cells are ``fill``."""
        return self.to_dense(self.y, fill=fill)

    def to_dense_covariates(self, fill: float = np.nan) -> np.ndarray:
        """Return ``X`` as an ``(N, T, K)`` array; unobserved cells are ``fill``."""
        return self.to_dense(self.X, fill=fill)

    def to_dense_offset(self, fill: float = 0.0) -> np.ndarray:
        """Return the log exposure as ``(N, T)``; unobserved cells are ``fill``."""
        offset = np.full((self.n_units, self.n_times), fill, dtype=float)
        if self.exposure is not None:
            offset[self.unit_codes, self.time_codes] = self.exposure
        return offset

    def subset(self, rows: np.ndarray) -> PanelData:
        """Panel of the selected rows: a boolean mask or positions in ``frame``.

        Units and periods with no selected row drop out, and codes are rebuilt.
        """
        return PanelData(self.frame.iloc[np.asarray(rows)], self.spec)

    # ------------------------------------------------------------------
    # Within transform
    # ------------------------------------------------------------------
    def demean(
        self,
        values: np.ndarray | pd.Series | pd.DataFrame,
        *,
        unit: bool = False,
        time: bool = False,
        intercept: bool = False,
        weights: np.ndarray | None = None,
        return_info: bool = False,
    ) -> np.ndarray | pd.Series | pd.DataFrame | tuple[Any, DemeanInfo]:
        """Remove additive unit effects, time effects, or a grand mean.

        This is the within transform used by the linear IFE solver. It mirrors
        ``linearmodels`` ``PanelData.demean``, where ``unit`` is their
        ``entity`` flag. Each column is demeaned with its own means. Rows are
        matched by position, not by index label.

        Two-way demeaning alternates unit and time means until both are flat.
        On a balanced, unweighted panel the first pass is already exact
        (``Z - unit mean - time mean + grand mean``).

        Parameters
        ----------
        values
            Values in ``frame`` row order, shape ``(n_obs,)`` or ``(n_obs, K)``.
            A Series or DataFrame comes back as the same type.
        unit
            Subtract each unit's mean.
        time
            Subtract each time period's mean.
        intercept
            Subtract the grand mean. Only acts when ``unit`` and ``time`` are
            both False; either of those already removes the level.
        weights
            Optional strictly positive weights, shape ``(n_obs,)``. Pass
            ``panel.weights`` to use the panel's weight column.
        return_info
            If True, also return the :class:`DemeanInfo` that
            :meth:`restore` uses to add the means back.

        Returns
        -------
        demeaned : numpy.ndarray, pandas.Series, or pandas.DataFrame
            Same shape and type as ``values``.
        info : DemeanInfo
            Only when ``return_info`` is True.

        Raises
        ------
        ValueError
            If ``values`` has the wrong number of rows or is not finite, or
            ``weights`` is invalid.
        RuntimeError
            If two-way demeaning does not converge.
        """
        wrapped = _WrappedValues.parse(values)
        array = np.array(wrapped.array, dtype=float, copy=True)
        columns, squeezed = _as_columns(array)
        if columns.shape[0] != self.n_obs:
            raise ValueError(
                f"Expected {self.n_obs} rows in observation order, got shape {array.shape}"
            )
        if not np.isfinite(columns).all():
            raise ValueError("demean input must be finite")

        weight_array = self._validated_weights(weights)
        unit_mass = np.bincount(
            self.unit_codes, weights=weight_array, minlength=self.n_units
        ).astype(float)
        time_mass = np.bincount(
            self.time_codes, weights=weight_array, minlength=self.n_times
        ).astype(float)

        out, grand, unit_effects, time_effects = self._demean_columns(
            columns,
            unit=unit,
            time=time,
            intercept=intercept,
            weights=weight_array,
            unit_mass=unit_mass,
            time_mass=time_mass,
        )
        restored = wrapped.wrap(out[:, 0] if squeezed else out)
        if not return_info:
            return restored
        info = DemeanInfo(
            grand_mean=np.asarray(grand[0] if squeezed else grand),
            unit_effects=_squeeze_effect(unit_effects, squeezed),
            time_effects=_squeeze_effect(time_effects, squeezed),
            unit=unit,
            time=time,
            intercept=intercept,
        )
        return restored, info

    def restore(
        self,
        demeaned: np.ndarray | pd.Series | pd.DataFrame,
        info: DemeanInfo,
    ) -> np.ndarray | pd.Series | pd.DataFrame:
        """Add back the means recorded in ``info``.

        Parameters
        ----------
        demeaned
            Output of :meth:`demean`, in ``frame`` row order.
        info
            The :class:`DemeanInfo` returned with it.

        Returns
        -------
        numpy.ndarray, pandas.Series, or pandas.DataFrame
            Same shape and type as ``demeaned``.
        """
        wrapped = _WrappedValues.parse(demeaned)
        columns, squeezed = _as_columns(np.asarray(wrapped.array, dtype=float))
        if columns.shape[0] != self.n_obs:
            raise ValueError(
                f"Expected {self.n_obs} rows in observation order, got shape {columns.shape}"
            )
        grand = np.reshape(np.asarray(info.grand_mean, dtype=float), -1)
        if columns.shape[1] != 0 and grand.size != columns.shape[1]:
            raise ValueError("grand_mean does not match the number of columns")
        out = columns + grand
        if info.unit_effects is not None:
            unit = np.asarray(info.unit_effects, dtype=float).reshape(self.n_units, -1)
            out = out + unit[self.unit_codes]
        if info.time_effects is not None:
            time = np.asarray(info.time_effects, dtype=float).reshape(self.n_times, -1)
            out = out + time[self.time_codes]
        return wrapped.wrap(out[:, 0] if squeezed else out)

    def _validated_weights(self, weights: np.ndarray | None) -> np.ndarray | None:
        """Check that weights are a positive, finite ``(n_obs,)`` vector."""
        if weights is None:
            return None
        array = np.asarray(weights, dtype=float)
        if array.shape != (self.n_obs,):
            raise ValueError(f"weights must have shape ({self.n_obs},), got {array.shape}")
        if not np.isfinite(array).all() or np.any(array <= 0):
            raise ValueError("weights must be strictly positive and finite")
        return array

    def _demean_columns(
        self,
        columns: np.ndarray,
        *,
        unit: bool,
        time: bool,
        intercept: bool,
        weights: np.ndarray | None,
        unit_mass: np.ndarray,
        time_mass: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Demean ``(n_obs, K)`` columns and return the centered effects removed."""
        width = columns.shape[1]
        if width == 0 or not (unit or time or intercept):
            return columns.copy(), np.zeros(width), None, None

        if unit and time:
            out, unit_effects, time_effects = self._demean_two_way(
                columns, weights, unit_mass, time_mass
            )
            grand, unit_effects, time_effects = _center_effects(
                unit_effects, time_effects, unit_mass, time_mass
            )
            return out, grand, unit_effects, time_effects

        if unit or time:
            codes = self.unit_codes if unit else self.time_codes
            n_groups = self.n_units if unit else self.n_times
            mass = unit_mass if unit else time_mass
            means = _group_means(columns, codes, n_groups, mass, weights)
            out = columns - means[codes]
            if unit:
                grand, unit_effects, time_effects = _center_effects(
                    means, None, unit_mass, time_mass
                )
            else:
                grand, unit_effects, time_effects = _center_effects(
                    None, means, unit_mass, time_mass
                )
            return out, grand, unit_effects, time_effects

        if weights is None:
            grand = columns.mean(axis=0)
        else:
            grand = np.average(columns, axis=0, weights=weights)
        return columns - grand, grand, None, None

    def _demean_two_way(
        self,
        columns: np.ndarray,
        weights: np.ndarray | None,
        unit_mass: np.ndarray,
        time_mass: np.ndarray,
        *,
        tol: float = 1e-12,
        max_iter: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project out unit and time means by alternating them.

        A balanced, unweighted panel is exact after the first pass; the second
        pass sees numerical zeros and stops. Otherwise it runs until both sets
        of means are below ``tol`` times the size of the data.
        """
        out = columns.copy()
        unit_effects = np.zeros((self.n_units, columns.shape[1]), dtype=float)
        time_effects = np.zeros((self.n_times, columns.shape[1]), dtype=float)
        scale = max(1.0, float(np.max(np.abs(columns))))
        for _ in range(max_iter):
            unit_means = _group_means(out, self.unit_codes, self.n_units, unit_mass, weights)
            out = out - unit_means[self.unit_codes]
            unit_effects += unit_means
            time_means = _group_means(out, self.time_codes, self.n_times, time_mass, weights)
            out = out - time_means[self.time_codes]
            time_effects += time_means
            movement = max(float(np.max(np.abs(unit_means))), float(np.max(np.abs(time_means))))
            if movement < tol * scale:
                break
        else:
            raise RuntimeError(
                f"Two-way demeaning did not converge in {max_iter} passes. "
                "Rescale the data or check for units and periods that barely overlap."
            )
        return out, unit_effects, time_effects

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Return a one-line description of the panel."""
        return (
            f"PanelData(N={self.n_units}, T={self.n_times}, n_obs={self.n_obs}, "
            f"K={self.n_covariates}, balanced={self.is_balanced}, "
            f"balance={self.balance_ratio:.3f}, "
            f"exposure={'yes' if self.spec.exposure else 'no'})"
        )

    def __repr__(self) -> str:
        return self.summary()


def _read_only(values: np.ndarray) -> np.ndarray:
    """Copy ``values`` and lock the copy, so a cached array cannot change."""
    values = np.array(values, dtype=float)
    values.flags.writeable = False
    return values
