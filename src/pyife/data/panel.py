"""Core (i, t) panel data structures for interactive fixed effects.

Notation follows ``docs/MATH_SPEC.md``:

* Units ``i = 1, …, N`` and time periods ``t = 1, …, T``.
* Outcome ``Y_it``, covariates ``X_it``, optional exposure/offset ``o_it``.
* Multiplicative factors ``λ_i' f_t`` and optional additive FEs ``α_i``, ``γ_t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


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
        Regressor columns (``X_it``). Empty means intercept-only / FE-only.
    exposure
        Optional exposure/offset column for count models (Poisson). Interpreted
        as ``o_it`` with mean ``o_it · exp(index)`` when ``log_exposure`` is
        False, or as an additive log-offset when ``log_exposure`` is True.
    log_exposure
        If True, ``exposure`` is already ``log(o_it)`` and enters the index
        additively. If False (default), the raw exposure is logged internally.
    weights
        Optional observation weights.
    """

    unit: str
    time: str
    outcome: str
    covariates: Sequence[str] = ()
    exposure: str | None = None
    log_exposure: bool = False
    weights: str | None = None


@dataclass
class PanelData:
    """Balanced or unbalanced panel stored in long format.

    The container validates identifiers, builds an observation mask, and exposes
    dense ``(N, T)`` / ``(N, T, K)`` views when useful for factor algorithms.
    Missing ``(i, t)`` cells are treated as unbalanced (not observed), distinct
    from observed NaNs in covariates which raise on construction.

    Parameters
    ----------
    frame
        Long-format DataFrame with one row per observed ``(i, t)``.
    spec
        Column role mapping.
    additive_unit_fe
        If True, the model may include additive unit effects ``α_i`` alongside
        multiplicative factors ``λ_i' f_t``.
    additive_time_fe
        If True, the model may include additive time effects ``γ_t``.
    """

    frame: pd.DataFrame
    spec: PanelSpec
    additive_unit_fe: bool = False
    additive_time_fe: bool = False
    _units: np.ndarray = field(init=False, repr=False)
    _times: np.ndarray = field(init=False, repr=False)
    _unit_index: dict[Any, int] = field(init=False, repr=False)
    _time_index: dict[Any, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        required = [self.spec.unit, self.spec.time, self.spec.outcome, *self.spec.covariates]
        if self.spec.exposure is not None:
            required.append(self.spec.exposure)
        if self.spec.weights is not None:
            required.append(self.spec.weights)

        missing_cols = [c for c in required if c not in self.frame.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        if self.frame.duplicated([self.spec.unit, self.spec.time]).any():
            raise ValueError("Duplicate (unit, time) pairs are not allowed")

        if self.frame[required].isna().any().any():
            raise ValueError(
                "Observed rows contain NaN in outcome/covariates/exposure/weights; "
                "drop or impute before constructing PanelData"
            )

        object.__setattr__(self, "frame", self.frame.reset_index(drop=True).copy())
        units = pd.Index(self.frame[self.spec.unit]).unique()
        times = pd.Index(self.frame[self.spec.time]).unique().sort_values()
        object.__setattr__(self, "_units", units.to_numpy())
        object.__setattr__(self, "_times", times.to_numpy())
        object.__setattr__(self, "_unit_index", {u: j for j, u in enumerate(self._units)})
        object.__setattr__(self, "_time_index", {t: j for j, t in enumerate(self._times)})

    # ------------------------------------------------------------------
    # Dimensions and balance
    # ------------------------------------------------------------------
    @property
    def n_obs(self) -> int:
        """Number of observed ``(i, t)`` cells."""
        return len(self.frame)

    @property
    def n_units(self) -> int:
        return len(self._units)

    @property
    def n_times(self) -> int:
        return len(self._times)

    @property
    def n_covariates(self) -> int:
        return len(self.spec.covariates)

    @property
    def units(self) -> np.ndarray:
        return self._units

    @property
    def times(self) -> np.ndarray:
        return self._times

    @property
    def is_balanced(self) -> bool:
        return self.n_obs == self.n_units * self.n_times

    @property
    def balance_ratio(self) -> float:
        denom = self.n_units * self.n_times
        return 1.0 if denom == 0 else self.n_obs / denom

    # ------------------------------------------------------------------
    # Long-format accessors
    # ------------------------------------------------------------------
    @property
    def y(self) -> np.ndarray:
        return self.frame[self.spec.outcome].to_numpy(dtype=float)

    @property
    def X(self) -> np.ndarray:
        if not self.spec.covariates:
            return np.empty((self.n_obs, 0), dtype=float)
        return self.frame.loc[:, list(self.spec.covariates)].to_numpy(dtype=float)

    @property
    def exposure(self) -> np.ndarray | None:
        if self.spec.exposure is None:
            return None
        values = self.frame[self.spec.exposure].to_numpy(dtype=float)
        if self.spec.log_exposure:
            return values
        if np.any(values <= 0):
            raise ValueError("Raw exposure must be strictly positive")
        return np.log(values)

    @property
    def weights(self) -> np.ndarray | None:
        if self.spec.weights is None:
            return None
        return self.frame[self.spec.weights].to_numpy(dtype=float)

    @property
    def unit_codes(self) -> np.ndarray:
        return self.frame[self.spec.unit].map(self._unit_index).to_numpy(dtype=int)

    @property
    def time_codes(self) -> np.ndarray:
        return self.frame[self.spec.time].map(self._time_index).to_numpy(dtype=int)

    # ------------------------------------------------------------------
    # Dense panel views
    # ------------------------------------------------------------------
    def observation_mask(self) -> np.ndarray:
        """Boolean ``(N, T)`` mask of observed cells."""
        mask = np.zeros((self.n_units, self.n_times), dtype=bool)
        mask[self.unit_codes, self.time_codes] = True
        return mask

    def to_dense_outcome(self, fill: float = np.nan) -> np.ndarray:
        """Return ``Y`` as an ``(N, T)`` array; unobserved cells are ``fill``."""
        y = np.full((self.n_units, self.n_times), fill, dtype=float)
        y[self.unit_codes, self.time_codes] = self.y
        return y

    def to_dense_covariates(self, fill: float = np.nan) -> np.ndarray:
        """Return ``X`` as an ``(N, T, K)`` array; unobserved cells are ``fill``."""
        k = self.n_covariates
        x = np.full((self.n_units, self.n_times, k), fill, dtype=float)
        if k:
            x[self.unit_codes, self.time_codes, :] = self.X
        return x

    def to_dense_offset(self, fill: float = 0.0) -> np.ndarray:
        """Return log-exposure/offset as ``(N, T)``; unobserved cells are ``fill``."""
        offset = np.full((self.n_units, self.n_times), fill, dtype=float)
        if self.exposure is not None:
            offset[self.unit_codes, self.time_codes] = self.exposure
        return offset

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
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
        additive_unit_fe: bool = False,
        additive_time_fe: bool = False,
    ) -> PanelData:
        """Build a :class:`PanelData` from a long-format table."""
        frame = pd.DataFrame(data)
        spec = PanelSpec(
            unit=unit,
            time=time,
            outcome=outcome,
            covariates=tuple(covariates),
            exposure=exposure,
            log_exposure=log_exposure,
            weights=weights,
        )
        return cls(
            frame=frame,
            spec=spec,
            additive_unit_fe=additive_unit_fe,
            additive_time_fe=additive_time_fe,
        )

    def with_additive_fe(
        self,
        *,
        unit: bool | None = None,
        time: bool | None = None,
    ) -> PanelData:
        """Return a copy with additive FE flags updated."""
        return PanelData(
            frame=self.frame.copy(),
            spec=self.spec,
            additive_unit_fe=self.additive_unit_fe if unit is None else unit,
            additive_time_fe=self.additive_time_fe if time is None else time,
        )

    def summary(self) -> str:
        """Short human-readable panel summary."""
        fe_bits = []
        if self.additive_unit_fe:
            fe_bits.append("α_i")
        if self.additive_time_fe:
            fe_bits.append("γ_t")
        fe = ", ".join(fe_bits) if fe_bits else "none"
        return (
            f"PanelData(N={self.n_units}, T={self.n_times}, n_obs={self.n_obs}, "
            f"K={self.n_covariates}, balanced={self.is_balanced}, "
            f"balance={self.balance_ratio:.3f}, additive_fe={fe}, "
            f"exposure={'yes' if self.spec.exposure else 'no'})"
        )

    def __repr__(self) -> str:
        return self.summary()
