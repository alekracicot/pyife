"""Small panels with a known interactive fixed effects structure, for tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyife import PanelData


def panel_from_grid(
    outcome: np.ndarray,
    covariates: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> PanelData:
    """Panel of the cells of an ``(N, T)`` outcome grid where ``mask`` is True."""
    if mask is None:
        mask = np.ones(outcome.shape, dtype=bool)
    units, times = np.nonzero(mask)
    frame = {"i": units, "t": times, "y": outcome[units, times]}
    names: list[str] = []
    if covariates is not None:
        for k in range(covariates.shape[-1]):
            names.append(f"x{k + 1}")
            frame[names[-1]] = covariates[units, times, k]
    return PanelData.from_long(
        pd.DataFrame(frame), unit="i", time="t", outcome="y", covariates=names
    )


def random_mask(rng: np.random.Generator, n: int, t: int, missing: float) -> np.ndarray:
    """Cells kept at random, with at least two per unit and per period."""
    mask = rng.random((n, t)) >= missing
    for i in range(n):
        mask[i, rng.choice(t, size=2, replace=False)] = True
    for s in range(t):
        mask[rng.choice(n, size=2, replace=False), s] = True
    return mask


def ife_panel(
    seed: int,
    *,
    n: int = 20,
    t: int = 15,
    r: int = 1,
    beta: tuple[float, ...] = (1.0,),
    noise: float = 1.0,
    missing: float = 0.0,
) -> tuple[PanelData, np.ndarray]:
    """``Y = Xβ + λ'f + noise · ε`` with ``X`` loading on the factors.

    Returns the panel and the true ``β``.
    """
    rng = np.random.default_rng(seed)
    coef = np.asarray(beta, dtype=float)
    interactive = rng.normal(size=(n, r)) @ rng.normal(size=(t, r)).T
    covariates = rng.normal(size=(n, t, coef.size)) + interactive[:, :, None]
    outcome = covariates @ coef + interactive + noise * rng.normal(size=(n, t))
    mask = random_mask(rng, n, t, missing) if missing else None
    return panel_from_grid(outcome, covariates, mask), coef


def with_weights(panel: PanelData, weights: np.ndarray) -> PanelData:
    """The same panel with a weight column ``w``."""
    frame = panel.frame.assign(w=weights)
    return PanelData.from_long(
        frame, unit="i", time="t", outcome="y", covariates=list(panel.spec.covariates), weights="w"
    )
