"""Tests for PanelData containers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyife import PanelData


def _balanced_frame(n: int = 3, t: int = 4) -> pd.DataFrame:
    rows = []
    for i in range(n):
        for tt in range(t):
            rows.append(
                {
                    "i": f"u{i}",
                    "t": tt,
                    "y": float(i + tt),
                    "x1": float(i * tt),
                    "x2": 1.0,
                    "pop": 10.0 + i,
                }
            )
    return pd.DataFrame(rows)


def test_balanced_panel_properties() -> None:
    panel = PanelData.from_long(
        _balanced_frame(),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1", "x2"],
        exposure="pop",
        additive_unit_fe=True,
        additive_time_fe=True,
    )
    assert panel.is_balanced
    assert panel.n_units == 3
    assert panel.n_times == 4
    assert panel.n_obs == 12
    assert panel.n_covariates == 2
    assert panel.X.shape == (12, 2)
    assert panel.exposure is not None
    assert panel.observation_mask().all()
    dense_y = panel.to_dense_outcome()
    assert dense_y.shape == (3, 4)
    assert np.isfinite(dense_y).all()


def test_unbalanced_mask() -> None:
    frame = _balanced_frame().iloc[:-2].copy()
    panel = PanelData.from_long(
        frame,
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1"],
    )
    assert not panel.is_balanced
    assert panel.n_obs == 10
    mask = panel.observation_mask()
    assert mask.sum() == 10
    assert panel.balance_ratio == pytest.approx(10 / 12)


def test_duplicate_pairs_rejected() -> None:
    frame = _balanced_frame()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        PanelData.from_long(frame, unit="i", time="t", outcome="y")


def test_raw_exposure_must_be_positive() -> None:
    frame = _balanced_frame()
    frame.loc[0, "pop"] = 0.0
    panel = PanelData.from_long(
        frame,
        unit="i",
        time="t",
        outcome="y",
        exposure="pop",
    )
    with pytest.raises(ValueError, match="positive"):
        _ = panel.exposure


def test_log_exposure_passthrough() -> None:
    frame = _balanced_frame()
    frame["log_pop"] = np.log(frame["pop"])
    panel = PanelData.from_long(
        frame,
        unit="i",
        time="t",
        outcome="y",
        exposure="log_pop",
        log_exposure=True,
    )
    np.testing.assert_allclose(panel.exposure, frame["log_pop"].to_numpy())
