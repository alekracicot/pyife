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


def _shuffled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_demean_intercept_unit_time_and_two_way() -> None:
    panel = PanelData.from_long(
        _shuffled(_balanced_frame()),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1", "x2"],
    )
    raw = panel.to_dense_outcome()
    grand = raw.mean()
    unit_mean = raw.mean(axis=1)
    time_mean = raw.mean(axis=0)

    centered = panel.to_dense(panel.demean(panel.y, intercept=True))
    np.testing.assert_allclose(centered, raw - grand)
    assert centered.mean() == pytest.approx(0.0)

    unit = panel.to_dense(panel.demean(panel.y, unit=True))
    np.testing.assert_allclose(unit, raw - unit_mean[:, None])
    np.testing.assert_allclose(unit.mean(axis=1), np.zeros(panel.n_units), atol=1e-12)

    time = panel.to_dense(panel.demean(panel.y, time=True))
    np.testing.assert_allclose(time, raw - time_mean[None, :])
    np.testing.assert_allclose(time.mean(axis=0), np.zeros(panel.n_times), atol=1e-12)

    both = panel.to_dense(panel.demean(panel.y, unit=True, time=True))
    expected = raw - unit_mean[:, None] - time_mean[None, :] + grand
    np.testing.assert_allclose(both, expected)
    np.testing.assert_allclose(both.mean(axis=1), np.zeros(panel.n_units), atol=1e-12)
    np.testing.assert_allclose(both.mean(axis=0), np.zeros(panel.n_times), atol=1e-12)


def test_demean_restore_and_centered_effects() -> None:
    panel = PanelData.from_long(
        _balanced_frame(),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1"],
    )
    demeaned, info = panel.demean(panel.y, unit=True, time=True, return_info=True)
    np.testing.assert_allclose(panel.restore(demeaned, info), panel.y)
    assert info.unit_effects is not None and info.time_effects is not None
    assert info.unit_effects.sum() == pytest.approx(0.0)
    assert info.time_effects.sum() == pytest.approx(0.0)
    assert info.grand_mean == pytest.approx(panel.y.mean())


def test_demean_dataframe_keeps_columns() -> None:
    panel = PanelData.from_long(
        _balanced_frame(),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x1"],
    )
    transformed = panel.demean(panel.frame[["y", "x1"]], intercept=True)
    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == ["y", "x1"]
    np.testing.assert_allclose(transformed["y"], panel.y - panel.y.mean())


def test_demean_weighted_unit_mean() -> None:
    panel = PanelData.from_long(
        _balanced_frame(n=1, t=2),
        unit="i",
        time="t",
        outcome="y",
    )
    values = np.array([1.0, 5.0])
    weights = np.array([1.0, 3.0])
    demeaned = panel.demean(values, unit=True, weights=weights)
    # Weighted unit mean is (1*1 + 5*3) / 4 = 4.
    np.testing.assert_allclose(demeaned, np.array([-3.0, 1.0]))


def test_demean_unbalanced_two_way_zeros_group_means() -> None:
    frame = _balanced_frame().iloc[:-2].copy()
    panel = PanelData.from_long(frame, unit="i", time="t", outcome="y", covariates=["x1"])
    demeaned, info = panel.demean(panel.y, unit=True, time=True, return_info=True)
    np.testing.assert_allclose(panel.restore(demeaned, info), panel.y, atol=1e-12)
    dense = panel.to_dense(demeaned, fill=0.0)
    mask = panel.observation_mask()
    unit_mass = mask.sum(axis=1)
    time_mass = mask.sum(axis=0)
    np.testing.assert_allclose(dense.sum(axis=1), np.zeros(panel.n_units), atol=1e-8)
    np.testing.assert_allclose(dense.sum(axis=0), np.zeros(panel.n_times), atol=1e-8)
    assert np.all(unit_mass > 0)
    assert np.all(time_mass > 0)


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
