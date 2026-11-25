"""Smoke tests for the optional plotting module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyife import LinearIFE, PanelData
from pyife.factors import factor_standard_errors
from pyife.plotting import (
    plot_factors,
    plot_loadings,
    plot_observation_pattern,
    plot_scree,
    plot_unit_fit,
)

N_UNITS, N_TIMES = 12, 10


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _panel(time_labels=None) -> PanelData:
    rng = np.random.default_rng(3)
    loadings = rng.normal(size=(N_UNITS, 2))
    factors = rng.normal(size=(N_TIMES, 2))
    x = rng.normal(size=(N_UNITS, N_TIMES))
    y = 0.5 * x + loadings @ factors.T + 0.1 * rng.normal(size=(N_UNITS, N_TIMES))
    times = list(range(2000, 2000 + N_TIMES)) if time_labels is None else list(time_labels)
    rows = [
        {"unit": f"u{i}", "year": times[t], "y": y[i, t], "x": x[i, t]}
        for i in range(N_UNITS)
        for t in range(N_TIMES)
        # u1 enters late, u2 has a gap in the middle.
        if not (i == 1 and t < 3) and not (i == 2 and t in (4, 5))
    ]
    return PanelData.from_long(
        pd.DataFrame(rows), unit="unit", time="year", outcome="y", covariates=["x"]
    )


@pytest.fixture(scope="module")
def fit():
    return LinearIFE(n_factors=2).fit(_panel())


def test_plot_factors_draws_one_line_per_factor_with_shares(fit) -> None:
    ax = plot_factors(fit)
    assert isinstance(ax, matplotlib.axes.Axes)
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    shares = fit.factor_shares
    assert texts == [f"f1 ({shares[0]:.0%})", f"f2 ({shares[1]:.0%})"]
    # Two factor lines and the zero line.
    assert len(ax.get_lines()) == 3


def test_plot_factors_bands_follow_standard_errors(fit) -> None:
    ax = plot_factors(fit, bands=True, alpha=0.1)
    assert len(ax.get_lines()) == 3
    assert len(ax.collections) == 2
    se = factor_standard_errors(fit)[0]["f2"].to_numpy()
    band = ax.collections[1].get_paths()[0].vertices[:, 1]
    assert band.max() == pytest.approx((fit.factors[:, 1] + 1.6448536 * se).max())
    assert band.min() == pytest.approx((fit.factors[:, 1] - 1.6448536 * se).min())
    assert len(plot_factors(fit).collections) == 0


@pytest.mark.parametrize(
    "labels",
    [
        [f"Q{year}" for year in range(N_TIMES)],
        pd.date_range("2000-01-01", periods=N_TIMES, freq="MS"),
    ],
)
def test_plot_factors_handles_string_and_datetime_periods(labels) -> None:
    fit = LinearIFE(n_factors=2).fit(_panel(labels))
    ax = plot_factors(fit)
    assert len(ax.get_lines()) == 3


def test_plot_factors_raises_without_factors() -> None:
    fit = LinearIFE(n_factors=0).fit(_panel())
    with pytest.raises(ValueError, match="no factors"):
        plot_factors(fit)


def test_plot_loadings_scatter_and_labels(fit) -> None:
    ax = plot_loadings(fit)
    assert len(ax.collections) == 1
    assert ax.collections[0].get_offsets().shape == (N_UNITS, 2)
    assert not ax.texts

    ax = plot_loadings(fit, labels=3)
    farthest = np.argsort(-np.linalg.norm(fit.loadings, axis=1))[:3]
    assert [text.get_text() for text in ax.texts] == [str(fit.panel.units[i]) for i in farthest]

    ax = plot_loadings(fit, components=(1, 0), labels=["u0", "u5"])
    assert [text.get_text() for text in ax.texts] == ["u0", "u5"]
    np.testing.assert_allclose(ax.collections[0].get_offsets()[0], fit.loadings[0, ::-1])


def test_plot_loadings_errors(fit) -> None:
    with pytest.raises(ValueError, match="components"):
        plot_loadings(fit, components=(0, 0))
    with pytest.raises(ValueError, match="components"):
        plot_loadings(fit, components=(0, 2))
    with pytest.raises(KeyError, match="nope"):
        plot_loadings(fit, labels=["nope"])


def test_plot_loadings_one_factor_draws_sorted_dots() -> None:
    fit = LinearIFE(n_factors=1).fit(_panel())
    ax = plot_loadings(fit, labels=2)
    offsets = ax.collections[0].get_offsets()
    assert np.all(np.diff(offsets[:, 0]) >= 0)
    assert len(ax.texts) == 2


def test_plot_scree_marks_chosen_r(fit) -> None:
    ax = plot_scree(fit, max_components=6)
    dots = ax.collections[0].get_offsets()
    power = fit.singular_values**2
    np.testing.assert_allclose(dots[:, 1], power[:6] / power.sum())
    # Connecting line and the rule after component R.
    assert len(ax.get_lines()) == 2
    assert ax.get_lines()[1].get_xdata()[0] == pytest.approx(2.5)
    assert ax.texts[0].get_text().startswith("R = 2")


def test_plot_scree_raises_without_singular_values() -> None:
    no_values = LinearIFE(n_factors=2).fit(_panel())
    no_values.singular_values = None
    with pytest.raises(ValueError, match="singular_values"):
        plot_scree(no_values)


def test_plot_observation_pattern_sorts_and_reports_share(fit) -> None:
    panel = fit.panel
    ax = plot_observation_pattern(panel)
    mesh = ax.collections[0]
    cells = np.asarray(mesh.get_array()).reshape(N_UNITS, N_TIMES)
    assert cells.sum() == panel.n_obs
    # The late entrant u1 sorts last.
    assert ax.get_yticklabels()[-1].get_text() == "u1"
    share = panel.n_obs / (N_UNITS * N_TIMES)
    assert f"{share:.0%}" in ax.get_title(loc="right")

    ax = plot_observation_pattern(panel, sort=False)
    assert ax.get_yticklabels()[0].get_text() == "u0"


def test_plot_unit_fit_draws_lines_and_gaps(fit) -> None:
    ax = plot_unit_fit(fit, "u2")
    actual, fitted = ax.get_lines()
    assert np.isnan(actual.get_ydata()[[4, 5]]).all()
    rows = fit.panel.unit_codes == 2
    np.testing.assert_allclose(
        np.asarray(fitted.get_ydata())[~np.isnan(fitted.get_ydata())], fit.fittedvalues[rows]
    )
    assert len(ax.patches) == 1  # one shaded gap
    assert len(plot_unit_fit(fit, "u0").patches) == 0


def test_plot_unit_fit_unknown_unit(fit) -> None:
    with pytest.raises(KeyError, match="not in the panel"):
        plot_unit_fit(fit, "missing")


def test_existing_axes_are_used(fit) -> None:
    _, axes = plt.subplots(1, 2)
    assert plot_factors(fit, ax=axes[0]) is axes[0]
    assert plot_scree(fit, ax=axes[1]) is axes[1]
