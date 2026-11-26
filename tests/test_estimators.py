"""Tests for the estimator API: settings and the summary table."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from simulate import ife_panel

from pyife import LinearIFE, PanelData


def test_unknown_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="start"):
        LinearIFE(start="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bias_lags"):
        LinearIFE(bias_lags=-1)
    with pytest.raises(ValueError, match="n_factors"):
        LinearIFE(n_factors=-1)
    with pytest.raises(ValueError, match="does not take"):
        LinearIFE(cov_type="cluster", cov_kwds={"group": "i"})  # typo of "groups"


def test_start_is_ignored_without_factors() -> None:
    """At R = 0 the fit is least squares, whatever the start."""
    panel, _ = ife_panel(0)
    ols = LinearIFE(0, cov_type=None).fit(panel)
    started = LinearIFE(0, cov_type=None, start=np.array([7.0])).fit(panel)
    np.testing.assert_allclose(started.params, ols.params, atol=1e-12)


def test_start_must_match_the_covariates() -> None:
    panel, _ = ife_panel(0)
    with pytest.raises(ValueError, match="one entry per covariate"):
        LinearIFE(start=[1.0, 2.0]).fit(panel)  # type: ignore[arg-type]


def test_replace_checks_values_and_fit_leaves_the_model_alone() -> None:
    model = LinearIFE(n_factors=3)
    other = replace(model, n_factors=1, start="ols")
    assert (other.n_factors, other.start, model.n_factors) == (1, "ols", 3)
    with pytest.raises(ValueError, match="start"):
        replace(model, start="random")
    with pytest.raises(FrozenInstanceError):
        model.n_factors = 2  # type: ignore[misc]
    panel, _ = ife_panel(0)
    before = vars(model).copy()
    model.fit(panel)
    assert vars(model) == before


@pytest.mark.parametrize("cov_type", ["nonrobust", None])
def test_summary_columns_line_up(cov_type: str | None) -> None:
    panel, _ = ife_panel(0)
    lines = LinearIFE(1, cov_type=cov_type).fit(panel).summary().splitlines()
    header = next(line for line in lines if "coef" in line.split())
    row = next(line for line in lines if line.strip().startswith("x1 "))
    values = row.split()[1:]
    assert header.index("coef") + len("coef") == row.index(values[0]) + len(values[0])
    assert len(header.rstrip()) == len(row.rstrip())
    if cov_type is None:
        assert "std err" not in header and "P>|z|" not in header
        assert len(values) == 1
    else:
        assert header.rstrip().endswith("P>|z|")
        assert len(values) == 4


def test_covariates_absorbed_or_collinear_are_rejected() -> None:
    panel, _ = ife_panel(0, beta=(1.0, 0.5))
    frame = panel.frame.assign(x2=panel.frame["i"] * 0.3, x3=2 * panel.frame["x1"])

    def panel_with(covariates: list[str]) -> PanelData:
        return PanelData(frame, unit="i", time="t", outcome="y", covariates=covariates)

    with pytest.raises(ValueError, match=r"\['x2'\] are constant"):
        LinearIFE(1, additive_unit_fe=True).fit(panel_with(["x1", "x2"]))
    with pytest.raises(ValueError, match="collinear"):
        LinearIFE(1).fit(panel_with(["x1", "x3"]))
    LinearIFE(1, cov_type=None).fit(panel_with(["x1", "x2"]))  # identified without unit effects
