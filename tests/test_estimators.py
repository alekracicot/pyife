"""Tests for the estimator API: settings, planned methods, and the summary table."""

from __future__ import annotations

import pandas as pd
import pytest
from simulate import ife_panel

from pyife import LinearIFE, PanelData
from pyife.nonlinear import NonlinearIFE, PoissonIFE


def _panel() -> PanelData:
    rows = [
        {"i": 0, "t": 0, "y": 1.0, "x": 0.5},
        {"i": 0, "t": 1, "y": 2.0, "x": 1.0},
        {"i": 1, "t": 0, "y": 0.0, "x": -0.5},
        {"i": 1, "t": 1, "y": 1.0, "x": 0.0},
    ]
    return PanelData.from_long(
        pd.DataFrame(rows), unit="i", time="t", outcome="y", covariates=["x"]
    )


@pytest.mark.parametrize("method", ["nuclear", "two_step"])
def test_planned_methods_raise_at_construction(method: str) -> None:
    with pytest.raises(NotImplementedError, match="use method='ls'"):
        LinearIFE(n_factors=2, method=method)  # type: ignore[arg-type]


def test_unknown_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="method"):
        LinearIFE(method="svd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start"):
        LinearIFE(start="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bias_lags"):
        LinearIFE(bias_lags=-1)
    with pytest.raises(ValueError, match="n_factors"):
        LinearIFE(n_factors=-1)
    with pytest.raises(ValueError, match="does not take"):
        LinearIFE(cov_type="cluster", cov_kwds={"group": "i"})  # typo of "groups"


def test_start_must_match_the_covariates() -> None:
    panel, _ = ife_panel(0)
    with pytest.raises(ValueError, match="one entry per covariate"):
        LinearIFE(start=[1.0, 2.0]).fit(panel)  # type: ignore[arg-type]


def test_set_params_checks_names_and_values() -> None:
    model = LinearIFE(n_factors=3)
    model.set_params(n_factors=1, start="ols")
    assert model.get_params()["n_factors"] == 1
    assert model.start == "ols"
    with pytest.raises(ValueError, match="Invalid parameters: fit"):
        model.set_params(fit=1)
    with pytest.raises(ValueError, match="start"):
        model.set_params(start="random")
    assert model.start == "ols"


def test_nonlinear_stubs_raise_and_clone() -> None:
    poisson = PoissonIFE(n_factors=1)
    assert poisson.link == "poisson"
    assert poisson.clone(n_factors=2).n_factors == 2
    logit = NonlinearIFE(link="logit")
    for call in (logit.fit, logit.predict, logit.average_partial_effects):
        with pytest.raises(NotImplementedError, match="LinearIFE"):
            call(_panel())


def test_summary_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        LinearIFE().summary()


def test_summary_columns_line_up() -> None:
    panel, _ = ife_panel(0)
    lines = LinearIFE(1).fit(panel).summary().splitlines()
    header = next(line for line in lines if "std err" in line)
    row = next(line for line in lines if line.strip().startswith("x1 "))
    values = row.split()[1:]
    assert header.index("coef") + len("coef") == row.index(values[0]) + len(values[0])
    assert header.rstrip().endswith("P>|z|") and len(header.rstrip()) == len(row.rstrip())
