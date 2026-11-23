"""Tests for the estimator API and the unimplemented solvers."""

from __future__ import annotations

import pandas as pd
import pytest

from pyife import PanelData
from pyife.estimators import IFEResults, LinearIFE, NonlinearIFE, PoissonIFE


def _panel() -> PanelData:
    rows = [
        {"i": 0, "t": 0, "y": 1.0, "x": 0.5, "pop": 2.0},
        {"i": 0, "t": 1, "y": 2.0, "x": 1.0, "pop": 2.0},
        {"i": 1, "t": 0, "y": 0.0, "x": -0.5, "pop": 3.0},
        {"i": 1, "t": 1, "y": 1.0, "x": 0.0, "pop": 3.0},
    ]
    return PanelData.from_long(
        pd.DataFrame(rows),
        unit="i",
        time="t",
        outcome="y",
        covariates=["x"],
        exposure="pop",
    )


def test_linear_fit_is_stub() -> None:
    est = LinearIFE(n_factors=2, method="two_step")
    with pytest.raises(NotImplementedError, match="not implemented"):
        est.fit(_panel())


def test_poisson_fit_is_stub() -> None:
    est = PoissonIFE(n_factors=1)
    assert est.link == "poisson"
    with pytest.raises(NotImplementedError, match="not implemented"):
        est.fit(_panel())


def test_predict_and_ape_stubs() -> None:
    est = NonlinearIFE(link="logit", n_factors=1)
    with pytest.raises(NotImplementedError):
        est.predict(_panel())
    with pytest.raises(NotImplementedError):
        est.average_partial_effects(_panel())


def test_summary_requires_fit() -> None:
    est = LinearIFE()
    with pytest.raises(RuntimeError, match="fit"):
        est.summary()


def test_get_set_params() -> None:
    est = LinearIFE(n_factors=3, method="nuclear", nuclear_penalty=0.1)
    params = est.get_params()
    assert params["n_factors"] == 3
    assert params["method"] == "nuclear"
    est.set_params(n_factors=1, method="ls")
    assert est.n_factors == 1
    assert est.method == "ls"


def test_results_summary_text() -> None:
    import numpy as np

    from pyife.estimators.linear import LinearIFE as L

    panel = _panel()
    est = L(n_factors=1)
    results = IFEResults(
        params=np.array([0.5]),
        loadings=np.zeros((panel.n_units, 1)),
        factors=np.zeros((panel.n_times, 1)),
        n_factors=1,
        model=est,
        panel=panel,
        cov_params=np.array([[0.04]]),
        ape={"x": 0.5},
    )
    text = results.summary()
    assert "Interactive Fixed Effects Results" in text
    assert "x" in text
    assert "Average partial effects" in text
