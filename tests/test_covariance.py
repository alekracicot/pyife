"""Shared covariance code: every cov_type, checked against statsmodels OLS at R = 0."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from simulate import ife_panel, panel_from_grid

from pyife import LinearIFE, PanelData


def _ols_panel() -> PanelData:
    """Heteroskedastic, serially correlated noise; an extra 'market' column to cluster on."""
    rng = np.random.default_rng(3)
    n, t = 12, 9
    covariates = rng.normal(size=(n, t, 2))
    noise = (rng.normal(size=(n, 1)) + rng.normal(size=(n, t))) * np.linspace(0.5, 2, n)[:, None]
    panel = panel_from_grid(covariates @ np.array([1.0, -0.5]) + noise, covariates)
    frame = panel.frame.assign(market=panel.frame["i"] % 4)
    return panel.with_frame(frame)


def _statsmodels(panel: PanelData, cov_type: str, **kwds: object) -> np.ndarray:
    ols = sm.OLS(panel.y, panel.X)
    return ols.fit(cov_type=cov_type, cov_kwds=kwds or None).cov_params()


@pytest.mark.parametrize(
    ("cov_type", "ours", "theirs"),
    [
        ("nonrobust", {}, {}),
        ("HC0", {}, {}),
        ("HC1", {}, {}),
        ("cluster", {}, {"groups": "unit"}),
        ("cluster", {"groups": "market"}, {"groups": "market"}),
        ("cluster", {"groups": ["i", "t"]}, {"groups": "two-way"}),
        ("hac-panel", {"maxlags": 2}, {"maxlags": 2, "groups": "unit"}),
    ],
)
def test_r0_matches_statsmodels_ols(cov_type: str, ours: dict, theirs: dict) -> None:
    panel = _ols_panel()
    columns = {"unit": panel.frame["i"], "market": panel.frame["market"]}
    if theirs.get("groups") == "two-way":
        theirs = {"groups": np.column_stack([panel.frame["i"], panel.frame["t"]])}
    elif "groups" in theirs:
        theirs = {**theirs, "groups": columns[theirs["groups"]].to_numpy()}
    fit = LinearIFE(n_factors=0, intercept=False, cov_type=cov_type, cov_kwds=ours).fit(panel)
    assert fit.df_resid == panel.n_obs - 2
    np.testing.assert_allclose(fit.cov_params(), _statsmodels(panel, cov_type, **theirs))


def test_hac_groupsum_is_driscoll_kraay() -> None:
    """Sum the scores by period, then Newey–West over periods, scaled by n/df."""
    panel = _ols_panel()
    fit = LinearIFE(n_factors=0, intercept=False, cov_type="hac-groupsum").fit(panel)
    x, e = panel.X, fit.resid
    bread = np.linalg.inv(x.T @ x)
    sums = pd.DataFrame(x * e[:, None]).groupby(panel.time_codes).sum().to_numpy()
    lags = int(4 * (panel.n_times / 100) ** (2 / 9))
    meat = sums.T @ sums
    for lag in range(1, lags + 1):
        cross = sums[lag:].T @ sums[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    expected = panel.n_obs / fit.df_resid * bread @ meat @ bread
    np.testing.assert_allclose(fit.cov_params(), expected)


def test_get_robustcov_results_changes_only_the_covariance() -> None:
    panel, _ = ife_panel(4)
    fit = LinearIFE(n_factors=1).fit(panel)
    other = fit.get_robustcov_results("cluster", groups="t")
    assert (other.cov_type, other.cov_kwds) == ("cluster", {"groups": "t"})
    assert fit.cov_type == "nonrobust"
    pd.testing.assert_series_equal(other.params, fit.params)
    assert not np.allclose(other.cov_params(), fit.cov_params())


def test_cov_type_none_skips_standard_errors() -> None:
    panel, _ = ife_panel(5)
    fit = LinearIFE(n_factors=1, cov_type=None).fit(panel)
    assert fit.cov is None and fit.cov_type is None
    assert fit.bse.isna().all()


def test_unknown_cov_type_and_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="cov_type"):
        LinearIFE(cov_type="robust")  # type: ignore[arg-type]
    fit = LinearIFE(n_factors=1).fit(ife_panel(5)[0])
    with pytest.raises(ValueError, match="does not take"):
        fit.get_robustcov_results("HC1", groups="i")
    with pytest.raises(ValueError, match="one or two"):
        fit.get_robustcov_results("cluster", groups=["i", "t", "i"])


def test_bootstrap_is_reproducible_and_close_to_cluster() -> None:
    rng = np.random.default_rng(10)
    covariates = rng.normal(size=(40, 8, 1))
    shocks = rng.normal(size=(40, 1)) + rng.normal(size=(40, 8))  # correlated within unit
    panel = panel_from_grid(covariates[:, :, 0] + shocks, covariates)
    model = LinearIFE(
        n_factors=0, intercept=False, cov_type="bootstrap", cov_kwds={"reps": 400, "seed": 1}
    )
    first, second = model.fit(panel), model.fit(panel)
    np.testing.assert_array_equal(first.cov, second.cov)
    cluster = first.get_robustcov_results("cluster").cov
    np.testing.assert_allclose(first.cov, cluster, rtol=0.25)


def test_bootstrap_runs_on_an_unbalanced_panel() -> None:
    panel, _ = ife_panel(11, n=12, t=8, missing=0.2)
    fit = LinearIFE(n_factors=1, cov_type="bootstrap", cov_kwds={"reps": 5}).fit(panel)
    assert fit.cov is not None and fit.cov.shape == (1, 1)
    assert fit.cov[0, 0] > 0


@pytest.mark.parametrize("cov_type", ["hac-panel", "hac-groupsum", "cluster"])
def test_row_order_does_not_change_the_covariance(cov_type: str) -> None:
    panel, _ = ife_panel(12, n=15, t=10, missing=0.2)
    shuffled = panel.frame.sample(frac=1.0, random_state=0)
    other = panel.with_frame(shuffled.reset_index(drop=True))
    model = LinearIFE(1, cov_type=cov_type)
    np.testing.assert_allclose(model.fit(other).cov, model.fit(panel).cov, rtol=1e-6)


@pytest.mark.parametrize(
    ("unit", "time"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_df_resid_counts_the_space_z_is_projected_off(unit: bool, time: bool) -> None:
    """``n_obs - K - df`` is the rank of the projection that makes Bai's ``Z``."""
    from pyife.linear.estimator import bai_z

    panel, _ = ife_panel(0, n=7, t=6, r=2)
    rng = np.random.default_rng(1)
    loadings, factors = rng.normal(size=(7, 2)), rng.normal(size=(6, 2))
    effects = {"unit": unit, "time": time, "intercept": True}
    kept = bai_z(np.eye(panel.n_obs), panel, loadings, factors, **effects)
    model = LinearIFE(2, additive_unit_fe=unit, additive_time_fe=time)
    assert model.df_resid(panel) == np.linalg.matrix_rank(kept, tol=1e-6) - panel.n_covariates
    if unit and time:
        assert model.df_resid(panel) == (7 - 1 - 2) * (6 - 1 - 2) - 1


def test_meats_match_statsmodels() -> None:
    from statsmodels.stats import sandwich_covariance as sw

    from pyife.covariance import cluster_meat, newey_west_meat

    rng = np.random.default_rng(4)
    scores = rng.normal(size=(30, 3))
    codes = np.repeat(np.arange(6), 5)
    np.testing.assert_allclose(cluster_meat(scores, codes), sw.S_crosssection(scores, codes))
    np.testing.assert_allclose(newey_west_meat(scores, 3), sw.S_hac_simple(scores, 3))
    spans = [(5 * g, 5 * g + 5) for g in range(6)]
    np.testing.assert_allclose(
        newey_west_meat(scores, 2, groups=codes),
        sw.S_nw_panel(scores, sw.weights_bartlett(2), spans),
    )


def test_bootstrap_refits_start_from_the_full_sample_estimate() -> None:
    """With a bias correction the start is the uncorrected β̂ the factors were fitted with."""
    from dataclasses import dataclass, replace

    from pyife.resampling import unit_bootstrap

    starts = []

    @dataclass(frozen=True)
    class Recorder:
        start: object = "best"
        cov_type: object = None
        random_state: object = None

        def fit(self, panel: PanelData):
            starts.append(self.start)
            return fit

    panel, _ = ife_panel(13)
    fit = LinearIFE(1, cov_type=None, bias_correction="analytic").fit(panel)
    unit_bootstrap(replace(fit, model=Recorder()), reps=3, seed=0)
    assert len(starts) == 3
    for start in starts:
        np.testing.assert_array_equal(start, fit.params_uncorrected.to_numpy())
