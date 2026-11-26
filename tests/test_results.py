"""Accessors and statistics on IFEResults, and estimator guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from simulate import ife_panel, panel_from_grid, with_weights

from pyife import ConvergenceWarning, LinearIFE, PanelData


def test_tidy_agrees_with_params_bse_and_conf_int() -> None:
    panel, _ = ife_panel(0, beta=(1.0, -2.0))
    fit = LinearIFE(n_factors=1).fit(panel)
    table = fit.tidy(alpha=0.1)
    assert list(table.index) == ["x1", "x2"]
    np.testing.assert_allclose(table["estimate"], fit.params)
    np.testing.assert_allclose(table["std_err"], np.sqrt(np.diag(fit.cov)))
    np.testing.assert_allclose(table["z"], fit.params / fit.bse)
    np.testing.assert_allclose(table["p_value"], 2 * stats.norm.sf(np.abs(fit.tvalues)))
    half = stats.norm.ppf(0.95) * fit.bse
    np.testing.assert_allclose(table["ci_lower"], fit.params - half)
    np.testing.assert_allclose(fit.conf_int(0.1)["upper"], fit.params + half)


def test_frames_carry_panel_labels() -> None:
    rows = [
        {"route": route, "week": week, "y": float(i + j), "x": float(i * j % 3)}
        for i, route in enumerate(["LGW-AMS", "LTN-BCN", "BRS-GVA", "MAN-PMI"])
        for j, week in enumerate(pd.date_range("2026-01-05", periods=6, freq="W-MON"))
    ]
    panel = PanelData(pd.DataFrame(rows), unit="route", time="week", outcome="y", covariates=["x"])
    fit = LinearIFE(n_factors=2).fit(panel)
    factors, loadings = fit.factors_frame(), fit.loadings_frame()
    assert list(factors.columns) == ["f1", "f2"] and list(loadings.columns) == ["f1", "f2"]
    assert factors.index.name == "week" and loadings.index.name == "route"
    assert list(factors.index) == list(panel.times)
    assert list(loadings.index) == list(panel.units)
    np.testing.assert_array_equal(factors.to_numpy(), fit.factors)


def test_fit_statistics() -> None:
    panel, _ = ife_panel(1, noise=0.0)
    exact = LinearIFE(n_factors=1, intercept=False, tol=1e-12, max_iter=5000).fit(panel)
    assert exact.rsquared == pytest.approx(1.0, abs=1e-10)

    panel, _ = ife_panel(1, r=2, missing=0.2)
    fit = LinearIFE(n_factors=2, additive_unit_fe=True).fit(panel)
    np.testing.assert_allclose(fit.fittedvalues + fit.resid, panel.y)
    assert fit.nobs == panel.n_obs
    assert fit.scale == pytest.approx(fit.ssr / fit.df_resid)
    assert 0 < fit.rsquared < 1
    shares = fit.factor_shares
    assert shares.shape == (2,) and shares[0] >= shares[1] > 0 and shares.sum() <= 1


def test_summary_reports_inference_choices() -> None:
    panel, _ = ife_panel(2)
    text = LinearIFE(
        1, cov_type="cluster", cov_kwds={"groups": "t"}, bias_correction="analytic"
    ).fit(panel)
    text = text.summary()
    for line in ("Covariance:      cluster (groups=t)", "Bias correction: analytic", "R-squared:"):
        assert line in text
    assert "Factor shares:" in text and "Converged:       True" in text


def test_non_convergence_warns() -> None:
    panel, _ = ife_panel(3, r=2)
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        fit = LinearIFE(n_factors=2, max_iter=1).fit(panel)
    assert not fit.converged


def test_unknown_bias_correction_is_rejected() -> None:
    with pytest.raises(ValueError, match="bias_correction"):
        LinearIFE(bias_correction="spj")  # type: ignore[arg-type]


def test_predict_matches_fitted_values_and_fills_missing_cells() -> None:
    panel, _ = ife_panel(5, r=2, missing=0.2)
    fit = LinearIFE(2, additive_unit_fe=True, additive_time_fe=True).fit(panel)
    np.testing.assert_allclose(fit.predict(), fit.fittedvalues, atol=1e-10)
    cells = pd.DataFrame({"i": [0, 1], "t": [3, 4], "x1": [0.5, -1.0]})
    expected = (
        fit.intercept
        + fit.unit_fe[[0, 1]]
        + fit.time_fe[[3, 4]]
        + np.einsum("nr,nr->n", fit.loadings[[0, 1]], fit.factors[[3, 4]])
        + cells["x1"].to_numpy() * fit.params["x1"]
    )
    np.testing.assert_allclose(fit.predict(cells), expected)
    with pytest.raises(KeyError, match="units"):
        fit.predict(pd.DataFrame({"i": [99], "t": [0], "x1": [0.0]}))


def test_hypothesis_tests_match_statsmodels_contrasts() -> None:
    from statsmodels.stats.contrast import ContrastResults

    panel, _ = ife_panel(6, beta=(1.0, -2.0))
    fit = LinearIFE(1).fit(panel)
    r, q = np.array([[1.0, -1.0], [0.0, 1.0]]), np.array([3.0, -2.0])
    gap = r @ fit.params.to_numpy() - q
    cov = r @ fit.cov @ r.T

    t = fit.t_test((pd.DataFrame([{"x1": 1, "x2": -1}, {"x2": 1}]), q))
    theirs = ContrastResults(
        effect=gap + q,
        sd=np.sqrt(np.diag(cov)),
        statistic=gap / np.sqrt(np.diag(cov)),
        distribution="norm",
    )
    np.testing.assert_allclose(t["z"], theirs.statistic)
    np.testing.assert_allclose(t["p_value"], theirs.pvalue)

    wald = fit.wald_test((r, q))
    chi2 = float(gap @ np.linalg.solve(cov, gap))
    theirs = ContrastResults(statistic=chi2, df_denom=2, distribution="chi2")
    assert (wald.statistic, wald.df_num) == pytest.approx((chi2, 2))
    assert wald.pvalue == pytest.approx(float(theirs.pvalue))

    f = fit.f_test((r, q))
    theirs = ContrastResults(F=chi2 / 2, df_num=2, df_denom=fit.df_resid)
    assert f.statistic == pytest.approx(float(theirs.fvalue))
    assert f.pvalue == pytest.approx(float(theirs.pvalue))

    with pytest.raises(KeyError, match="x3"):
        fit.t_test(pd.DataFrame([{"x3": 1}]))
    with pytest.raises(ValueError, match="covariance"):
        LinearIFE(1, cov_type=None).fit(panel).t_test(np.eye(2))


@pytest.mark.parametrize("missing", [0.0, 0.2])
def test_weights_of_one_change_nothing(missing: float) -> None:
    panel, _ = ife_panel(7, r=2, missing=missing)
    plain = LinearIFE(2, additive_unit_fe=True, tol=1e-10).fit(panel)
    weighted = LinearIFE(2, additive_unit_fe=True, tol=1e-10).fit(
        with_weights(panel, np.ones(panel.n_obs))
    )
    np.testing.assert_allclose(weighted.params, plain.params, atol=1e-6)
    np.testing.assert_allclose(weighted.bse, plain.bse, rtol=1e-4)


@pytest.mark.parametrize("cov_type", ["nonrobust", "HC1"])
def test_r0_weights_match_statsmodels_wls(cov_type: str) -> None:
    import statsmodels.api as sm

    panel, _ = ife_panel(8, beta=(1.0, 0.5))
    weights = np.random.default_rng(0).uniform(0.2, 3.0, panel.n_obs)
    fit = LinearIFE(0, intercept=False, cov_type=cov_type).fit(with_weights(panel, weights))
    wls = sm.WLS(panel.y, panel.X, weights=weights).fit(cov_type=cov_type)
    np.testing.assert_allclose(fit.params, wls.params)
    np.testing.assert_allclose(fit.cov_params(), wls.cov_params())
    assert fit.ssr == pytest.approx(wls.ssr)


def test_near_zero_weights_act_like_missing_cells() -> None:
    panel, _ = ife_panel(9, n=30, t=20, r=1)
    drop = np.random.default_rng(1).random(panel.n_obs) < 0.2
    weights = np.where(drop, 1e-9, 1.0)
    weighted = LinearIFE(1, tol=1e-10, max_iter=5000).fit(with_weights(panel, weights))
    missing = LinearIFE(1, tol=1e-10, max_iter=5000).fit(panel.subset(~drop))
    np.testing.assert_allclose(weighted.params, missing.params, atol=1e-4)


def test_best_start_escapes_the_pooled_ols_optimum() -> None:
    rng = np.random.default_rng(10)
    n, t = 40, 40
    interactive = rng.normal(size=(n, 1)) @ rng.normal(size=(t, 1)).T
    x = 3 * interactive + rng.normal(size=(n, t))  # X loads heavily on the factor
    y = x + interactive + rng.normal(size=(n, t))
    panel = panel_from_grid(y, x[:, :, None])
    fits = {start: LinearIFE(1, start=start, cov_type=None).fit(panel) for start in ("ols", "best")}
    assert fits["best"].ssr <= fits["ols"].ssr + 1e-9
    assert abs(fits["best"].params["x1"] - 1) < abs(fits["ols"].params["x1"] - 1)
