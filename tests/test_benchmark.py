"""Tests for the Monte Carlo design, the runner, and the report."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from benchmark import (
    DEFAULT_ESTIMATORS,
    Estimate,
    applies,
    fit_r,
    nuclear_setup,
    result_rows,
    run,
    run_tasks,
)
from designs import DESIGNS, SUITES, Design
from dgp import LinearIFEDGP, _observed_mask
from report import head_to_head, markdown_table, problems, summarize

from pyife.linear.solver import Sample, nuclear_norm_regression


def test_dgp_matches_the_linear_ife_equation() -> None:
    dgp = LinearIFEDGP(
        n=6,
        t=5,
        r=2,
        beta=(1.0, -0.5),
        x_loading=0.8,
        sigma=1.5,
        additive_unit_fe=True,
        additive_time_fe=True,
    )
    world = dgp.simulate(7)
    y = world.panel.to_dense(world.panel.y)
    x = world.panel.to_dense(world.panel.X)
    expected = (
        np.einsum("ntk,k->nt", x, world.beta)
        + world.unit_fe[:, None]
        + world.time_fe[None, :]
        + world.loadings @ world.factors.T
        + world.epsilon
    )
    assert world.panel.is_balanced
    assert world.force() == "two-way"
    assert world.covariate_names == ("x1", "x2")
    assert np.allclose(y, expected)


def test_missing_cells_keep_every_unit_and_time() -> None:
    dgp = LinearIFEDGP(n=8, t=6, r=1, beta=(1.0,), missing_rate=0.4)
    world = dgp.simulate(1)
    mask = world.panel.observation_mask()
    y = world.panel.to_dense(world.panel.y)
    x = world.panel.to_dense(world.panel.X)
    expected = (
        np.einsum("ntk,k->nt", x, world.beta)
        + world.unit_fe[:, None]
        + world.time_fe[None, :]
        + world.loadings @ world.factors.T
        + world.epsilon
    )
    assert not world.panel.is_balanced
    assert world.panel.n_units == dgp.n
    assert world.panel.n_times == dgp.t
    assert mask.any(axis=0).all()
    assert mask.any(axis=1).all()
    assert np.allclose(y[mask], expected[mask])
    assert np.isnan(y[~mask]).all()


def test_missing_rate_must_be_a_share() -> None:
    with pytest.raises(ValueError, match="missing_rate"):
        LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,), missing_rate=1.0)


def _original_draw(dgp: LinearIFEDGP, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``X`` and ``Y`` written out by hand for a design with every knob at zero."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(dgp.beta)
    loadings = rng.normal(size=(dgp.n, dgp.r))
    factors = rng.normal(size=(dgp.t, dgp.r))
    interactive = loadings @ factors.T
    unit_fe = rng.normal(size=dgp.n) if dgp.additive_unit_fe else np.zeros(dgp.n)
    time_fe = rng.normal(size=dgp.t) if dgp.additive_time_fe else np.zeros(dgp.t)
    eta = rng.normal(size=(dgp.n, dgp.t, beta.size))
    epsilon = rng.normal(scale=dgp.sigma, size=(dgp.n, dgp.t))
    x = dgp.x_loading * interactive[:, :, None] + eta
    y = np.einsum("ntk,k->nt", x, beta) + unit_fe[:, None] + time_fe[None, :]
    y = y + interactive + epsilon
    mask = _observed_mask(rng, dgp.n, dgp.t, dgp.missing_rate)
    x[~mask] = np.nan
    y[~mask] = np.nan
    return x, y


@pytest.mark.parametrize(
    "dgp",
    [
        LinearIFEDGP(n=6, t=5, r=2, beta=(1.0, -0.5), x_loading=0.8, sigma=1.5),
        LinearIFEDGP(n=5, t=4, r=0, beta=(1.0,), additive_unit_fe=True, additive_time_fe=True),
        LinearIFEDGP(n=8, t=6, r=1, beta=(1.0,), additive_unit_fe=True, missing_rate=0.3),
    ],
)
def test_default_knobs_reproduce_the_original_draw(dgp: LinearIFEDGP) -> None:
    x, y = _original_draw(dgp, seed=11)
    world = dgp.simulate(11)
    np.testing.assert_array_equal(world.panel.to_dense(world.panel.X), x)
    np.testing.assert_array_equal(world.panel.to_dense(world.panel.y), y)


def test_regressor_knobs_add_unit_and_time_terms() -> None:
    plain = LinearIFEDGP(n=7, t=6, r=2, beta=(1.0, 2.0))
    loaded = LinearIFEDGP(n=7, t=6, r=2, beta=(1.0, 2.0), x_unit_loading=2.0, x_time_loading=3.0)
    base, world = plain.simulate(5), loaded.simulate(5)
    extra = 2.0 * world.loadings.sum(axis=1)[:, None] + 3.0 * world.factors.sum(axis=1)[None, :]
    difference = world.panel.to_dense(world.panel.X) - base.panel.to_dense(base.panel.X)
    np.testing.assert_allclose(difference, np.repeat(extra[:, :, None], 2, axis=2))
    np.testing.assert_array_equal(world.epsilon, base.epsilon)


def test_group_trends_enter_y_and_x_as_controls() -> None:
    both = {"additive_unit_fe": True, "additive_time_fe": True}
    plain = LinearIFEDGP(n=8, t=6, r=1, beta=(2.0,), **both)
    trended = LinearIFEDGP(n=8, t=6, r=1, beta=(2.0,), trend_group=2, x_trend_loading=3.0, **both)
    base, world = plain.simulate(4), trended.simulate(4)
    names = world.panel.spec.covariates
    assert world.covariate_names == ("x1",)  # only x1 is scored
    # Four groups, the first dropped: the time effects hold the common trend.
    assert names == ("x1", "g1_1", "g1_2", "g1_3", "g2_1", "g2_2", "g2_3")
    # Groups are interleaved: units 1 and 5 share group 1.
    g1 = world.panel.to_dense(world.panel.frame["g1_1"].to_numpy())
    np.testing.assert_array_equal(np.flatnonzero(g1.any(axis=1)), [1, 5])
    # Y gains the trend once directly and once through β · x_trend_loading.
    added_x = world.panel.to_dense(world.panel.X[:, 0]) - base.panel.to_dense(base.panel.X[:, 0])
    added_y = world.panel.to_dense(world.panel.y) - base.panel.to_dense(base.panel.y)
    np.testing.assert_allclose(added_y, added_x / 3.0 * (1 + 2.0 * 3.0))


def test_hetero_knobs_scale_the_noise_by_the_first_factor() -> None:
    plain = LinearIFEDGP(n=5, t=4, r=2, beta=(1.0,))
    hetero = LinearIFEDGP(n=5, t=4, r=2, beta=(1.0,), hetero_unit=1.0, hetero_time=0.5)
    base, world = plain.simulate(2), hetero.simulate(2)
    unit = np.exp(world.loadings[:, 0] / 2)
    time = np.exp(0.5 * world.factors[:, 0] / 2)
    np.testing.assert_allclose(world.epsilon, base.epsilon * unit[:, None] * time[None, :])


def test_hetero_unit_variance_rises_with_the_first_loading() -> None:
    world = LinearIFEDGP(n=200, t=200, r=1, beta=(1.0,), hetero_unit=1.0).simulate(0)
    log_variance = np.log((world.epsilon**2).mean(axis=1))
    slope = np.polyfit(world.loadings[:, 0], log_variance, 1)[0]
    assert slope == pytest.approx(1.0, abs=0.1)


def test_hetero_time_variance_rises_with_the_first_factor() -> None:
    world = LinearIFEDGP(n=200, t=200, r=1, beta=(1.0,), hetero_time=1.0).simulate(0)
    log_variance = np.log((world.epsilon**2).mean(axis=0))
    slope = np.polyfit(world.factors[:, 0], log_variance, 1)[0]
    assert slope == pytest.approx(1.0, abs=0.1)


def test_ar1_noise_has_the_lag_one_autocorrelation_and_unit_variance() -> None:
    world = LinearIFEDGP(n=50, t=400, r=1, beta=(1.0,), x_loading=0.0, ar1=0.5).simulate(0)
    eta = world.panel.to_dense(world.panel.X)[:, :, 0]  # X is eta at x_loading = 0
    for series in (world.epsilon, eta):
        lag = np.mean(series[:, 1:] * series[:, :-1]) / np.mean(series**2)
        assert lag == pytest.approx(0.5, abs=0.03)
        assert np.var(series) == pytest.approx(1.0, abs=0.05)


def test_factor_strength_scales_the_last_loadings() -> None:
    plain = LinearIFEDGP(n=6, t=5, r=2, beta=(1.0,))
    weak = LinearIFEDGP(n=6, t=5, r=2, beta=(1.0,), factor_strength=0.3)
    base, world = plain.simulate(3), weak.simulate(3)
    np.testing.assert_array_equal(world.loadings[:, 0], base.loadings[:, 0])
    np.testing.assert_allclose(world.loadings[:, 1], 0.3 * base.loadings[:, 1])
    np.testing.assert_array_equal(world.epsilon, base.epsilon)


def test_fit_r_sets_the_fitted_rank_only() -> None:
    assert LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,)).n_factors == 1
    over = LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,), fit_r=2)
    assert over.n_factors == 2
    assert over.simulate(0).loadings.shape == (4, 1)


def test_unit_slopes_enter_as_per_unit_columns() -> None:
    dgp = LinearIFEDGP(n=5, t=4, r=1, beta=(1.0, 2.0), unit_slope_sd=0.5, additive_unit_fe=True)
    world = dgp.simulate(6)
    assert world.covariate_names == ("x1_0", "x1_1", "x1_2", "x1_3", "x1_4", "x2")
    x = world.panel.to_dense(world.panel.X)
    # Column x1_i is x1 in unit i and zero elsewhere.
    np.testing.assert_array_equal(np.count_nonzero(x[:, :, :5], axis=1), 4 * np.eye(5))
    expected = (
        np.einsum("ntk,k->nt", x, world.beta)
        + world.unit_fe[:, None]
        + world.loadings @ world.factors.T
        + world.epsilon
    )
    np.testing.assert_allclose(world.panel.to_dense(world.panel.y), expected)
    assert world.beta[5] == 2.0
    assert np.std(world.beta[:5]) > 0


def test_unit_slopes_are_scored_by_their_mean_and_pooled() -> None:
    world = _small("slopes", n=4, t=6, unit_slope_sd=0.5, additive_unit_fe=True).simulate(0)
    cov = np.diag([1.0, 2.0, 3.0, 4.0])
    fit = Estimate(beta_hat=world.beta + 0.1, se=np.sqrt(np.diag(cov)), cov=cov, converged=True)
    rows = pd.DataFrame(result_rows(world, 0, "linear_ife", fit))
    assert rows["coef"].tolist() == ["x1_mean"] + ["x1_unit"] * 4
    mean = rows.iloc[0]
    assert mean["beta_true"] == pytest.approx(world.beta.mean())
    assert mean["beta_hat"] == pytest.approx(world.beta.mean() + 0.1)
    assert mean["se"] == pytest.approx(np.sqrt(10.0) / 4)  # sqrt(a'Va), a = 1/4
    np.testing.assert_allclose(rows["se"].iloc[1:], [1.0, np.sqrt(2), np.sqrt(3), 2.0])


def test_knobs_are_checked() -> None:
    with pytest.raises(ValueError, match="ar1"):
        LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,), ar1=1.0)
    with pytest.raises(ValueError, match="r >= 1"):
        LinearIFEDGP(n=4, t=4, r=0, beta=(1.0,), hetero_unit=1.0)
    with pytest.raises(ValueError, match="r >= 1"):
        LinearIFEDGP(n=4, t=4, r=0, beta=(1.0,), factor_strength=0.5)
    with pytest.raises(ValueError, match="lag_y"):
        LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,), unit_slope_sd=0.5, lag_y=0.5)


def test_same_seed_repeats_the_draw() -> None:
    dgp = LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,))
    first = dgp.simulate(3)
    second = dgp.simulate(3)
    assert np.allclose(first.panel.y, second.panel.y)
    assert not np.allclose(first.panel.y, dgp.simulate(4).panel.y)


def test_suites_name_known_designs() -> None:
    for members in SUITES.values():
        assert set(members) <= set(DESIGNS)
    assert len(SUITES["core"]) == 16
    assert len(SUITES["standard"]) == 18
    assert SUITES["all"] == tuple(DESIGNS)
    groups = ("core", "inference", "features", "solver")
    assert set().union(*(SUITES[name] for name in groups)) == set(DESIGNS)
    assert {"baseline", "hetero_unit", "hetero_time", "ar1"} <= set(SUITES["inference"])
    assert "linear_ife_boot" not in DEFAULT_ESTIMATORS
    for name, design in DESIGNS.items():
        assert design.name == name
        assert design.note


def test_markdown_table_pads_and_aligns() -> None:
    frame = pd.DataFrame({"design": ["a", "long"], "x": ["1.0", "10.0"]})
    lines = markdown_table(frame).splitlines()
    assert lines[0] == "| design |    x |"
    assert lines[1] == "| ------ | ---: |"
    assert lines[3] == "| long   | 10.0 |"


def test_head_to_head_names_the_winner() -> None:
    rows = []
    for rep in range(4):
        error = 0.1 if rep % 2 else -0.1
        for estimator, scale, seconds in (("linear_ife", 1.0, 0.01), ("xtife", 2.0, 0.05)):
            rows.append(
                {
                    "design": "d",
                    "rep": rep,
                    "estimator": estimator,
                    "coef": "x1",
                    "beta_true": 1.0,
                    "beta_hat": 1.0 + scale * error,
                    "se": 0.1,
                    "converged": not (estimator == "xtife" and rep == 0),
                    "n_iter": 10,
                    "seconds": seconds,
                    "message": "",
                }
            )
    results = pd.DataFrame(rows)
    summary = summarize(results)
    row = head_to_head(summary).iloc[0]
    assert (row["true β"], row["mean β̂"]) == ("1", "1.0000 vs 1.0000")
    assert row["rmse"] == "0.1000 vs 0.2000"
    assert row["coverage"] == "1.00 vs 0.00"  # ±0.2 errors, SE 0.1: ±0.196 misses
    assert row["accuracy"] == "**pyife**"
    assert row["speed"] == "**pyife 5×**"
    assert row["not converged"] == "0% vs 25%"
    assert problems(summary)["estimator"].tolist() == ["xtife"]


def _small(name: str, **changes: object) -> LinearIFEDGP:
    settings = {"n": 12, "t": 10, "r": 1, "beta": (1.0,), **changes}
    return LinearIFEDGP(name=name, **settings)


def test_run_writes_one_report(tmp_path: Path) -> None:
    designs = [
        Design(_small("small"), "Small balanced panel"),
        Design(_small("small_k2", beta=(1.0, -1.0)), "Two regressors"),
    ]
    out = tmp_path / "report.md"
    results = run(designs, reps=4, seed=0, estimators=["linear_ife"], out=out)

    assert len(results) == 4 * (1 + 2)
    assert results["converged"].all()
    assert results["beta_hat"].notna().all()
    assert results["se"].notna().all()
    assert [path.name for path in tmp_path.iterdir()] == ["report.md"]
    report = out.read_text()
    assert "## pyife against R\n\nNo R reference ran." in report
    assert "## Failures and non-convergence\n\nNone" in report
    assert "## Coverage of the 95% interval" in report
    assert "small_k2 · x2" in report
    assert "4 replications per design" in report


def test_fits_that_hit_max_iter_are_kept_and_counted(tmp_path: Path) -> None:
    design = Design(_small("small_slow", r=2), "Stops early")
    out = tmp_path / "report.md"
    results = run([design], reps=3, seed=0, estimators=["linear_ife"], out=out, max_iter=1)
    assert not results["converged"].any()
    assert results["beta_hat"].notna().all()
    summary = summarize(results)
    assert summary["not_converged"].tolist() == [1.0]
    assert summary["failed"].tolist() == [0]
    report = out.read_text()
    assert "| small_slow | linear_ife |    0/3 |          100% |" in report


def test_estimators_run_only_where_they_apply() -> None:
    plain, weighted, dynamic = _small("a"), _small("b", cell_hetero=1.0), _small("c", lag_y=0.5)
    assert applies("linear_ife_bc", plain) and not applies("linear_ife_bc", weighted)
    assert applies("linear_ife_unweighted", weighted) and not applies(
        "linear_ife_unweighted", plain
    )
    assert applies("linear_ife_dyn", dynamic) and not applies("linear_ife_dyn", plain)
    assert applies("xtife", plain) and not applies("xtife", weighted)
    assert applies("nuclear_norm", plain) and not applies("nuclear_norm", weighted)
    slopes = _small("d", unit_slope_sd=0.5, additive_unit_fe=True)
    assert applies("linear_ife", slopes) and applies("linear_ife_cluster", slopes)
    for name in ("linear_ife_bc", "linear_ife_jk", "xtife", "fect", "fect_mc"):
        assert not applies(name, slopes)


def test_tasks_run_in_parallel_and_keep_their_order() -> None:
    tasks = [(str(x), math.sqrt, (x,)) for x in (16.0, 4.0, 9.0)]
    assert run_tasks(tasks, jobs=2) == [4.0, 2.0, 3.0]
    assert run_tasks(tasks, jobs=1) == [4.0, 2.0, 3.0]


def test_run_with_the_inference_estimators(tmp_path: Path) -> None:
    design = Design(_small("small_hetero", hetero_unit=1.0, x_time_loading=1.0), "Hetero")
    estimators = [
        "linear_ife",
        "linear_ife_hc1",
        "linear_ife_cluster",
        "linear_ife_bc",
        "linear_ife_jk",
        "linear_ife_boot",
    ]
    out = tmp_path / "report.md"
    results = run([design], reps=3, seed=0, estimators=estimators, out=out)

    assert results["converged"].all()
    assert results["se"].notna().all()
    wide = results.pivot(index="rep", columns="estimator", values="beta_hat")
    for name in ("linear_ife_hc1", "linear_ife_cluster", "linear_ife_boot"):
        np.testing.assert_array_equal(wide[name], wide["linear_ife"])
    for name in ("linear_ife_bc", "linear_ife_jk"):
        assert not np.allclose(wide[name], wide["linear_ife"])


def test_analytic_bias_correction_runs_on_missing_cells(tmp_path: Path) -> None:
    design = Design(_small("small_miss", missing_rate=0.2, lag_y=0.5), "Missing cells")
    estimators = ["linear_ife_bc", "linear_ife_dyn"]
    results = run([design], reps=2, seed=0, estimators=estimators, out=tmp_path / "report.md")
    assert set(results["estimator"]) == set(estimators)
    assert results["beta_hat"].notna().all()


def test_unknown_estimator_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown estimators"):
        run([DESIGNS["baseline"]], reps=2, seed=0, estimators=["nope"], out=tmp_path / "r.md")


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_r_batch_matches_linear_ife(tmp_path: Path) -> None:
    design = Design(_small("small_r", missing_rate=0.2, additive_unit_fe=True), "R check")
    results = run(
        [design],
        reps=3,
        seed=0,
        estimators=["linear_ife", "xtife", "xtife_bc"],
        out=tmp_path / "report.md",
    )
    if results.loc[results["estimator"] == "xtife", "message"].str.contains("not installed").any():
        pytest.skip("xtife not installed")
    wide = results.pivot(index="rep", columns="estimator", values="beta_hat")
    np.testing.assert_allclose(wide["linear_ife"], wide["xtife"], atol=1e-5)
    corrected = results[results["estimator"] == "xtife_bc"]
    assert corrected["beta_hat"].notna().all()
    assert corrected["se"].notna().all()
    assert not np.allclose(wide["xtife_bc"], wide["xtife"])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_fect_matrix_completion_matches_nuclear_norm() -> None:
    """fect at our penalty gives our β, once its treated last row is dropped."""
    dgp = _small("small_mc", missing_rate=0.2, additive_unit_fe=True)
    worlds = [dgp.simulate(seed) for seed in (0, 1)]
    fits = fit_r("fect_mc", worlds, tol=1e-10, max_iter=10_000)
    if "not installed" in fits[0].message:
        pytest.skip("fect not installed")
    for world, fit in zip(worlds, fits, strict=True):
        sample, effects, threshold = nuclear_setup(world)
        kept = slice(0, -1)
        sample = Sample(sample.y[kept], sample.X[kept], sample.cells[kept], sample.shape)
        ours = nuclear_norm_regression(
            sample, **effects, threshold=threshold, tol=1e-10, max_iter=10_000
        )
        np.testing.assert_allclose(fit.beta_hat, ours.beta, atol=1e-5)


def test_cell_hetero_writes_precision_weights() -> None:
    world = LinearIFEDGP(n=10, t=8, r=1, beta=(1.0,), cell_hetero=1.0).simulate(0)
    panel = world.panel
    assert panel.weights is not None
    epsilon = world.epsilon[panel.unit_codes, panel.time_codes]
    plain = LinearIFEDGP(n=10, t=8, r=1, beta=(1.0,)).simulate(0)
    unscaled = plain.epsilon[panel.unit_codes, panel.time_codes]
    np.testing.assert_allclose(epsilon**2 * panel.weights, unscaled**2)


def test_lag_y_adds_the_lagged_outcome() -> None:
    world = LinearIFEDGP(n=6, t=10, r=1, beta=(1.0,), lag_y=0.5).simulate(1)
    panel = world.panel
    assert world.covariate_names == ("ylag", "x1")
    assert panel.n_times == 9 and panel.is_balanced
    np.testing.assert_allclose(world.beta, [0.5, 1.0])
    y, ylag = panel.to_dense(panel.y), panel.to_dense(panel.X)[:, :, 0]
    np.testing.assert_allclose(ylag[:, 1:], y[:, :-1])


def test_missing_on_shock_drops_bad_shocks() -> None:
    dgp = LinearIFEDGP(n=60, t=60, r=1, beta=(1.0,), missing_rate=0.3, missing_on_shock=2.0)
    world = dgp.simulate(2)
    mask = world.panel.observation_mask()
    assert world.epsilon[mask].mean() > 0.2 > world.epsilon[~mask].mean()
