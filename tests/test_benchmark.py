"""Tests for the linear IFE Monte Carlo design and benchmark table."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from benchmark import run
from dgp import LinearIFEDGP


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
    y = world.panel.to_dense_outcome()
    x = world.panel.to_dense_covariates()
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
    y = world.panel.to_dense_outcome()
    x = world.panel.to_dense_covariates()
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


def test_same_seed_repeats_the_draw() -> None:
    dgp = LinearIFEDGP(n=4, t=4, r=1, beta=(1.0,))
    first = dgp.simulate(3)
    second = dgp.simulate(3)
    assert np.allclose(first.panel.y, second.panel.y)
    assert not np.allclose(first.panel.y, dgp.simulate(4).panel.y)


def test_benchmark_records_ols_and_linear_ife(tmp_path: Path) -> None:
    dgp = LinearIFEDGP(n=12, t=10, r=1, beta=(1.0,), x_loading=1.0, sigma=1.0)
    out = tmp_path / "linear_ife.csv"
    results = run(
        dgp,
        reps=4,
        seed=0,
        estimators=["ols", "linear_ife"],
        out=out,
        make_report=True,
    )
    assert list(results.columns) == list(pd.read_csv(out).columns)
    assert len(results) == 8
    ols = results[results["estimator"] == "ols"]
    pyife = results[results["estimator"] == "linear_ife"]
    assert ols["converged"].all()
    assert ols["beta_hat"].notna().all()
    assert ols["se"].notna().all()
    assert pyife["converged"].all()
    assert pyife["beta_hat"].notna().all()
    assert pyife["se"].notna().all()
    assert pyife["message"].eq("").all()
    assert (tmp_path / "linear_ife_summary.csv").stat().st_size > 0
    assert (tmp_path / "linear_ife_error.png").stat().st_size > 0
    assert (tmp_path / "linear_ife_time.png").stat().st_size > 0
    assert (tmp_path / "linear_ife_se.png").stat().st_size > 0
