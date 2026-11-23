"""Tests for the Monte Carlo design, the runner, and the report."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from benchmark import run
from designs import DESIGNS, SUITES, Design
from dgp import LinearIFEDGP
from report import markdown_table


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


def test_suites_name_known_designs() -> None:
    for members in SUITES.values():
        assert set(members) <= set(DESIGNS)
    assert set(SUITES["core"]) == set(DESIGNS)
    for name, design in DESIGNS.items():
        assert design.name == name
        assert design.note


def test_markdown_table_pads_and_aligns() -> None:
    frame = pd.DataFrame({"design": ["a", "long"], "x": ["1.0", "10.0"]})
    lines = markdown_table(frame).splitlines()
    assert lines[0] == "| design |    x |"
    assert lines[1] == "| ------ | ---: |"
    assert lines[3] == "| long   | 10.0 |"


def _small(name: str, **changes: object) -> LinearIFEDGP:
    settings = {"n": 12, "t": 10, "r": 1, "beta": (1.0,), **changes}
    return LinearIFEDGP(name=name, **settings)


def test_run_writes_the_run_folder_and_report(tmp_path: Path) -> None:
    designs = [
        Design(_small("small"), "Small balanced panel"),
        Design(_small("small_k2", beta=(1.0, -1.0)), "Two regressors"),
    ]
    results = run(designs, reps=4, seed=0, estimators=["linear_ife"], out=tmp_path)

    assert len(results) == 4 * (1 + 2)
    assert results["converged"].all()
    assert results["beta_hat"].notna().all()
    assert results["se"].notna().all()
    for name in (
        "results.csv",
        "designs.csv",
        "run.json",
        "summary.csv",
        "agreement.csv",
        "report.md",
        "overview.png",
    ):
        assert (tmp_path / name).stat().st_size > 0
    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["reps"] == 4
    report = (tmp_path / "report.md").read_text()
    assert "## Coverage of the 95% interval" in report
    assert "small_k2 · x2" in report
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert set(summary["estimator"]) == {"linear_ife"}
    assert (summary["failed"] == 0).all()


def test_unknown_estimator_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown estimators"):
        run([DESIGNS["baseline"]], reps=2, seed=0, estimators=["nope"], out=tmp_path)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_r_batch_matches_linear_ife(tmp_path: Path) -> None:
    design = Design(_small("small_r", missing_rate=0.2, additive_unit_fe=True), "R check")
    results = run(
        [design],
        reps=3,
        seed=0,
        estimators=["linear_ife", "xtife"],
        out=tmp_path,
        make_report=False,
    )
    if results.loc[results["estimator"] == "xtife", "message"].str.contains("not installed").any():
        pytest.skip("xtife not installed")
    wide = results.pivot(index="rep", columns="estimator", values="beta_hat")
    np.testing.assert_allclose(wide["linear_ife"], wide["xtife"], atol=1e-5)
