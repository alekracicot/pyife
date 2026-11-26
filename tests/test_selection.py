"""Choosing the number of factors with Bai–Ng and Ahn–Horenstein criteria."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from pyife import PanelData
from pyife.selection import FactorSelection, select_n_factors

R_SCRIPT = """
args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1])
out <- xtife::ife_select_r(
  y ~ x, data, c("i", "t"), r_max = as.integer(args[2]), force = "none",
  verbose = FALSE, tol = 1e-12, max_iter = 100000L
)
write.csv(out, args[3], row.names = FALSE)
"""


def _two_factor_frame(seed: int, n: int = 50, t: int = 50, n_factors: int = 2) -> pd.DataFrame:
    """Long frame with ``n_factors`` strong factors and one correlated regressor."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n, n_factors)) @ rng.normal(size=(t, n_factors)).T
    x = 0.5 * common + rng.normal(size=(n, t))
    y = 1.0 + 1.5 * x + common + rng.normal(size=(n, t))
    unit, time = np.meshgrid(np.arange(n), np.arange(t), indexing="ij")
    return pd.DataFrame({"i": unit.ravel(), "t": time.ravel(), "y": y.ravel(), "x": x.ravel()})


def _panel(frame: pd.DataFrame) -> PanelData:
    return PanelData(frame, unit="i", time="t", outcome="y", covariates=("x",))


@pytest.mark.parametrize("seed", range(5))
def test_two_strong_factors_are_selected(seed: int) -> None:
    result = select_n_factors(_panel(_two_factor_frame(seed)))
    assert isinstance(result, FactorSelection)
    assert result.selected["IC2"] == 2
    assert result.selected["ER"] == 2
    table = result.table
    assert list(table.index) == list(range(9))
    assert table.index.name == "r"
    assert table["converged"].all()
    np.testing.assert_allclose(table["V"], table["ssr"] / 2500)


def test_pure_noise_selects_zero() -> None:
    frame = _two_factor_frame(0, n_factors=0)
    result = select_n_factors(_panel(frame))
    assert result.selected["IC2"] == 0
    assert "IC2 -> 0" in result.summary()


def test_unbalanced_two_factors() -> None:
    frame = _two_factor_frame(1)
    rng = np.random.default_rng(1)
    keep = (rng.random(len(frame)) > 0.2) | (frame["i"] == frame["t"])
    panel = _panel(frame[keep])
    assert not panel.is_balanced
    assert panel.n_units == 50 and panel.n_times == 50
    # Over-specified fits converge slowly on unbalanced panels, so keep r_max small.
    result = select_n_factors(panel, r_max=4)
    assert result.selected["IC2"] == 2
    np.testing.assert_allclose(result.table["V"], result.table["ssr"] / panel.n_obs)


def test_r_max_validation() -> None:
    panel = _panel(_two_factor_frame(0, n=6, t=10))
    with pytest.raises(ValueError, match="at least 1"):
        select_n_factors(panel, r_max=0)
    with pytest.raises(ValueError, match="below"):
        select_n_factors(panel, r_max=5)
    assert len(select_n_factors(panel, r_max=4).table) == 5
    # The default r_max = min(8, 6 // 2) = 3.
    assert len(select_n_factors(panel).table) == 4


def _has_xtife() -> bool:
    check = 'quit(status = !requireNamespace("xtife", quietly = TRUE))'
    return subprocess.run(["Rscript", "-e", check], capture_output=True).returncode == 0


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not found")
def test_bai_ng_matches_xtife(tmp_path) -> None:
    if not _has_xtife():
        pytest.skip("R package xtife not installed")
    frame = _two_factor_frame(3, n=30, t=40)
    data_path, out_path = tmp_path / "panel.csv", tmp_path / "ic.csv"
    frame.to_csv(data_path, index=False)
    command = ["Rscript", "-e", R_SCRIPT, str(data_path), "5", str(out_path)]
    subprocess.run(command, capture_output=True, text=True, check=True)
    expected = pd.read_csv(out_path)

    # xtife removes the grand mean once, then fits the factors; pyife fits the
    # level beside the factors. Compare the criteria on xtife's estimator.
    demeaned = frame.assign(y=frame["y"] - frame["y"].mean(), x=frame["x"] - frame["x"].mean())
    result = select_n_factors(
        _panel(demeaned), r_max=5, intercept=False, tol=1e-12, max_iter=100000
    )
    for name in ("IC1", "IC2", "IC3"):
        np.testing.assert_allclose(result.table[name], expected[name], rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.table["V"], expected["V_r"], rtol=1e-6)


def test_ahn_horenstein_known_eigenvalues() -> None:
    from pyife.selection import _ahn_horenstein

    # n = t = 4, so μ_k = s_k² / 16 = 4, 2, 1, 0.5 and the mock μ_0 = 7.5 / ln 4.
    singular_values = 4 * np.sqrt([4.0, 2.0, 1.0, 0.5])
    mock = 7.5 / np.log(4)
    out = _ahn_horenstein(singular_values, 4, 4, r_max=2)
    np.testing.assert_allclose(out["ER"], [mock / 4, 2, 2])
    gr = [
        np.log((7.5 + mock) / 7.5) / np.log(7.5 / 3.5),
        np.log(7.5 / 3.5) / np.log(3.5 / 1.5),
        np.log(3.5 / 1.5) / np.log(1.5 / 0.5),
    ]
    np.testing.assert_allclose(out["GR"], gr)


# Over-specified fits on the training folds (r = 3 > 2) can stop at max_iter on
# the EM path; the CV choice is still right. Tracked in .agent/tasklog.md.
@pytest.mark.filterwarnings("ignore::pyife.ConvergenceWarning")
def test_cross_validation_selects_the_true_rank() -> None:
    rng = np.random.default_rng(3)
    n, t = 40, 30
    interactive = rng.normal(size=(n, 2)) @ rng.normal(size=(t, 2)).T
    x = rng.normal(size=(n, t)) + interactive
    y = x + interactive + rng.normal(size=(n, t))
    units, times = np.nonzero(rng.random((n, t)) > 0.1)
    frame = pd.DataFrame({"i": units, "t": times, "y": y[units, times], "x": x[units, times]})
    panel = PanelData(frame, unit="i", time="t", outcome="y", covariates=["x"])
    choice = select_n_factors(panel, r_max=3, cv_folds=4, random_state=0)
    assert choice.selected["CV"] == 2
    assert choice.table["CV"].notna().all()
    with pytest.raises(ValueError, match="cv_folds"):
        select_n_factors(panel, r_max=2, cv_folds=1)
