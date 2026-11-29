"""Analytic and jackknife bias corrections of the linear estimator."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from simulate import ife_panel, panel_from_grid, random_mask

from pyife import LinearIFE, PanelData
from pyife.linear.bias import analytic_bias_correction, bias_numerators, identifying_spread
from pyife.linear.estimator import bai_z

EFFECTS = [
    {"unit": False, "time": False, "intercept": False},
    {"unit": True, "time": False, "intercept": True},
    {"unit": False, "time": True, "intercept": True},
    {"unit": True, "time": True, "intercept": True},
]


def _hetero_grid(seed: int, n: int = 30, t: int = 25, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Bai-style design: X has unit and time terms, noise scales with λ_i and f_t."""
    rng = np.random.default_rng(seed)
    loadings, factors = rng.normal(size=(n, 1)), rng.normal(size=(t, 1))
    interactive = loadings @ factors.T
    x = rng.normal(size=(n, t, k))
    x[:, :, 0] += interactive + loadings + factors.T
    scale = np.exp(loadings / 2) * np.exp(factors.T / 2)
    y = x.sum(axis=2) + interactive + scale * rng.normal(size=(n, t))
    return y, x


def _hetero_panel(seed: int, k: int = 1, missing: float = 0.0) -> PanelData:
    y, x = _hetero_grid(seed, k=k)
    mask = random_mask(np.random.default_rng(seed), *y.shape, missing) if missing else None
    return panel_from_grid(y, x, mask)


def _fit(panel: PanelData, effects: dict[str, bool]):
    model = LinearIFE(
        n_factors=1,
        intercept=effects["intercept"],
        additive_unit_fe=effects["unit"],
        additive_time_fe=effects["time"],
        cov_type=None,
        tol=1e-12,
        max_iter=100000,
    )
    return model.fit(panel)


def _corrected(panel: PanelData, effects: dict[str, bool], **kwargs) -> tuple[np.ndarray, object]:
    fit = _fit(panel, effects)
    z = bai_z(panel.X, panel, fit.loadings, fit.factors, **effects)
    x = panel.X
    if effects["intercept"]:
        x = panel.demean(x, unit=effects["unit"], time=effects["time"], intercept=True)
    beta = analytic_bias_correction(
        panel.to_dense(x, fill=0.0),
        panel.to_dense(fit.resid, fill=0.0),
        panel.observation_mask(),
        fit.params.to_numpy(),
        fit.loadings,
        fit.factors,
        z,
        **effects,
        **kwargs,
    )
    return beta, fit


def _hat(basis: np.ndarray) -> np.ndarray:
    return basis @ np.linalg.pinv(basis)


def _bai_reference(
    x: np.ndarray, e: np.ndarray, loadings: np.ndarray, factors: np.ndarray, omega: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bai (2009) eq. (23)–(24) numerators on a balanced panel, as first written.

    ``omega`` is the ``(T, T)`` error covariance over time: diagonal in eq.
    (24), banded under Remark 6.
    """
    n_units, n_times = e.shape
    weights = loadings @ np.linalg.inv(loadings.T @ loadings / n_units)
    across_units = x - np.einsum("ij,jtk->itk", _hat(loadings), x)
    across_times = x - np.einsum("ts,isk->itk", _hat(factors), x)
    sigma2_unit = (e**2).mean(axis=1)
    b = np.einsum("itk,tr,ir,i->k", across_units, factors, weights, sigma2_unit)
    c = np.einsum("itk,ts,sr,ir->k", across_times, omega, factors, weights)
    return b / (n_units * n_times), c / (n_units * n_times)


def _bartlett_omega(e: np.ndarray, lags: int) -> np.ndarray:
    """Bai's Remark 6: ``Ω̂_ts = (1 - |t-s|/(lags+1)) mean_i e_it e_is`` within ``lags``."""
    gap = np.abs(np.subtract.outer(np.arange(e.shape[1]), np.arange(e.shape[1])))
    return np.clip(1 - gap / (lags + 1), 0, None) * (e.T @ e / e.shape[0])


# ----------------------------------------------------------------------
# Known answers
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("missing", "lags", "dynamic"),
    [
        (0.0, 0, False),
        (0.2, 0, False),
        (0.0, 2, False),
        (0.2, 2, False),
        (0.0, 1, True),
        (0.2, 1, True),
    ],
)
def test_analytic_correction_is_exact_without_noise(
    missing: float, lags: int, dynamic: bool
) -> None:
    panel, beta = ife_panel(6, n=24, t=20, beta=(1.0, -0.5), noise=0.0, missing=missing)
    effects = {"unit": False, "time": False, "intercept": False}
    corrected, _ = _corrected(panel, effects, lags=lags, dynamic=dynamic)
    np.testing.assert_allclose(corrected, beta, atol=1e-6)


@pytest.mark.parametrize("effects", EFFECTS)
@pytest.mark.parametrize("lags", [0, 2])
def test_balanced_equals_bai(effects: dict[str, bool], lags: int) -> None:
    """On a balanced panel the SWW terms are Bai's eq. (23)–(24), and Remark 6 for lags > 0."""
    panel = _hetero_panel(9, k=2)
    corrected, fit = _corrected(panel, effects, lags=lags)
    x = panel.X
    if effects["intercept"] or effects["unit"] or effects["time"]:
        x = panel.demean(x, unit=effects["unit"], time=effects["time"], intercept=True)
    x = panel.to_dense(np.asarray(x))
    e = panel.to_dense(fit.resid)
    b, c = _bai_reference(x, e, fit.loadings, fit.factors, _bartlett_omega(e, lags))
    z = bai_z(panel.X, panel, fit.loadings, fit.factors, **effects)
    expected = fit.params + np.linalg.solve(
        z.T @ z / panel.n_obs, b / panel.n_units + c / panel.n_times
    )
    np.testing.assert_allclose(corrected, expected, rtol=1e-10, atol=1e-12)


def test_lone_intercept_is_partialled_out_with_the_factors() -> None:
    """With only an intercept, ``x`` is first regressed on the constant along Bai's Z."""
    panel = _hetero_panel(9, k=2)
    effects = {"unit": False, "time": False, "intercept": True}
    corrected, fit = _corrected(panel, effects)
    none = {"unit": False, "time": False, "intercept": False}
    z_x = bai_z(panel.X, panel, fit.loadings, fit.factors, **none)
    z_1 = bai_z(np.ones(panel.n_obs), panel, fit.loadings, fit.factors, **none)
    gamma = z_1 @ z_x / (z_1 @ z_1)
    x = panel.to_dense(panel.X - gamma)
    e = panel.to_dense(fit.resid)
    b, c = _bai_reference(x, e, fit.loadings, fit.factors, np.diag((e**2).mean(axis=0)))
    z = bai_z(panel.X, panel, fit.loadings, fit.factors, **effects)
    expected = fit.params + np.linalg.solve(
        z.T @ z / panel.n_obs, b / panel.n_units + c / panel.n_times
    )
    np.testing.assert_allclose(corrected, expected, rtol=1e-10, atol=1e-12)


def test_lags_change_only_the_serial_term() -> None:
    """``lags`` moves ``c`` through the off-diagonal Ω̂ only; ``b`` and ``b₁`` stay put."""
    panel = _hetero_panel(10, k=2, missing=0.2)
    fit = _fit(panel, EFFECTS[0])
    x = panel.to_dense(panel.X, fill=0.0)
    e = panel.to_dense(fit.resid, fill=0.0)
    args = (x, e, panel.observation_mask(), fit.loadings, fit.factors)
    b0, c0, d0 = bias_numerators(*args, dynamic=True)
    b1, c1, d1 = bias_numerators(*args, lags=1, dynamic=True)
    np.testing.assert_allclose(b1, b0, rtol=1e-12)
    np.testing.assert_allclose(d1, d0, rtol=1e-12)
    assert not np.allclose(c1, c0)
    # The residuals are serially independent, so the extra terms are noise.
    assert np.max(np.abs(c1 - c0)) < 0.5 * np.max(np.abs(c0))


def test_lags_must_be_non_negative() -> None:
    panel = _hetero_panel(12)
    fit = _fit(panel, EFFECTS[0])
    with pytest.raises(ValueError, match="lags"):
        bias_numerators(
            panel.to_dense(panel.X),
            panel.to_dense(fit.resid),
            panel.observation_mask(),
            fit.loadings,
            fit.factors,
            lags=-1,
        )


# ----------------------------------------------------------------------
# Through the estimator
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("method", "missing"), [("analytic", 0.0), ("jackknife", 0.0), ("jackknife", 0.2)]
)
def test_bias_correction_is_exact_without_noise(method: str, missing: float) -> None:
    panel, beta = ife_panel(6, n=24, t=20, noise=0.0, missing=missing)
    model = LinearIFE(1, intercept=False, bias_correction=method, tol=1e-12, max_iter=5000)
    fit = model.fit(panel)
    np.testing.assert_allclose(fit.params, beta, atol=1e-6)
    np.testing.assert_allclose(fit.params_uncorrected, beta, atol=1e-6)
    assert fit.bias_correction == method


# ----------------------------------------------------------------------
# Covariates identified by few units: unit and group trends
# ----------------------------------------------------------------------
def _trend_panel(seed: int, group_size: int, *, contiguous: bool = False, noise: float = 1.0):
    """Two-way effects, one factor, and X trending with its group's linear and quadratic trend.

    The trends enter Y and, as controls, X: one column per group and power but
    the first group's (the time effects hold the common trend). Groups are
    ``i // n_groups`` blocks when ``contiguous``, else interleaved ``i % n_groups``.
    """
    n, t = 24, 20
    rng = np.random.default_rng(seed)
    interactive = rng.normal(size=(n, 1)) @ rng.normal(size=(t, 1)).T
    n_groups = n // group_size
    groups = np.arange(n) // group_size if contiguous else np.arange(n) % n_groups
    s = np.arange(t) / (t - 1)
    slopes = rng.normal(size=(n_groups, 2))
    trend = slopes[groups, :1] * s + slopes[groups, 1:] * s**2
    x = rng.normal(size=(n, t)) + interactive + 3 * trend
    y = x + trend + interactive + rng.normal(size=n)[:, None] + rng.normal(size=t)
    y = y + noise * rng.normal(size=(n, t))
    member = (groups[:, None] == np.arange(1, n_groups)).astype(float)  # (N, G - 1)
    controls = [member[:, None, :] * s[None, :, None] ** power for power in (1, 2)]
    covariates = np.concatenate([x[:, :, None], *controls], axis=2)
    return panel_from_grid(y, covariates)


def test_spread_counts_the_units_and_periods_behind_each_coefficient() -> None:
    n, t = 10, 6
    rng = np.random.default_rng(0)
    four_units = np.zeros((n, t))
    four_units[:4] = 1.0
    one_unit = np.zeros((n, t))
    one_unit[4] = rng.normal(size=t)
    elsewhere = np.zeros((n, t))
    elsewhere[5:] = rng.normal(size=(5, t))
    z = np.column_stack([four_units.ravel(), one_unit.ravel(), elsewhere.ravel()])
    units, periods = identifying_spread(
        z, np.repeat(np.arange(n), t), np.tile(np.arange(t), n), (n, t)
    )
    np.testing.assert_allclose(units[:2], [4.0, 1.0])
    np.testing.assert_allclose(periods[0], t)


def test_spread_sees_a_unit_specific_part_net_of_the_other_columns() -> None:
    n, t = 10, 6
    rng = np.random.default_rng(1)
    common = rng.normal(size=(n, t))
    unit_trend = np.zeros((n, t))
    unit_trend[0] = np.arange(t)
    # Each column alone is spread over every unit, but net of the first, the
    # second is unit 0's trend: its β is identified by that unit alone.
    z = np.column_stack([common.ravel(), (common + unit_trend).ravel()])
    units, _ = identifying_spread(z, np.repeat(np.arange(n), t), np.tile(np.arange(t), n), (n, t))
    assert units[1] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("method", ["analytic", "jackknife"])
def test_corrections_refuse_unit_trends(method: str) -> None:
    model = LinearIFE(
        1, additive_unit_fe=True, additive_time_fe=True, bias_correction=method, max_iter=5000
    )
    with pytest.raises(ValueError, match="identified by many units and periods"):
        model.fit(_trend_panel(2, group_size=1))


@pytest.mark.parametrize("method", ["analytic", "jackknife"])
def test_corrections_take_group_trends(method: str) -> None:
    panel = _trend_panel(3, group_size=4, noise=0.0)
    model = LinearIFE(
        1,
        additive_unit_fe=True,
        additive_time_fe=True,
        bias_correction=method,
        tol=1e-12,
        max_iter=20000,
    )
    fit = model.fit(panel)
    assert fit.params["x1"] == pytest.approx(1.0, abs=1e-6)


def test_jackknife_names_groups_lost_in_a_half_panel() -> None:
    panel = _trend_panel(4, group_size=4, contiguous=True)
    model = LinearIFE(1, additive_unit_fe=True, additive_time_fe=True, bias_correction="jackknife")
    with pytest.raises(ValueError, match="a half panel cannot be fitted"):
        model.fit(panel)


def test_jackknife_refits_on_four_half_panels(monkeypatch: pytest.MonkeyPatch) -> None:
    panel, _ = ife_panel(8, n=20, t=16)
    seen: list[tuple[int, int]] = []
    original = LinearIFE.fit

    def spy(self: LinearIFE, sub: PanelData):
        seen.append((sub.n_units, sub.n_times))
        return original(self, sub)

    monkeypatch.setattr(LinearIFE, "fit", spy)
    LinearIFE(n_factors=1, bias_correction="jackknife", cov_type=None).fit(panel)
    assert seen == [(20, 16), (10, 16), (10, 16), (20, 8), (20, 8)]


# ----------------------------------------------------------------------
# Against xtife
# ----------------------------------------------------------------------
def _xtife_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(
        ["Rscript", "-e", "cat(requireNamespace('xtife', quietly = TRUE))"],
        capture_output=True,
        text=True,
        check=False,
    )
    return check.stdout.strip() == "TRUE"


needs_xtife = pytest.mark.skipif(not _xtife_available(), reason="Rscript or xtife not installed")


def _run_r(tmp_path: Path, panel: PanelData, script: str) -> dict[str, np.ndarray]:
    """Run ``script`` on ``panel``; it writes ``name v1 v2 ...`` lines and CSVs to ``out``."""
    data, path = tmp_path / "panel.csv", tmp_path / "script.R"
    panel.frame.to_csv(data, index=False)
    path.write_text(script)
    out = subprocess.run(
        ["Rscript", path, data, tmp_path], capture_output=True, text=True, check=True
    )
    values = {}
    for line in out.stdout.strip().splitlines():
        name, *numbers = line.split()
        values[name] = np.array([float(v) for v in numbers])
    for name in ("F", "L", "u"):
        csv = tmp_path / f"{name}.csv"
        if csv.exists():
            values[name] = np.loadtxt(csv, delimiter=",", ndmin=2)
    return values


R_BIAS = """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
fit <- xtife::ife(y ~ x1, data = d, index = c("i", "t"), r = 1, force = "none",
                  bias_corr = TRUE, tol = 1e-12, max_iter = 100000)
cat("raw", fit$coef_raw, "\\n")
cat("corrected", sprintf("%.15f", fit$coef), "\\n")
"""


@needs_xtife
def test_bias_numerators_match_xtife(tmp_path: Path) -> None:
    """With xtife's D (``M_F X`` only), our ``b`` and ``c`` reproduce its β†.

    xtife demeans by the grand mean but does not partial the constant out
    of the tangent projection, so ``constant=False`` here.
    """
    panel = _hetero_panel(9)
    r = _run_r(tmp_path, panel, R_BIAS)
    # xtife removes the grand mean once, then fits the factors; pyife fits the
    # level beside the factors. Compare the bias terms on xtife's estimator.
    centered = panel.frame.assign(y=panel.frame["y"] - panel.y.mean())
    centered["x1"] = centered["x1"] - centered["x1"].mean()
    demeaned = panel.with_frame(centered)
    fit = _fit(demeaned, {"unit": False, "time": False, "intercept": False})
    np.testing.assert_allclose(fit.params, r["raw"], atol=1e-8)
    x = demeaned.to_dense(demeaned.X)
    e = panel.to_dense(fit.resid)
    b, c, _ = bias_numerators(x, e, panel.observation_mask(), fit.loadings, fit.factors)
    m_f = np.eye(panel.n_times) - _hat(fit.factors)
    x_tilde = (x[:, :, 0] @ m_f).ravel()
    d_xtife = x_tilde @ x_tilde / panel.n_obs
    expected = fit.params + (b / panel.n_units + c / panel.n_times) / d_xtife
    np.testing.assert_allclose(expected, r["corrected"], atol=1e-8)


R_UNBALANCED = """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d <- d[order(d$i, d$t), ]
fit <- xtife::ife_unbalanced(y ~ x1 + x2, data = d, index = c("i", "t"), r = 1,
                             bias_corr = TRUE, init = "ols", exog = "strict",
                             tol = 1e-12, tol_em = 1e-13, max_iter_em = 100000L)
N <- fit$N; TT <- fit$TT; p <- 2L; ui <- fit$unit_idx; ti <- fit$time_idx
X <- as.matrix(d[, c("x1", "x2")])
rows <- lapply(seq_len(N), function(i) which(ui == i))
obs_t <- lapply(rows, function(r) ti[r])
# xtife's own pieces, with the delta/omega iteration run to convergence.
do <- xtife:::.ife_delta_omega_unb(X, fit$F_hat, fit$Lambda_hat, ui, ti, N, TT, 1L, p,
                                   rows, obs_t, tol_do = 1e-14, max_iter_do = 100000L)
im <- xtife:::.ife_intermediates_unb(do$delta_arr, do$omega_arr, fit$F_hat, fit$Lambda_hat,
                                     do$L_ff_inv, do$L_lam_inv, obs_t, do$time_obs_i,
                                     N, TT, 1L, p)
se <- xtife:::.ife_se_unb(fit$coef_raw, X, do$delta_arr, do$omega_arr, fit$F_hat,
                          fit$Lambda_hat, fit$residuals, ui, ti, N, TT, 1L, "standard",
                          fit$n_obs, rows, obs_t, L_T = 2L)
bias <- function(exog, se_type) {
  xtife:::.ife_bias_unb(fit$coef_raw, do$delta_arr, do$omega_arr, fit$F_hat, fit$Lambda_hat,
                        fit$residuals, ui, ti, do$L_ff_inv, do$L_lam_inv, im$Delta_arr,
                        im$Xi_arr, se$W_x_inv, N, TT, p, fit$n_obs, X_long = X,
                        unit_rows = rows, unit_obs_t = obs_t, exog = exog,
                        se_type = se_type, L_T = 2L)
}
strict <- bias("strict", "standard")
hac <- bias("strict", "hac")
weak <- bias("weak", "standard")
f <- function(v) paste(sprintf("%.17g", v), collapse = " ")
cat("raw", f(fit$coef_raw), "\\n")
cat("xtife", f(fit$coef), "\\n")
cat("corrected", f(strict$beta_abc), "\\n")
cat("b35", f(strict$b3 + strict$b5), "\\n")
cat("b46", f(strict$b4 + strict$b6), "\\n")
cat("b46_hac", f(hac$b4 + hac$b6), "\\n")
cat("b2_weak", f(weak$b2), "\\n")
save <- function(m, name) {
  write.table(m, file.path(args[2], paste0(name, ".csv")), sep = ",",
              row.names = FALSE, col.names = FALSE)
}
save(fit$F_hat, "F")
save(fit$Lambda_hat, "L")
save(fit$residuals, "u")
"""


@needs_xtife
def test_unbalanced_matches_xtife(tmp_path: Path) -> None:
    """Su, Wang & Wang (2025) terms against ``xtife::ife_unbalanced``.

    Compared, from xtife's own ``F``, ``Λ`` and residuals (so independent of
    ``D``): ``b/N = -(b₃+b₅)/√NT`` and ``c/T = -(b₄+b₆)/√NT``; with
    ``lags=1``, ``c`` against xtife's HAC ``b₄+b₆`` at ``L_T = 2`` (same
    Bartlett weights); and ``b₁/T`` against xtife's weak-exogeneity ``b₂``
    at ``L_T = 2``, which weights lag one by ``1/2`` where Moon & Weidner
    weight it by 1, so ``b₁/T = -2 b₂/√NT``. End to end, our β† from our own
    fit equals xtife's ``β̂_abc`` once xtife's δ/ω iteration (default
    tolerance 1e-6, 200 sweeps) is run to convergence.
    """
    panel = _hetero_panel(13, k=2, missing=0.25)
    r = _run_r(tmp_path, panel, R_UNBALANCED)
    effects = {"unit": False, "time": False, "intercept": False}
    corrected, fit = _corrected(panel, effects)
    np.testing.assert_allclose(fit.params, r["raw"], atol=1e-8)
    np.testing.assert_allclose(corrected, r["corrected"], atol=1e-8)
    np.testing.assert_allclose(corrected, r["xtife"], atol=1e-4)

    root_nt = np.sqrt(panel.n_units * panel.n_times)
    x = panel.to_dense(panel.X, fill=0.0)
    e = panel.to_dense(r["u"][:, 0], fill=0.0)
    args = (x, e, panel.observation_mask(), r["L"], r["F"])
    b, c, b1 = bias_numerators(*args, dynamic=True, lags=1)
    np.testing.assert_allclose(b / panel.n_units, -r["b35"] / root_nt, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(c / panel.n_times, -r["b46_hac"] / root_nt, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(
        b1 / panel.n_times, -2 * r["b2_weak"] / root_nt, rtol=1e-8, atol=1e-12
    )
    _, c0, _ = bias_numerators(*args)
    np.testing.assert_allclose(c0 / panel.n_times, -r["b46"] / root_nt, rtol=1e-8, atol=1e-12)


R_DYNAMIC = """
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
m1 <- as.integer(Sys.getenv("M1"))
fit <- xtife::ife(y ~ x1, data = d, index = c("i", "t"), r = 1, force = "none",
                  method = "dynamic", bias_corr = TRUE, M1 = m1, tol = 1e-12, max_iter = 100000)
f <- function(v) paste(sprintf("%.17g", v), collapse = " ")
cat("raw", f(fit$coef_raw), "\\n")
cat("corrected", f(fit$coef), "\\n")
cat("B1", f(fit$B1_hat), "\\n")
save <- function(m, name) {
  write.table(m, file.path(args[2], paste0(name, ".csv")), sep = ",",
              row.names = FALSE, col.names = FALSE)
}
save(fit$F_hat, "F")
save(fit$Lambda_hat, "L")
save(t(fit$residuals), "u")
"""


@needs_xtife
@pytest.mark.parametrize("m1", [1, 2])
def test_dynamic_term_matches_xtife(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, m1: int
) -> None:
    """Moon & Weidner's ``B₁`` against ``xtife::ife(method = "dynamic")``.

    From xtife's own ``F``, ``Λ`` and residuals, ``b₁/T`` equals xtife's
    numerator ``D₀ B̂₁``. xtife's dynamic D is ``D₀ = |M_Λ X M_F|²/NT``
    (Bai's Z on a balanced panel), not the static ``|X M_F|²/NT``.
    xtife reports the bias-corrected residuals, so the raw ones are rebuilt.
    """
    monkeypatch.setenv("M1", str(m1))
    panel = _hetero_panel(14)
    r = _run_r(tmp_path, panel, R_DYNAMIC)
    x = panel.to_dense(np.asarray(panel.demean(panel.X, intercept=True)))
    e = r["u"] - x[:, :, 0] * (r["raw"] - r["corrected"])
    _, _, b1 = bias_numerators(
        x, e, panel.observation_mask(), r["L"], r["F"], lags=m1, dynamic=True
    )
    m_f = np.eye(panel.n_times) - _hat(r["F"])
    m_l = np.eye(panel.n_units) - _hat(r["L"])
    x_tilde = (m_l @ x[:, :, 0] @ m_f).ravel()
    d_xtife = x_tilde @ x_tilde / panel.n_obs
    np.testing.assert_allclose(b1 / panel.n_times, d_xtife * r["B1"], rtol=1e-10)
