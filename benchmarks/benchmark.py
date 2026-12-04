"""Run the linear IFE Monte Carlo and write one report.

Each design in ``designs.py`` is simulated ``--reps`` times, and every
estimator fits the same draws. Designs run in parallel. A fit stops after
``--max-iter`` iterations; the report counts the fits that did not converge
instead of waiting for them. The run also checks choosing R, factor bands,
and imputation (``extras.py``). It writes one file:
``benchmarks/output/report.md``.

Examples
--------
uv run python benchmarks/benchmark.py                        # standard suite
uv run python benchmarks/benchmark.py --suite smoke --reps 20 --extras-reps 0
uv run python benchmarks/benchmark.py --design miss20_unit twoway_fe --reps 100
uv run python benchmarks/benchmark.py --list
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import platform
import shutil
import subprocess
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from designs import DESIGNS, SUITES, Design
from dgp import LinearIFEDGP, SimulatedPanel
from extras import STUDIES
from report import write_report

import pyife
from pyife import IFEResults, LinearIFE, PanelData
from pyife.linear.solver import Sample, nuclear_norm_regression, nuclear_threshold

R_SCRIPT = Path(__file__).resolve().parent / "r" / "fit_linear_ife.R"
DEFAULT_OUT = Path(__file__).resolve().parent / "output" / "report.md"

# LinearIFE settings of each Python estimator, on top of the design's rank and
# additive effects.
PYTHON_ESTIMATORS: dict[str, dict[str, Any]] = {
    "linear_ife": {"cov_type": "nonrobust"},
    "linear_ife_bc": {"bias_correction": "analytic", "cov_type": "HC1"},
    "linear_ife_jk": {"bias_correction": "jackknife", "cov_type": "HC1"},
    "linear_ife_dyn": {"bias_correction": "dynamic", "bias_lags": 1, "cov_type": "HC1"},
    "linear_ife_unweighted": {"unweighted": True},
    "linear_ife_nn": {"start": "nuclear", "cov_type": "nonrobust"},
}
# Covariance variants: linear_ife's fit with other standard errors, no refit.
COV_VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "linear_ife_hc1": ("HC1", {}),
    "linear_ife_cluster": ("cluster", {}),
    "linear_ife_boot": ("bootstrap", {"reps": 99}),
}
# R estimator -> package that provides it.
R_ESTIMATORS = {"xtife": "xtife", "xtife_bc": "xtife", "fect": "fect", "fect_mc": "fect"}
ESTIMATORS = (*PYTHON_ESTIMATORS, "nuclear_norm", *COV_VARIANTS, *R_ESTIMATORS)
# Opt-in: the bootstrap refits 99 times per draw; the nuclear start matches
# linear_ife except where it lands in strong_x's local optimum; the raw
# nuclear norm β, in pyife and fect, is biased by its penalty.
OPT_IN = ("linear_ife_boot", "linear_ife_nn", "nuclear_norm", "fect_mc")
DEFAULT_ESTIMATORS = tuple(name for name in ESTIMATORS if name not in OPT_IN)
RESULT_COLUMNS = [
    "design",
    "rep",
    "seed",
    "estimator",
    "coef",
    "beta_true",
    "beta_hat",
    "se",
    "converged",
    "n_iter",
    "seconds",
    "message",
]


@dataclass
class Estimate:
    """One estimator's fit of one draw, in the design's covariate order.

    ``cov`` is the full covariance of ``beta_hat``; only pyife fits carry it.
    """

    beta_hat: np.ndarray | None
    se: np.ndarray | None = None
    cov: np.ndarray | None = None
    converged: bool = False
    n_iter: float | None = None
    seconds: float | None = None
    message: str = ""


def _failure(message: str) -> Estimate:
    """Estimate for a fit that produced no coefficients."""
    return Estimate(beta_hat=None, message=" ".join(message.split())[:300])


# ----------------------------------------------------------------------
# Python estimators: one draw at a time
# ----------------------------------------------------------------------
def applies(name: str, dgp: LinearIFEDGP) -> bool:
    """Whether estimator ``name`` has something to show on ``dgp``.

    The analytic corrections and the R packages take no weights, dropping
    the weights matters only when there are some, and the dynamic
    correction is for a lagged outcome. The nuclear norm fit ignores
    weights. Both corrections refuse unit trends and unit slopes, since
    each unit's control or slope rests on one unit (tested in
    ``tests/test_linear_bias.py``). The R estimators skip unit slopes: their
    N slopes are scored through the covariance, which R does not return.
    """
    weighted = dgp.cell_hetero > 0
    per_unit = dgp.trend_group == 1 or dgp.unit_slope_sd > 0
    if name in ("linear_ife_bc", "linear_ife_jk") and per_unit:
        return False
    if name in R_ESTIMATORS:
        return not weighted and not dgp.unit_slope_sd
    if name == "nuclear_norm":
        return not weighted
    if name == "linear_ife_unweighted":
        return weighted
    if name == "linear_ife_dyn":
        return dgp.lag_y != 0 and not weighted
    if name == "linear_ife_bc":
        return not weighted
    return True


def fit_linear_ife(
    world: SimulatedPanel, name: str, tol: float, max_iter: int
) -> tuple[Estimate, IFEResults | None]:
    """Fit ``LinearIFE`` with the settings of estimator ``name``.

    The draw's seed seeds the bootstrap, so a rerun repeats it. The setting
    ``unweighted`` drops the panel's weight column first.
    """
    settings = dict(PYTHON_ESTIMATORS[name])
    panel = world.panel
    if settings.pop("unweighted", False) and panel.weights is not None:
        spec = dataclasses.replace(panel.spec, weights=None)
        panel = PanelData(panel.frame, **dataclasses.asdict(spec))
    estimator = LinearIFE(
        n_factors=world.dgp.n_factors,
        additive_unit_fe=world.dgp.additive_unit_fe,
        additive_time_fe=world.dgp.additive_time_fe,
        tol=tol,
        max_iter=max_iter,
        random_state=world.seed,
        **settings,
    )
    started = time.perf_counter()
    try:
        result = estimator.fit(panel)
    except (ValueError, RuntimeError, NotImplementedError, np.linalg.LinAlgError) as exc:
        return _failure(str(exc)), None
    estimate = Estimate(
        beta_hat=result.params.to_numpy(),
        se=_bse(result),
        cov=result.cov,
        converged=result.converged,
        n_iter=float(result.n_iter),
        seconds=time.perf_counter() - started,
    )
    return estimate, result


def cov_variant(base: tuple[Estimate, IFEResults | None], name: str) -> Estimate:
    """``linear_ife``'s fit with the standard errors of variant ``name``."""
    estimate, result = base
    if result is None:
        return estimate
    cov_type, cov_kwds = COV_VARIANTS[name]
    started = time.perf_counter()
    try:
        robust = result.get_robustcov_results(cov_type, **cov_kwds)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return _failure(str(exc))
    return dataclasses.replace(
        estimate,
        se=_bse(robust),
        cov=robust.cov,
        seconds=estimate.seconds + time.perf_counter() - started,
    )


def _bse(result: IFEResults) -> np.ndarray | None:
    return None if result.cov is None else result.bse.to_numpy()


def nuclear_setup(world: SimulatedPanel) -> tuple[Sample, dict[str, bool], float]:
    """Return the draw as a solver sample, its additive effects, and the default penalty."""
    panel = world.panel
    sample = Sample(panel.y, panel.X, panel.cells, panel.shape)
    dgp = world.dgp
    effects = {"unit": dgp.additive_unit_fe, "time": dgp.additive_time_fe, "intercept": True}
    return sample, effects, nuclear_threshold(sample, **effects)


def fit_nuclear(world: SimulatedPanel, tol: float, max_iter: int) -> Estimate:
    """Nuclear norm regression β at the default penalty, without a standard error.

    The time is the fit's, as for ``fect_mc``, which is given the penalty.
    """
    sample, effects, threshold = nuclear_setup(world)
    started = time.perf_counter()
    fit = nuclear_norm_regression(
        sample, **effects, threshold=threshold, tol=tol, max_iter=max_iter
    )
    return Estimate(
        beta_hat=fit.beta,
        converged=fit.converged,
        n_iter=float(fit.n_iter),
        seconds=time.perf_counter() - started,
    )


# ----------------------------------------------------------------------
# R estimators: every draw of a design in one Rscript call
# ----------------------------------------------------------------------
def fit_r(name: str, worlds: Sequence[SimulatedPanel], tol: float, max_iter: int) -> list[Estimate]:
    """Fit all draws of one design with the R estimator ``name``.

    ``fect_mc`` gets each draw's default nuclear penalty, on fect's scale
    ``λ = τ / (N T)``.
    """
    if shutil.which("Rscript") is None:
        return [_failure("Rscript not found")] * len(worlds)
    first = worlds[0]
    spec = first.panel.spec
    names = list(spec.covariates)  # the scored ones, then any controls
    with tempfile.TemporaryDirectory() as directory:
        data_path = Path(directory) / "panels.csv"
        out_path = Path(directory) / "fits.csv"
        stacked = pd.concat(
            [world.panel.frame.assign(rep=rep) for rep, world in enumerate(worlds)],
            ignore_index=True,
        )
        stacked.to_csv(data_path, index=False)
        command = [
            "Rscript",
            str(R_SCRIPT),
            "--estimator", name,
            "--data", str(data_path),
            "--out", str(out_path),
            "--unit", spec.unit,
            "--time", spec.time,
            "--outcome", spec.outcome,
            "--covariates", ",".join(names),
            "--r", str(first.dgp.n_factors),
            "--force", first.force(),
            "--tol", str(tol),
            "--max-iter", str(max_iter),
        ]  # fmt: skip
        if name == "fect_mc":
            n, t = first.panel.shape
            lambdas = [nuclear_setup(world)[2] / (n * t) for world in worlds]
            command += ["--lambda", ",".join(map(repr, lambdas))]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not out_path.exists():
            lines = [line for line in completed.stderr.splitlines() if line.strip()]
            return [_failure(lines[-1] if lines else f"{name} failed")] * len(worlds)
        fits = pd.read_csv(out_path, dtype={"message": str})
    fits["message"] = fits["message"].fillna("")

    estimates = []
    for rep in range(len(worlds)):
        rows = fits[fits["rep"] == rep].set_index("coef").reindex(names)
        message = str(rows["message"].iloc[0]) if rows["message"].notna().all() else ""
        beta_hat = rows["beta_hat"].to_numpy(dtype=float)
        if not np.isfinite(beta_hat).all():
            estimates.append(_failure(message or f"{name} returned no coefficients"))
            continue
        se = rows["se"].to_numpy(dtype=float)
        estimates.append(
            Estimate(
                beta_hat=beta_hat,
                se=se if np.isfinite(se).all() else None,
                converged=bool(rows["converged"].iloc[0]),
                n_iter=float(rows["n_iter"].iloc[0]),
                seconds=float(rows["seconds"].iloc[0]),
                message=message,
            )
        )
    return estimates


def r_versions(packages: Sequence[str]) -> dict[str, str]:
    """Versions of R and of each package, or a note when unavailable."""
    if not packages:
        return {}
    if shutil.which("Rscript") is None:
        return {"R": "not found"}
    code = (
        'cat("R", paste(R.version$major, R.version$minor, sep = "."), "\\n");'
        f"for (p in c({', '.join(repr(p) for p in packages)})) "
        'cat(p, tryCatch(as.character(packageVersion(p)), error = function(e) "missing"), "\\n")'
    )
    completed = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, check=False)
    pairs = (line.split() for line in completed.stdout.splitlines() if line.strip())
    return {name: version for name, version in pairs}


# ----------------------------------------------------------------------
# Running designs
# ----------------------------------------------------------------------
def result_rows(world: SimulatedPanel, rep: int, estimator: str, fit: Estimate) -> list[dict]:
    """One record per coefficient.

    With unit slopes, the N slopes on ``x1`` give two coefficients:
    ``x1_mean``, their average, with SE ``sqrt(a'Va)`` for ``a = 1/N``; and
    ``x1_unit``, one record per unit under one name, so the report pools
    their coverage.
    """
    names = list(world.covariate_names)
    truth, beta_hat, se = world.beta, fit.beta_hat, fit.se
    if world.dgp.unit_slope_sd:
        n, k = world.dgp.n, truth.size
        a = np.r_[np.full(n, 1 / n), np.zeros(k - n)]
        names = ["x1_mean", *["x1_unit"] * n, *names[n:]]
        truth = np.r_[a @ truth, truth]
        if beta_hat is not None:
            beta_hat = np.r_[a @ beta_hat[:k], beta_hat]
        if se is not None:
            se = np.r_[np.sqrt(a @ fit.cov[:k, :k] @ a), se]
    rows = []
    for j, name in enumerate(names):
        rows.append(
            {
                "design": world.dgp.name,
                "rep": rep,
                "seed": world.seed,
                "estimator": estimator,
                "coef": name,
                "beta_true": float(truth[j]),
                "beta_hat": None if beta_hat is None else float(beta_hat[j]),
                "se": None if se is None else float(se[j]),
                "converged": fit.converged and fit.beta_hat is not None,
                "n_iter": fit.n_iter,
                "seconds": fit.seconds,
                "message": fit.message,
            }
        )
    return rows


def run_design(
    design: Design,
    reps: int,
    seed: int,
    estimators: Sequence[str],
    tol: float,
    max_iter: int,
) -> list[dict]:
    """Simulate one design and fit every estimator that applies; return the records."""
    worlds = [design.dgp.simulate(seed + rep) for rep in range(reps)]
    names = [name for name in estimators if applies(name, design.dgp)]
    base = []
    if "linear_ife" in names or set(names) & set(COV_VARIANTS):
        base = [fit_linear_ife(world, "linear_ife", tol, max_iter) for world in worlds]
    rows: list[dict] = []
    for name in names:
        if name == "linear_ife":
            fits = [estimate for estimate, _ in base]
        elif name in COV_VARIANTS:
            fits = [cov_variant(fit, name) for fit in base]
        elif name == "nuclear_norm":
            fits = [fit_nuclear(world, tol, max_iter) for world in worlds]
        elif name in PYTHON_ESTIMATORS:
            fits = [fit_linear_ife(world, name, tol, max_iter)[0] for world in worlds]
        else:
            fits = fit_r(name, worlds, tol, max_iter)
        for rep, (world, fit) in enumerate(zip(worlds, fits, strict=True)):
            rows.extend(result_rows(world, rep, name, fit))
    return rows


def fit_groups(estimators: Sequence[str]) -> list[list[str]]:
    """Estimators that run as one task: ``linear_ife`` with its covariance variants, the rest alone.

    The slow ones come first, so they start first: the jackknife refits
    four half panels, and R pays its startup per task.
    """
    shared = [name for name in estimators if name == "linear_ife" or name in COV_VARIANTS]
    groups = [[name] for name in estimators if name not in shared]
    groups.sort(key=lambda group: (group[0] != "linear_ife_jk", group[0] not in R_ESTIMATORS))
    return groups + [shared] if shared else groups


def run_tasks(tasks: Sequence[tuple[str, Callable, tuple]], jobs: int) -> list[Any]:
    """Run ``(label, function, args)`` tasks on ``jobs`` processes; results in task order.

    Fits that hit ``max_iter`` warn; the warnings are silenced here because
    the report counts them.
    """
    started = time.perf_counter()
    outputs: list[Any] = [None] * len(tasks)

    def done(index: int) -> None:
        print(f"{time.perf_counter() - started:6.1f}s  {tasks[index][0]}", flush=True)

    if jobs <= 1:
        for index, (_, function, args) in enumerate(tasks):
            outputs[index] = _quiet(function, args)
            done(index)
        return outputs
    # One BLAS thread per process: the matrices are small, and cores are shared.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_quiet, function, args): index
            for index, (_, function, args) in enumerate(tasks)
        }
        for future in as_completed(futures):
            index = futures[future]
            outputs[index] = future.result()
            done(index)
    return outputs


def _quiet(function: Callable, args: tuple) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args)


def design_table(designs: Sequence[Design]) -> pd.DataFrame:
    """Return the settings of each design, one row per design.

    ``t`` and ``k`` are what the estimators see: a lagged outcome drops the
    first period and adds the regressor ``ylag``.
    """
    records = []
    for design in designs:
        dgp = design.dgp
        lagged = int(dgp.lag_y != 0)
        effects = []
        if dgp.additive_unit_fe:
            effects.append("unit")
        if dgp.additive_time_fe:
            effects.append("time")
        records.append(
            {
                "design": design.name,
                "n": dgp.n,
                "t": dgp.t - lagged,
                "r": dgp.r,
                "k": len(dgp.beta) + lagged + (dgp.n - 1 if dgp.unit_slope_sd else 0),
                "x_loading": dgp.x_loading,
                "x_unit_loading": dgp.x_unit_loading,
                "x_time_loading": dgp.x_time_loading,
                "sigma": dgp.sigma,
                "hetero_unit": dgp.hetero_unit,
                "hetero_time": dgp.hetero_time,
                "ar1": dgp.ar1,
                "cell_hetero": dgp.cell_hetero,
                "lag_y": dgp.lag_y,
                "missing_on_shock": dgp.missing_on_shock,
                "factor_strength": dgp.factor_strength or 0.0,
                "fit_r": dgp.fit_r or 0,
                "unit_slope_sd": dgp.unit_slope_sd,
                "missing_rate": dgp.missing_rate,
                "effects": "+".join(effects) or "none",
                "note": design.note,
            }
        )
    return pd.DataFrame.from_records(records)


def run(
    designs: Sequence[Design],
    *,
    reps: int,
    seed: int,
    estimators: Sequence[str],
    out: Path = DEFAULT_OUT,
    tol: float = 1e-8,
    max_iter: int = 200,
    extras_reps: int = 0,
    jobs: int = 1,
) -> pd.DataFrame:
    """Run every design and the extra studies, then write the report to ``out``.

    Returns
    -------
    pandas.DataFrame
        The results table, one row per design, replication, estimator, and
        coefficient.
    """
    unknown = [name for name in estimators if name not in ESTIMATORS]
    if unknown:
        raise ValueError(f"Unknown estimators: {', '.join(unknown)}")
    if reps < 2:
        raise ValueError("reps must be >= 2")

    started = time.perf_counter()
    tasks = [
        (f"{design.name} {group[0]}", run_design, (design, reps, seed, group, tol, max_iter))
        for group in fit_groups(estimators)
        for design in designs
    ]
    n_fits = len(tasks)
    if extras_reps:
        tasks += [
            (f"{study.__name__} {name}", study, (name, extras_reps, seed, max_iter))
            for _, study, names in STUDIES
            for name in names
        ]
    outputs = run_tasks(tasks, jobs)

    rows = [row for output in outputs[:n_fits] for row in output]
    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    extra, position = [], n_fits
    if extras_reps:
        for title, _, names in STUDIES:
            table = pd.DataFrame(outputs[position : position + len(names)])
            extra.append((f"{title} ({extras_reps} draws)", table))
            position += len(names)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reps": reps,
        "seed": seed,
        "estimators": list(estimators),
        "tol": tol,
        "max_iter": max_iter,
        "jobs": jobs,
        "seconds": time.perf_counter() - started,
        "versions": {
            "python": platform.python_version(),
            "pyife": pyife.__version__,
            "numpy": np.__version__,
            **r_versions(
                sorted({R_ESTIMATORS[name] for name in estimators if name in R_ESTIMATORS})
            ),
        },
    }
    write_report(results, design_table(designs), meta, out, extra)
    return results


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--suite", choices=sorted(SUITES), help="Named group of designs")
    choice.add_argument("--design", nargs="+", choices=sorted(DESIGNS), help="Designs to run")
    choice.add_argument("--list", action="store_true", help="List designs and suites, then exit")
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--estimators",
        default=",".join(DEFAULT_ESTIMATORS),
        help=(
            f"Comma-separated subset of {', '.join(ESTIMATORS)}. "
            f"Default: all but {', '.join(OPT_IN)}"
        ),
    )
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument(
        "--extras-reps", type=int, default=20, help="Draws per extra study; 0 skips them"
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Report path")
    return parser.parse_args(argv)


def print_designs() -> None:
    """Print the design registry and the suites."""
    table = design_table(list(DESIGNS.values()))
    print(table.to_string(index=False))
    print()
    for name, members in SUITES.items():
        print(f"{name}: {', '.join(members)}")


def main(argv: list[str] | None = None) -> None:
    """Run the designs named on the command line."""
    args = parse_args(argv)
    if args.list:
        print_designs()
        return
    names = args.design or SUITES[args.suite or "standard"]
    estimators = [name.strip() for name in args.estimators.split(",") if name.strip()]
    unknown = [name for name in estimators if name not in ESTIMATORS]
    if unknown:
        raise SystemExit(
            f"Unknown estimators: {', '.join(unknown)}. Choose from {', '.join(ESTIMATORS)}."
        )
    run(
        [DESIGNS[name] for name in names],
        reps=args.reps,
        seed=args.seed,
        estimators=estimators,
        out=args.out,
        tol=args.tol,
        max_iter=args.max_iter,
        extras_reps=args.extras_reps,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
