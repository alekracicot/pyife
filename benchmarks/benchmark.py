"""Run the linear IFE Monte Carlo and write a report.

Each design in ``designs.py`` is simulated ``--reps`` times. Every estimator
fits the same draws. One run writes one folder:

    results.csv   one row per design, replication, estimator, and coefficient
    designs.csv   the settings of each design
    run.json      reps, seed, estimators, tolerances, and package versions

``report.py`` then adds ``summary.csv``, ``agreement.csv``, ``report.md``,
and ``overview.png`` to the same folder.

Examples
--------
uv run python benchmarks/benchmark.py --list
uv run python benchmarks/benchmark.py --suite smoke --reps 20
uv run python benchmarks/benchmark.py --suite core --reps 100
uv run python benchmarks/benchmark.py --design miss20_unit twoway_fe --reps 200
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from designs import DESIGNS, SUITES, Design
from dgp import SimulatedPanel
from report import write_report

import pyife
from pyife import LinearIFE

R_SCRIPT = Path(__file__).resolve().parent / "r" / "fit_linear_ife.R"
R_PACKAGES = ("xtife", "fect")
ESTIMATORS = ("linear_ife", *R_PACKAGES)
DEFAULT_OUT = Path(__file__).resolve().parent / "output"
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
    """One estimator's fit of one draw, in the design's covariate order."""

    beta_hat: np.ndarray | None
    se: np.ndarray | None = None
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
def fit_linear_ife(world: SimulatedPanel, tol: float, max_iter: int) -> Estimate:
    """``LinearIFE(method="ls")`` with the draw's rank and additive effects."""
    estimator = LinearIFE(
        n_factors=world.dgp.r,
        additive_unit_fe=world.dgp.additive_unit_fe,
        additive_time_fe=world.dgp.additive_time_fe,
        tol=tol,
        max_iter=max_iter,
    )
    started = time.perf_counter()
    try:
        result = estimator.fit(world.panel)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return _failure(str(exc))
    seconds = time.perf_counter() - started
    se = None if result.cov_params is None else np.sqrt(np.diag(result.cov_params))
    return Estimate(
        beta_hat=np.asarray(result.params, dtype=float),
        se=se,
        converged=bool(result.fit_meta["converged"]),
        n_iter=float(result.fit_meta["n_iter"]),
        seconds=seconds,
    )


PYTHON_ESTIMATORS: dict[str, Callable[[SimulatedPanel, float, int], Estimate]] = {
    "linear_ife": fit_linear_ife,
}


# ----------------------------------------------------------------------
# R estimators: every draw of a design in one Rscript call
# ----------------------------------------------------------------------
def fit_r(
    package: str, worlds: Sequence[SimulatedPanel], tol: float, max_iter: int
) -> list[Estimate]:
    """Fit all draws of one design with one R package."""
    if shutil.which("Rscript") is None:
        return [_failure("Rscript not found")] * len(worlds)
    first = worlds[0]
    spec = first.panel.spec
    names = list(first.covariate_names)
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
            "--package", package,
            "--data", str(data_path),
            "--out", str(out_path),
            "--unit", spec.unit,
            "--time", spec.time,
            "--outcome", spec.outcome,
            "--covariates", ",".join(names),
            "--r", str(first.dgp.r),
            "--force", first.force(),
            "--tol", str(tol),
            "--max-iter", str(max_iter),
        ]  # fmt: skip
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not out_path.exists():
            lines = [line for line in completed.stderr.splitlines() if line.strip()]
            return [_failure(lines[-1] if lines else f"{package} failed")] * len(worlds)
        fits = pd.read_csv(out_path, dtype={"message": str})
    fits["message"] = fits["message"].fillna("")

    estimates = []
    for rep in range(len(worlds)):
        rows = fits[fits["rep"] == rep].set_index("coef").reindex(names)
        message = str(rows["message"].iloc[0]) if rows["message"].notna().all() else ""
        beta_hat = rows["beta_hat"].to_numpy(dtype=float)
        if not np.isfinite(beta_hat).all():
            estimates.append(_failure(message or f"{package} returned no coefficients"))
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
    """One record per coefficient."""
    rows = []
    for j, name in enumerate(world.covariate_names):
        rows.append(
            {
                "design": world.dgp.name,
                "rep": rep,
                "seed": world.seed,
                "estimator": estimator,
                "coef": name,
                "beta_true": float(world.beta[j]),
                "beta_hat": None if fit.beta_hat is None else float(fit.beta_hat[j]),
                "se": None if fit.se is None else float(fit.se[j]),
                "converged": fit.converged and fit.beta_hat is not None,
                "n_iter": fit.n_iter,
                "seconds": fit.seconds,
                "message": fit.message,
            }
        )
    return rows


def run_design(
    design: Design,
    *,
    reps: int,
    seed: int,
    estimators: Sequence[str],
    tol: float,
    max_iter: int,
) -> tuple[list[dict], dict[str, float]]:
    """Simulate one design and fit every estimator.

    Returns
    -------
    rows : list of dict
        Result records.
    elapsed : dict
        Wall-clock seconds per estimator, for the progress line.
    """
    worlds = [design.dgp.simulate(seed + rep) for rep in range(reps)]
    rows: list[dict] = []
    elapsed: dict[str, float] = {}
    for name in estimators:
        started = time.perf_counter()
        if name in PYTHON_ESTIMATORS:
            fits = [PYTHON_ESTIMATORS[name](world, tol, max_iter) for world in worlds]
        else:
            fits = fit_r(name, worlds, tol, max_iter)
        elapsed[name] = time.perf_counter() - started
        for rep, (world, fit) in enumerate(zip(worlds, fits, strict=True)):
            rows.extend(result_rows(world, rep, name, fit))
    return rows, elapsed


def design_table(designs: Sequence[Design]) -> pd.DataFrame:
    """Return the settings of each design, one row per design."""
    records = []
    for design in designs:
        dgp = design.dgp
        effects = []
        if dgp.additive_unit_fe:
            effects.append("unit")
        if dgp.additive_time_fe:
            effects.append("time")
        records.append(
            {
                "design": design.name,
                "n": dgp.n,
                "t": dgp.t,
                "r": dgp.r,
                "k": len(dgp.beta),
                "x_loading": dgp.x_loading,
                "sigma": dgp.sigma,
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
    out: Path,
    tol: float = 1e-8,
    max_iter: int = 1000,
    make_report: bool = True,
) -> pd.DataFrame:
    """Run every design, write the run folder, and optionally the report.

    Returns
    -------
    pandas.DataFrame
        The results table.
    """
    unknown = [name for name in estimators if name not in ESTIMATORS]
    if unknown:
        raise ValueError(f"Unknown estimators: {', '.join(unknown)}")
    if reps < 2:
        raise ValueError("reps must be >= 2")

    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    width = max(len(design.name) for design in designs)
    for index, design in enumerate(designs, start=1):
        design_rows, elapsed = run_design(
            design, reps=reps, seed=seed, estimators=estimators, tol=tol, max_iter=max_iter
        )
        rows.extend(design_rows)
        timing = "  ".join(f"{name} {seconds:5.1f}s" for name, seconds in elapsed.items())
        print(f"[{index:>2}/{len(designs)}] {design.name:<{width}}  {timing}", flush=True)

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    results.to_csv(out / "results.csv", index=False)
    design_table(designs).to_csv(out / "designs.csv", index=False)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reps": reps,
        "seed": seed,
        "estimators": list(estimators),
        "tol": tol,
        "max_iter": max_iter,
        "versions": {
            "python": platform.python_version(),
            "pyife": pyife.__version__,
            "numpy": np.__version__,
            **r_versions([name for name in estimators if name in R_PACKAGES]),
        },
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nwrote {out}")
    if make_report:
        write_report(out)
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
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--estimators",
        default=",".join(ESTIMATORS),
        help=f"Comma-separated subset of {', '.join(ESTIMATORS)}",
    )
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument(
        "--out", type=Path, help="Run folder. Default: benchmarks/output/<suite or 'custom'>"
    )
    parser.add_argument("--no-report", action="store_true")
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
    if args.design:
        names, label = args.design, "custom"
    else:
        label = args.suite or "core"
        names = SUITES[label]
    estimators = [name.strip() for name in args.estimators.split(",") if name.strip()]
    run(
        [DESIGNS[name] for name in names],
        reps=args.reps,
        seed=args.seed,
        estimators=estimators,
        out=args.out or DEFAULT_OUT / label,
        tol=args.tol,
        max_iter=args.max_iter,
        make_report=not args.no_report,
    )


if __name__ == "__main__":
    main()
