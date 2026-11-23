"""Simulate linear interactive fixed effects panels and fit every estimator.

Each replication writes one row per coefficient. ``seconds`` is fit time only.
A missing solver or a missing R package is recorded on the row and the run
continues. Graphs are written by ``report.py`` from the results table.

Examples
--------
uv run python benchmarks/benchmark.py --reps 20
uv run python benchmarks/benchmark.py --n 50 --t 50 --r 2 --beta 1 3 --reps 100
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from dgp import LinearIFEDGP, SimulatedPanel
from report import write_report

from pyife.estimators import LinearIFE

Z95 = 1.96
R_SCRIPT = Path(__file__).resolve().parent / "r" / "fit_linear_ife.R"
RESULT_COLUMNS = [
    "design",
    "rep",
    "seed",
    "n",
    "t",
    "r",
    "x_loading",
    "sigma",
    "missing_rate",
    "additive_unit_fe",
    "additive_time_fe",
    "force",
    "estimator",
    "coef",
    "beta_true",
    "beta_hat",
    "se",
    "covered",
    "converged",
    "n_iter",
    "seconds",
    "message",
]


@dataclass
class Estimate:
    """Slope estimate aligned with the design's covariate order."""

    beta_hat: np.ndarray | None
    se: np.ndarray | None
    converged: bool
    n_iter: float | None
    seconds: float | None
    message: str = ""


def clean_message(text: str, limit: int = 300) -> str:
    """Collapse whitespace and truncate an error message for the results table."""
    return " ".join(text.split())[:limit]


def fit_ols(world: SimulatedPanel, tol: float, max_iter: int) -> Estimate:
    """Ordinary least squares with an intercept. Only the slopes are returned."""
    del tol, max_iter
    y = world.panel.y
    slopes = world.panel.X
    design = np.column_stack([np.ones(y.shape[0]), slopes])
    started = time.perf_counter()
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    degrees = y.shape[0] - design.shape[1]
    if degrees <= 0:
        return Estimate(None, None, False, None, None, "OLS has no residual degrees of freedom")
    sigma2 = float(residual @ residual) / degrees
    try:
        covariance = sigma2 * np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError as exc:
        return Estimate(None, None, False, None, None, clean_message(str(exc)))
    se = np.sqrt(np.diag(covariance))
    return Estimate(
        beta_hat=beta[1:],
        se=se[1:],
        converged=True,
        n_iter=1,
        seconds=time.perf_counter() - started,
    )


def fit_linear_ife(world: SimulatedPanel, tol: float, max_iter: int) -> Estimate:
    """Fit ``LinearIFE(method="ls")`` with the draw's rank and additive effects."""
    estimator = LinearIFE(
        n_factors=world.dgp.r,
        method="ls",
        additive_unit_fe=world.dgp.additive_unit_fe,
        additive_time_fe=world.dgp.additive_time_fe,
        tol=tol,
        max_iter=max_iter,
    )
    started = time.perf_counter()
    try:
        result = estimator.fit(world.panel)
    except NotImplementedError as exc:
        return Estimate(None, None, False, None, None, clean_message(str(exc)))
    seconds = time.perf_counter() - started
    params = np.asarray(result.params, dtype=float)
    if params.shape != world.beta.shape:
        return Estimate(
            None, None, False, None, seconds, "LinearIFE returned the wrong number of coefficients"
        )
    se = None
    if result.cov_params is not None:
        se = np.sqrt(np.diag(result.cov_params))
    n_iter = result.fit_meta.get("n_iter")
    converged = bool(result.fit_meta.get("converged", True))
    return Estimate(
        beta_hat=params,
        se=None if se is None else np.asarray(se, dtype=float),
        converged=converged,
        n_iter=None if n_iter is None else float(n_iter),
        seconds=seconds,
    )


def r_error_message(stderr: str) -> str:
    """Last meaningful line of an Rscript error."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    lines = [line for line in lines if line != "Execution halted"]
    if not lines:
        return "Rscript failed"
    return clean_message(lines[-1])


def fit_r(package: str, world: SimulatedPanel, tol: float, max_iter: int) -> Estimate:
    """Call one R estimator on this draw. ``seconds`` comes from the R process."""
    names = list(world.covariate_names)
    frame = world.panel.frame
    with tempfile.TemporaryDirectory() as directory:
        csv_path = Path(directory) / "panel.csv"
        frame.to_csv(csv_path, index=False)
        command = [
            "Rscript",
            str(R_SCRIPT),
            "--package",
            package,
            "--data",
            str(csv_path),
            "--unit",
            world.panel.spec.unit,
            "--time",
            world.panel.spec.time,
            "--outcome",
            world.panel.spec.outcome,
            "--covariates",
            ",".join(names),
            "--r",
            str(world.dgp.r),
            "--force",
            world.force(),
            "--balanced",
            "true" if world.panel.is_balanced else "false",
            "--tol",
            str(tol),
            "--max-iter",
            str(max_iter),
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
        except FileNotFoundError:
            return Estimate(None, None, False, None, None, "Rscript not found")
        except subprocess.TimeoutExpired:
            return Estimate(None, None, False, None, None, f"{package} timed out")
    if completed.returncode != 0:
        return Estimate(None, None, False, None, None, r_error_message(completed.stderr))
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return Estimate(None, None, False, None, None, clean_message(str(exc)))

    beta_hat = np.asarray(payload["beta_hat"], dtype=float)
    raw_se = payload.get("se")
    se = None
    if raw_se is not None and not any(value is None for value in raw_se):
        se = np.asarray(raw_se, dtype=float)
    if beta_hat.shape != world.beta.shape:
        message = f"{package} returned the wrong number of coefficients"
        return Estimate(None, None, False, None, None, message)
    return Estimate(
        beta_hat=beta_hat,
        se=se,
        converged=bool(payload.get("converged", False)),
        n_iter=None if payload.get("n_iter") is None else float(payload["n_iter"]),
        seconds=None if payload.get("seconds") is None else float(payload["seconds"]),
    )


ESTIMATORS = {
    "ols": fit_ols,
    "linear_ife": fit_linear_ife,
    "xtife": lambda world, tol, max_iter: fit_r("xtife", world, tol, max_iter),
    "fect": lambda world, tol, max_iter: fit_r("fect", world, tol, max_iter),
}


def result_rows(world: SimulatedPanel, rep: int, estimator: str, estimate: Estimate) -> list[dict]:
    """Expand one fit into one record per coefficient."""
    design = world.dgp
    rows = []
    for j, name in enumerate(world.covariate_names):
        beta_true = float(world.beta[j])
        beta_hat = None if estimate.beta_hat is None else float(estimate.beta_hat[j])
        se = None
        if estimate.se is not None and np.isfinite(estimate.se[j]):
            se = float(estimate.se[j])
        covered = None
        if beta_hat is not None and se is not None and se > 0:
            covered = int(abs(beta_hat - beta_true) <= Z95 * se)
        rows.append(
            {
                "design": design.name,
                "rep": rep,
                "seed": world.seed,
                "n": design.n,
                "t": design.t,
                "r": design.r,
                "x_loading": design.x_loading,
                "sigma": design.sigma,
                "missing_rate": design.missing_rate,
                "additive_unit_fe": design.additive_unit_fe,
                "additive_time_fe": design.additive_time_fe,
                "force": world.force(),
                "estimator": estimator,
                "coef": name,
                "beta_true": beta_true,
                "beta_hat": beta_hat,
                "se": se,
                "covered": covered,
                "converged": estimate.converged and beta_hat is not None,
                "n_iter": estimate.n_iter,
                "seconds": estimate.seconds,
                "message": estimate.message,
            }
        )
    return rows


def run(
    dgp: LinearIFEDGP,
    *,
    reps: int,
    seed: int,
    estimators: list[str],
    out: Path,
    tol: float = 1e-8,
    max_iter: int = 1000,
    make_report: bool = True,
) -> pd.DataFrame:
    """Simulate ``reps`` worlds, fit each estimator, and write the results table."""
    unknown = [name for name in estimators if name not in ESTIMATORS]
    if unknown:
        raise ValueError(f"Unknown estimators: {', '.join(unknown)}")
    if reps < 1:
        raise ValueError("reps must be >= 1")

    rows: list[dict] = []
    for rep in range(reps):
        world = dgp.simulate(seed + rep)
        print(f"rep {rep + 1}/{reps}", flush=True)
        for name in estimators:
            estimate = ESTIMATORS[name](world, tol, max_iter)
            rows.extend(result_rows(world, rep, name, estimate))

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"wrote {out}")
    if make_report:
        write_report(out)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--t", type=int, default=30)
    parser.add_argument("--r", type=int, default=1)
    parser.add_argument("--beta", type=float, nargs="+", default=[1.0])
    parser.add_argument("--x-loading", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument(
        "--missing-rate",
        type=float,
        default=0.0,
        help="Share of cells dropped at random. Every unit and time keeps one cell.",
    )
    parser.add_argument(
        "--additive-unit-fe",
        action="store_true",
        help="Include alpha_i beside the interactive factors. With --r 0 and "
        "--additive-time-fe this is two-way fixed effects.",
    )
    parser.add_argument(
        "--additive-time-fe",
        action="store_true",
        help="Include gamma_t beside the interactive factors.",
    )
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--estimators",
        default="ols,linear_ife,xtife,fect",
        help="Comma-separated subset of ols, linear_ife, xtife, fect",
    )
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/output/linear_ife.csv"))
    parser.add_argument("--no-report", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one design from the command line."""
    args = parse_args(argv)
    dgp = LinearIFEDGP(
        name="linear_ife",
        n=args.n,
        t=args.t,
        r=args.r,
        beta=tuple(args.beta),
        x_loading=args.x_loading,
        sigma=args.sigma,
        additive_unit_fe=args.additive_unit_fe,
        additive_time_fe=args.additive_time_fe,
        missing_rate=args.missing_rate,
    )
    estimators = [name.strip() for name in args.estimators.split(",") if name.strip()]
    run(
        dgp,
        reps=args.reps,
        seed=args.seed,
        estimators=estimators,
        out=args.out,
        tol=args.tol,
        max_iter=args.max_iter,
        make_report=not args.no_report,
    )


if __name__ == "__main__":
    main()
