"""Time pyife, xtife, and fect on large panels where units enter and exit.

Each unit (say, an airline route) is active only between its own start and
end period, with a few random gaps besides, so about 40% of the grid is
empty. The model has two factors and unit and time effects. Every estimator
fits the same draws; the table gives the median fit time, pyife's peak
memory, and the largest gap in β̂ from pyife's.

Examples
--------
uv run python benchmarks/scale.py                          # 2,500 units, T = 52
uv run python benchmarks/scale.py --t 52 150 300 --reps 3
uv run python benchmarks/scale.py --estimators pyife,fect  # skip slow xtife
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from report import markdown_table

from pyife import LinearIFE, PanelData

R_SCRIPT = Path(__file__).resolve().parent / "r" / "fit_linear_ife.R"
N_FACTORS = 2


def simulate(n: int, t: int, seed: int) -> pd.DataFrame:
    """Long panel ``Y = X + α_i + γ_t + λ_i'f_t + ε`` with entry, exit, and 5% gaps."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n, N_FACTORS)) @ rng.normal(size=(t, N_FACTORS)).T
    alpha, gamma = rng.normal(size=(n, 1)), rng.normal(size=(1, t))
    x = 1.0 + common + 0.5 * alpha + rng.normal(size=(n, t))
    y = x + alpha + gamma + common + rng.normal(size=(n, t))
    start = rng.integers(0, int(0.4 * t), n)
    length = rng.integers(int(0.3 * t), t + 1, n)
    periods = np.arange(t)
    active = (periods >= start[:, None]) & (periods < (start + length)[:, None])
    active &= rng.random((n, t)) > 0.05
    units, times = np.nonzero(active)
    return pd.DataFrame({"i": units, "t": times, "y": y[units, times], "x": x[units, times]})


def fit_pyife(frame: pd.DataFrame) -> dict:
    """Fit with the defaults (two starts, nonrobust SE); time it and track peak memory."""
    panel = PanelData.from_long(frame, unit="i", time="t", outcome="y", covariates=["x"])
    model = LinearIFE(N_FACTORS, additive_unit_fe=True, additive_time_fe=True)
    tracemalloc.start()
    started = time.perf_counter()
    fit = model.fit(panel)
    seconds = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return {"beta": fit.params.iloc[0], "seconds": seconds, "peak_mb": peak}


def fit_r(name: str, frames: list[pd.DataFrame]) -> list[dict]:
    """Fit every draw with R estimator ``name`` in one Rscript call."""
    failed = [{"beta": np.nan, "seconds": np.nan}] * len(frames)
    if shutil.which("Rscript") is None:
        return failed
    with tempfile.TemporaryDirectory() as directory:
        data, out = Path(directory) / "panels.csv", Path(directory) / "fits.csv"
        stacked = pd.concat([frame.assign(rep=rep) for rep, frame in enumerate(frames)])
        stacked.to_csv(data, index=False)
        command = [
            "Rscript", str(R_SCRIPT), "--estimator", name, "--data", str(data),
            "--out", str(out), "--unit", "i", "--time", "t", "--outcome", "y",
            "--covariates", "x", "--r", str(N_FACTORS), "--force", "two-way",
            "--tol", "1e-8", "--max-iter", "1000",
        ]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if not out.exists():
            lines = [line for line in done.stderr.splitlines() if line.strip()]
            print(f"{name} failed: {lines[-1] if lines else 'no output'}")
            return failed
        fits = pd.read_csv(out)
    return [{"beta": row["beta_hat"], "seconds": row["seconds"]} for row in fits.to_dict("records")]


def main(argv: list[str] | None = None) -> None:
    """Time every estimator on each panel shape and print one table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=2500, help="Units")
    parser.add_argument("--t", type=int, nargs="+", default=[52], help="Periods, one run each")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--estimators", default="pyife,xtife,fect")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    estimators = args.estimators.split(",")

    rows = []
    for t in args.t:
        frames = [simulate(args.n, t, seed) for seed in range(args.reps)]
        ours = [fit_pyife(frame) for frame in frames]
        betas = np.array([fit["beta"] for fit in ours])
        for name in estimators:
            fits = ours if name == "pyife" else fit_r(name, frames)
            seconds = np.nanmedian([fit["seconds"] for fit in fits])
            gap = np.abs(np.array([fit["beta"] for fit in fits]) - betas)
            peak, agreement = "–", "–"
            if name == "pyife":
                peak = f"{max(fit['peak_mb'] for fit in ours):.0f}"
            elif np.isfinite(gap).any():
                agreement = f"{np.nanmax(gap):.1e}"
            rows.append(
                {
                    "N × T": f"{args.n} × {t}",
                    "missing": f"{1 - len(frames[0]) / (args.n * t):.0%}",
                    "estimator": name,
                    "median s": f"{seconds:.2f}",
                    "peak MB": peak,
                    "Δβ̂ vs pyife": agreement,
                }
            )
            print(rows[-1], flush=True)
    print("\n" + markdown_table(pd.DataFrame(rows), text_columns=("N × T", "estimator")))


if __name__ == "__main__":
    main()
