"""Summarize a linear IFE benchmark table and write the graphs.

The table is the output of ``benchmark.py``. This script does not resimulate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "ols": "#4C78A8",
    "linear_ife": "#F58518",
    "xtife": "#54A24B",
    "fect": "#E45756",
}
FALLBACK_COLORS = ["#B279A2", "#72B7B2", "#FF9DA6", "#9D755D"]


def estimator_colors(names: list[str]) -> list[str]:
    """Return a fixed color per known estimator and fallback colors for the rest."""
    colors = []
    extra = 0
    for name in names:
        if name in COLORS:
            colors.append(COLORS[name])
        else:
            colors.append(FALLBACK_COLORS[extra % len(FALLBACK_COLORS)])
            extra += 1
    return colors


def load_results(path: Path) -> pd.DataFrame:
    """Read a results table and add the ``error`` and ``ok`` columns."""
    results = pd.read_csv(path)
    results["beta_hat"] = pd.to_numeric(results["beta_hat"], errors="coerce")
    results["beta_true"] = pd.to_numeric(results["beta_true"], errors="coerce")
    results["se"] = pd.to_numeric(results["se"], errors="coerce")
    results["seconds"] = pd.to_numeric(results["seconds"], errors="coerce")
    results["n_iter"] = pd.to_numeric(results["n_iter"], errors="coerce")
    results["covered"] = pd.to_numeric(results["covered"], errors="coerce")
    results["error"] = results["beta_hat"] - results["beta_true"]
    converged = results["converged"].astype(str).str.lower().isin(["true", "1"])
    results["ok"] = converged & results["beta_hat"].notna()
    return results


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Bias, RMSE, SE calibration, coverage, and fit time by estimator and coefficient."""
    rows = []
    group_keys = ["design", "n", "t", "r", "missing_rate", "estimator", "coef"]
    for keys, group in results.groupby(group_keys, sort=False):
        key = dict(zip(group_keys, keys, strict=True))
        ok = group[group["ok"]]
        reps = int(group["rep"].nunique())
        n_ok = int(ok["rep"].nunique())
        error = ok["error"].to_numpy(dtype=float)
        se = ok["se"].to_numpy(dtype=float)
        finite_se = se[np.isfinite(se)]
        covered = ok["covered"].to_numpy(dtype=float)
        finite_covered = covered[np.isfinite(covered)]
        rows.append(
            {
                "design": key["design"],
                "n": key["n"],
                "t": key["t"],
                "r": key["r"],
                "missing_rate": key["missing_rate"],
                "estimator": key["estimator"],
                "coef": key["coef"],
                "reps": reps,
                "ok": n_ok,
                "fail_rate": 1.0 - n_ok / reps if reps else np.nan,
                "bias": float(np.mean(error)) if error.size else np.nan,
                "rmse": float(np.sqrt(np.mean(error**2))) if error.size else np.nan,
                "sd": float(np.std(error, ddof=1)) if error.size > 1 else np.nan,
                "mean_se": float(np.mean(finite_se)) if finite_se.size else np.nan,
                "coverage": float(np.mean(finite_covered)) if finite_covered.size else np.nan,
                "median_seconds": float(ok["seconds"].median()) if n_ok else np.nan,
                "mean_n_iter": float(ok["n_iter"].mean()) if n_ok else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _save(figure: plt.Figure, path: Path) -> None:
    """Write a figure and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_errors(results: pd.DataFrame, path: Path) -> None:
    """Box plot of ``beta_hat - beta`` per estimator, one panel per coefficient."""
    ok = results[results["ok"]]
    if ok.empty:
        print("skipped error graph: no successful fits")
        return
    coefficients = list(dict.fromkeys(ok["coef"]))
    figure, axes = plt.subplots(
        1, len(coefficients), figsize=(4.2 * len(coefficients), 4), squeeze=False
    )
    for axis, coef in zip(axes[0], coefficients, strict=True):
        subset = ok[ok["coef"] == coef]
        names = list(dict.fromkeys(subset["estimator"]))
        samples = [subset.loc[subset["estimator"] == name, "error"].to_numpy() for name in names]
        box = axis.boxplot(samples, patch_artist=True)
        axis.set_xticks(range(1, len(names) + 1))
        axis.set_xticklabels(names)
        for patch, color in zip(box["boxes"], estimator_colors(names), strict=True):
            patch.set_facecolor(color)
        axis.axhline(0.0, color="#333333", linewidth=0.8)
        axis.set_title(coef)
        axis.set_ylabel(r"$\hat\beta - \beta$")
    figure.suptitle("Sampling error")
    figure.tight_layout()
    _save(figure, path)


def plot_time(results: pd.DataFrame, path: Path) -> None:
    """Box plot of fit time per estimator."""
    ok = results[results["ok"] & results["seconds"].notna()]
    if ok.empty:
        print("skipped time graph: no fit times")
        return
    once = ok.drop_duplicates(["estimator", "rep"])
    names = list(dict.fromkeys(once["estimator"]))
    samples = [once.loc[once["estimator"] == name, "seconds"].to_numpy() for name in names]
    figure, axis = plt.subplots(figsize=(4.2 + 0.6 * len(names), 4))
    box = axis.boxplot(samples, patch_artist=True)
    axis.set_xticks(range(1, len(names) + 1))
    axis.set_xticklabels(names)
    for patch, color in zip(box["boxes"], estimator_colors(names), strict=True):
        patch.set_facecolor(color)
    axis.set_ylabel("Fit time (seconds)")
    axis.set_title("Point-estimate time")
    figure.tight_layout()
    _save(figure, path)


def plot_se(summary: pd.DataFrame, path: Path) -> None:
    """Bar chart of mean reported SE against the sampling SD."""
    usable = summary[summary["sd"].notna() & summary["mean_se"].notna()]
    if usable.empty:
        print("skipped SE graph: no reported standard errors")
        return
    coefficients = list(dict.fromkeys(usable["coef"]))
    names = list(dict.fromkeys(usable["estimator"]))
    figure, axes = plt.subplots(
        1, len(coefficients), figsize=(4.2 * len(coefficients), 4), squeeze=False
    )
    width = 0.35
    positions = np.arange(len(names))
    for axis, coef in zip(axes[0], coefficients, strict=True):
        subset = usable[usable["coef"] == coef].set_index("estimator")
        sd = [subset["sd"].get(name, np.nan) for name in names]
        mean_se = [subset["mean_se"].get(name, np.nan) for name in names]
        axis.bar(positions - width / 2, sd, width, label="empirical SD", color="#4C78A8")
        axis.bar(positions + width / 2, mean_se, width, label="mean reported SE", color="#F58518")
        axis.set_xticks(positions, names)
        axis.set_title(coef)
        axis.set_ylabel("Scale of $\\hat\\beta$")
    axes[0][-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.suptitle("Reported SE against sampling SD")
    figure.tight_layout()
    _save(figure, path)


def write_report(results_path: Path) -> Path:
    """Write the summary table and the graphs next to ``results_path``."""
    results = load_results(results_path)
    summary = summarize(results)
    summary_path = results_path.with_name(results_path.stem + "_summary.csv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    with pd.option_context(
        "display.max_columns",
        20,
        "display.width",
        140,
        "display.float_format",
        lambda value: f"{value:10.4g}",
    ):
        print(summary.to_string(index=False))
    print(f"wrote {summary_path}")
    stem = results_path.stem
    plot_errors(results, results_path.with_name(stem + "_error.png"))
    plot_time(results, results_path.with_name(stem + "_time.png"))
    plot_se(summary, results_path.with_name(stem + "_se.png"))
    return summary_path


def main(argv: list[str] | None = None) -> None:
    """Rebuild the summary and graphs for one results table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    write_report(args.results)


if __name__ == "__main__":
    main()
