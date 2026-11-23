"""Summarize a benchmark run folder and write a readable report.

Reads ``results.csv``, ``designs.csv``, and ``run.json`` from a run folder
written by ``benchmark.py``. Writes, in the same folder:

    summary.csv     bias, RMSE, SD, SE, coverage, failures, time, per design,
                    estimator, and coefficient
    agreement.csv   distance of each estimator's coefficient from the
                    reference estimator on the same draws
    report.md       the tables below, plus the figure
    overview.png    RMSE, coverage, SE/SD, and time across designs

The report flags a cell with ``*`` when it is outside Monte Carlo error: bias
more than two standard errors from zero, coverage outside the two-SE band
around 0.95, or SE/SD outside the two-SE band around 1.

Example
-------
uv run python benchmarks/report.py benchmarks/output/core
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

Z95 = 1.959964
REFERENCE = "xtife"
AGREEMENT_FLAG = 0.05  # flag differences above 5% of the reference's sampling SD

# Reference palette: the first three categorical slots, validated all-pairs.
# Marker shapes repeat the identity for print and CVD.
STYLE = {
    "linear_ife": ("#2a78d6", "o"),
    "xtife": ("#eb6834", "s"),
    "fect": ("#1baf7a", "^"),
}
FALLBACK_STYLE = ("#52514e", "x")
DISPLAY_ORDER = ("linear_ife", "xtife", "fect")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"


# ----------------------------------------------------------------------
# Loading and summarizing
# ----------------------------------------------------------------------
def display_order(estimators: list[str]) -> list[str]:
    """Estimators in reading order: pyife first, then R."""
    rank = {name: i for i, name in enumerate(DISPLAY_ORDER)}
    return sorted(estimators, key=lambda name: rank.get(name, len(rank)))


def load_run(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the results, the designs, and the run metadata."""
    results = pd.read_csv(folder / "results.csv", dtype={"message": str})
    results["message"] = results["message"].fillna("")
    results["converged"] = results["converged"].astype(str).str.lower().isin(["true", "1"])
    results["ok"] = results["converged"] & results["beta_hat"].notna()
    results["error"] = results["beta_hat"] - results["beta_true"]
    designs = pd.read_csv(folder / "designs.csv")
    meta = json.loads((folder / "run.json").read_text())
    return results, designs, meta


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, calibration, and speed per design, estimator, and coefficient."""
    records = []
    keys = ["design", "estimator", "coef"]
    for (design, estimator, coef), group in results.groupby(keys, sort=False):
        ok = group[group["ok"]]
        error = ok["error"].to_numpy(dtype=float)
        se = ok["se"].to_numpy(dtype=float)
        has_se = bool(np.isfinite(se).any())
        sd = float(np.std(error, ddof=1)) if error.size > 1 else np.nan
        covered = np.abs(error) <= Z95 * se
        records.append(
            {
                "design": design,
                "estimator": estimator,
                "coef": coef,
                "reps": len(group),
                "failed": int((~group["ok"]).sum()),
                "bias": float(np.mean(error)) if error.size else np.nan,
                "rmse": float(np.sqrt(np.mean(error**2))) if error.size else np.nan,
                "sd": sd,
                "mean_se": float(np.nanmean(se)) if has_se else np.nan,
                "se_over_sd": float(np.nanmean(se)) / sd if has_se and sd > 0 else np.nan,
                "coverage": float(np.mean(covered[np.isfinite(se)])) if has_se else np.nan,
                "median_ms": 1000 * float(ok["seconds"].median()) if len(ok) else np.nan,
                "mean_iter": float(ok["n_iter"].mean()) if len(ok) else np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def agreement(results: pd.DataFrame, reference: str = REFERENCE) -> pd.DataFrame:
    """Distance of each estimator from ``reference`` on the same draws.

    ``max_over_sd`` divides the largest absolute difference by the reference
    estimator's sampling SD, so it reads as a share of statistical noise.
    """
    ok = results[results["ok"]]
    base = ok[ok["estimator"] == reference][["design", "rep", "coef", "beta_hat"]]
    if base.empty:
        return pd.DataFrame(
            columns=["design", "estimator", "coef", "pairs", "median_abs", "max_abs", "max_over_sd"]
        )
    sd = base.groupby(["design", "coef"])["beta_hat"].std(ddof=1).rename("sd")
    others = ok[ok["estimator"] != reference]
    paired = others.merge(base, on=["design", "rep", "coef"], suffixes=("", "_ref"))
    paired["abs_diff"] = (paired["beta_hat"] - paired["beta_hat_ref"]).abs()
    table = (
        paired.groupby(["design", "estimator", "coef"], sort=False)["abs_diff"]
        .agg(pairs="size", median_abs="median", max_abs="max")
        .reset_index()
        .join(sd, on=["design", "coef"])
    )
    table["max_over_sd"] = table["max_abs"] / table["sd"]
    return table.drop(columns="sd")


# ----------------------------------------------------------------------
# Markdown tables
# ----------------------------------------------------------------------
def markdown_table(frame: pd.DataFrame, text_columns: tuple[str, ...] = ("design",)) -> str:
    """Render a frame as a padded Markdown table.

    ``text_columns`` are left-aligned; the rest are right-aligned numbers.
    Padding keeps the table readable as plain text in a terminal.
    """
    columns = list(frame.columns)
    cells = [columns] + frame.astype(str).values.tolist()
    widths = [max(3, *(len(row[j]) for row in cells)) for j in range(len(columns))]
    left = [name in text_columns for name in columns]

    def line(row: list[str]) -> str:
        padded = [
            cell.ljust(width) if is_left else cell.rjust(width)
            for cell, width, is_left in zip(row, widths, left, strict=True)
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [
        "-" * width if is_left else "-" * (width - 1) + ":"
        for width, is_left in zip(widths, left, strict=True)
    ]
    return "\n".join([line(cells[0]), "| " + " | ".join(rule) + " |", *map(line, cells[1:])])


def _row_labels(summary: pd.DataFrame, designs: pd.DataFrame) -> pd.Series:
    """``design`` alone, or ``design · coef`` for designs with several coefficients."""
    k = summary["design"].map(designs.set_index("design")["k"])
    return summary["design"].where(k == 1, summary["design"] + " · " + summary["coef"])


def _matrix(
    summary: pd.DataFrame,
    designs: pd.DataFrame,
    estimators: list[str],
    cell: Callable[[pd.Series], str],
) -> pd.DataFrame:
    """Design × estimator table of formatted cells."""
    frame = summary.assign(row=_row_labels(summary, designs), cell=summary.apply(cell, axis=1))
    order = list(dict.fromkeys(frame["row"]))
    present = [name for name in estimators if name in set(frame["estimator"])]
    table = frame.pivot(index="row", columns="estimator", values="cell")
    table = table.reindex(index=order, columns=present).fillna("–")
    return table.rename_axis(index="design", columns=None).reset_index()


def _number(value: float, digits: int, signed: bool = False) -> str:
    """Fixed-point text, or an en dash for missing values."""
    if not np.isfinite(value):
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _milliseconds(value: float) -> str:
    """Fit time with one decimal; sub-0.1 ms times read ``<0.1``."""
    return "<0.1" if np.isfinite(value) and value < 0.1 else _number(value, 1)


def _flag(text: str, flagged: bool) -> str:
    """Append the Monte Carlo flag."""
    return f"{text}*" if flagged and text != "–" else f"{text} "


def _bias_cell(row: pd.Series) -> str:
    ok = row["reps"] - row["failed"]
    noise = row["sd"] / np.sqrt(ok) if ok > 1 else np.nan
    return _flag(_number(row["bias"], 4, signed=True), abs(row["bias"]) > 2 * noise)


def _coverage_cell(row: pd.Series) -> str:
    ok = row["reps"] - row["failed"]
    band = 2 * np.sqrt(0.95 * 0.05 / ok) if ok else np.nan
    return _flag(_number(row["coverage"], 3), abs(row["coverage"] - 0.95) > band)


def _se_ratio_cell(row: pd.Series) -> str:
    ok = row["reps"] - row["failed"]
    band = 2 / np.sqrt(2 * (ok - 1)) if ok > 1 else np.nan
    return _flag(_number(row["se_over_sd"], 2), abs(row["se_over_sd"] - 1) > band)


def _agreement_cell(row: pd.Series) -> str:
    value = row["max_over_sd"]
    text = "<0.001" if np.isfinite(value) and value < 0.001 else _number(value, 3)
    return _flag(text, value > AGREEMENT_FLAG)


def build_report(
    summary: pd.DataFrame, agree: pd.DataFrame, designs: pd.DataFrame, meta: dict
) -> list[tuple[str, str]]:
    """Report sections as ``(title, body)`` pairs, in reading order."""
    estimators = display_order(meta["estimators"])
    with_se = summary[summary["mean_se"].notna()]
    versions = ", ".join(f"{name} {version}" for name, version in meta["versions"].items())
    sections = [
        (
            "Run",
            f"- {meta['reps']} replications per design, seed {meta['seed']}, "
            f"tol {meta['tol']:g}, max_iter {meta['max_iter']}\n"
            f"- Created {meta['created']}\n"
            f"- {versions}",
        ),
        (
            "Designs",
            markdown_table(
                designs.assign(
                    missing=(100 * designs["missing_rate"]).map("{:.0f}%".format),
                    sigma=designs["sigma"].map("{:g}".format),
                    x_loading=designs["x_loading"].map("{:g}".format),
                )[
                    [
                        "design",
                        "n",
                        "t",
                        "r",
                        "k",
                        "effects",
                        "missing",
                        "x_loading",
                        "sigma",
                        "note",
                    ]
                ],
                text_columns=("design", "effects", "note"),
            ),
        ),
        (
            "Bias of β̂",
            markdown_table(_matrix(summary, designs, estimators, _bias_cell))
            + "\n\n`*` bias more than two Monte Carlo standard errors from zero.",
        ),
        (
            "RMSE of β̂",
            markdown_table(
                _matrix(summary, designs, estimators, lambda row: _number(row["rmse"], 4))
            ),
        ),
    ]
    if not with_se.empty:
        sections += [
            (
                "Coverage of the 95% interval",
                markdown_table(_matrix(with_se, designs, estimators, _coverage_cell))
                + "\n\n`*` outside the Monte Carlo band around 0.95.",
            ),
            (
                "Mean SE / sampling SD",
                markdown_table(_matrix(with_se, designs, estimators, _se_ratio_cell))
                + "\n\nBelow 1: standard errors too small. `*` outside the Monte Carlo band.",
            ),
        ]
    if not agree.empty:
        agree_rows = agree.assign(reps=1, failed=0)
        sections.append(
            (
                f"Agreement with {REFERENCE}",
                markdown_table(_matrix(agree_rows, designs, estimators, _agreement_cell))
                + f"\n\nLargest |β̂ − β̂_{REFERENCE}| over replications, as a share of "
                f"{REFERENCE}'s sampling SD. `*` above {AGREEMENT_FLAG:g}.",
            )
        )
    sections.append(
        (
            "Median fit time (ms)",
            markdown_table(
                _matrix(summary, designs, estimators, lambda row: _milliseconds(row["median_ms"]))
            ),
        )
    )
    failures = summary[summary["failed"] > 0]
    if not failures.empty:
        failed = failures[["design", "estimator", "coef", "failed"]]
        sections.append(("Failures", markdown_table(failed, ("design", "estimator", "coef"))))
    return sections


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def plot_overview(
    summary: pd.DataFrame, designs: pd.DataFrame, estimators: list[str], path: Path
) -> None:
    """Dot plots of RMSE, coverage, SE/SD, and time, one row per design."""
    frame = summary.assign(row=_row_labels(summary, designs))
    rows = list(dict.fromkeys(frame["row"]))
    present = [name for name in display_order(estimators) if name in set(frame["estimator"])]
    position = {row: len(rows) - 1 - i for i, row in enumerate(rows)}
    offsets = np.linspace(-0.3, 0.3, len(present)) if len(present) > 1 else [0.0]
    ok = int((frame["reps"] - frame["failed"]).median())
    coverage_band = 2 * np.sqrt(0.95 * 0.05 / ok)

    # (column, title, log-tick multiples or None for a linear axis, target line)
    panels = [
        ("rmse", "RMSE (log scale)", (1.0, 2.0, 5.0), None),
        ("coverage", "Coverage of the 95% interval", None, 0.95),
        ("se_over_sd", "Mean SE / sampling SD", None, 1.0),
        ("median_ms", "Median fit time, ms (log scale)", (1.0,), None),
    ]
    height = 1.3 + 0.42 * len(rows)
    figure, axes = plt.subplots(1, len(panels), figsize=(13, height), sharey=True)
    figure.patch.set_facecolor(SURFACE)
    for axis, (column, title, log_ticks, target) in zip(axes, panels, strict=True):
        axis.set_facecolor(SURFACE)
        if log_ticks is not None:
            axis.set_xscale("log")
            axis.xaxis.set_major_locator(LogLocator(base=10, subs=log_ticks))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.xaxis.set_minor_formatter(NullFormatter())
        if column == "coverage":
            axis.axvspan(0.95 - coverage_band, 0.95 + coverage_band, color=GRID, zorder=0)
        if target is not None:
            axis.axvline(target, color=INK_SECONDARY, linewidth=1, zorder=1)
        for offset, name in zip(offsets, present, strict=True):
            subset = frame[(frame["estimator"] == name) & frame[column].notna()]
            if subset.empty:
                continue
            color, marker = STYLE.get(name, FALLBACK_STYLE)
            axis.scatter(
                subset[column],
                subset["row"].map(position) + offset,
                s=64,
                color=color,
                marker=marker,
                edgecolors=SURFACE,
                linewidths=1.5,
                label=name,
                zorder=3,
            )
        if column == "coverage":
            axis.set_xlim(right=1.005)
        axis.set_title(title, fontsize=10, color=INK, loc="left")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        for spine in ("top", "right", "left"):
            axis.spines[spine].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    axes[0].set_yticks(range(len(rows)), list(reversed(rows)))
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    for y in range(len(rows)):
        for axis in axes:
            axis.axhline(y, color=GRID, linewidth=0.5, zorder=0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.0),
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.35 / height))
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def write_report(folder: Path) -> Path:
    """Write the summary files, the figure, and ``report.md``; print the tables.

    Returns
    -------
    pathlib.Path
        Path of ``report.md``.
    """
    results, designs, meta = load_run(folder)
    summary = summarize(results)
    agree = agreement(results)
    summary.to_csv(folder / "summary.csv", index=False)
    agree.to_csv(folder / "agreement.csv", index=False)
    plot_overview(summary, designs, meta["estimators"], folder / "overview.png")

    sections = build_report(summary, agree, designs, meta)
    body = "\n\n".join(f"## {title}\n\n{text}" for title, text in sections)
    report = f"# Linear IFE benchmark\n\n![Overview](overview.png)\n\n{body}\n"
    path = folder / "report.md"
    path.write_text(report)

    for title, text in sections[2:]:
        print(f"\n{title}\n\n{text}")
    print(f"\nwrote {path}")
    return path


def main(argv: list[str] | None = None) -> None:
    """Rebuild the report for one run folder."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="Run folder written by benchmark.py")
    write_report(parser.parse_args(argv).folder)


if __name__ == "__main__":
    main()
