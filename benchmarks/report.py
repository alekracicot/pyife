"""Summarize a benchmark run into one Markdown report.

``benchmark.py`` passes the results table, the designs, and the run settings.
The report opens with the flags: every place where a pyife estimator is
biased, covers badly, has standard errors off scale, fails, does not
converge, or is slower or less accurate than its R reference. The tables
that follow give the numbers.

A cell is flagged ``*`` when it is outside Monte Carlo error: bias more than
two standard errors from zero, coverage outside the two-SE band around 0.95,
or SE/SD outside the two-SE band around 1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

Z95 = 1.959964
# Estimator -> the estimator it should match on the same draws.
REFERENCES = {"linear_ife": "xtife", "fect": "xtife", "linear_ife_bc": "xtife_bc"}
AGREEMENT_FLAG = 0.05  # flag differences above 5% of the reference's sampling SD
RMSE_FLAG = 1.05  # flag pyife RMSE more than 5% above its R reference
# Flag pyife as slow when its median fit is this many times the reference's
# and at least SLOW_MS slower; R times have 1 ms resolution.
SLOW_RATIO, SLOW_MS = 1.5, 5.0
# Covariance variants: same β̂ as linear_ife, different standard errors.
SHARES_BETA = ("linear_ife_hc1", "linear_ife_cluster", "linear_ife_boot")
# Design knobs shown in the report when they are not zero.
KNOBS = (
    "x_unit_loading",
    "x_time_loading",
    "hetero_unit",
    "hetero_time",
    "ar1",
    "cell_hetero",
    "lag_y",
    "missing_on_shock",
)
DISPLAY_ORDER = (
    "linear_ife",
    "linear_ife_hc1",
    "linear_ife_cluster",
    "linear_ife_boot",
    "linear_ife_bc",
    "linear_ife_jk",
    "linear_ife_dyn",
    "linear_ife_unweighted",
    "xtife",
    "xtife_bc",
    "fect",
)


# ----------------------------------------------------------------------
# Summarizing
# ----------------------------------------------------------------------
def display_order(estimators: Sequence[str]) -> list[str]:
    """Estimators in reading order: pyife first, then R."""
    rank = {name: i for i, name in enumerate(DISPLAY_ORDER)}
    return sorted(estimators, key=lambda name: rank.get(name, len(rank)))


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, calibration, convergence, and speed per design, estimator, and coefficient.

    A fit counts when it returned coefficients, converged or not: that is
    what a user gets. ``not_converged`` is the share of those that hit
    ``max_iter``.
    """
    records = []
    keys = ["design", "estimator", "coef"]
    for (design, estimator, coef), group in results.groupby(keys, sort=False):
        ok = group[group["beta_hat"].notna()]
        error = (ok["beta_hat"] - ok["beta_true"]).to_numpy(dtype=float)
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
                "failed": len(group) - len(ok),
                "not_converged": float(1 - ok["converged"].mean()) if len(ok) else np.nan,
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


def agreement(results: pd.DataFrame, references: dict[str, str] = REFERENCES) -> pd.DataFrame:
    """Distance of each estimator from its reference on the same draws.

    ``max_over_sd`` divides the largest absolute difference by the reference
    estimator's sampling SD, so it reads as a share of statistical noise.
    Estimators without a reference are left out.
    """
    ok = results[results["beta_hat"].notna()]
    keys = ["design", "rep", "coef"]
    tables = []
    for estimator, reference in references.items():
        base = ok[ok["estimator"] == reference][[*keys, "beta_hat"]]
        mine = ok[ok["estimator"] == estimator]
        paired = mine.merge(base, on=keys, suffixes=("", "_ref"))
        if paired.empty:
            continue
        paired["abs_diff"] = (paired["beta_hat"] - paired["beta_hat_ref"]).abs()
        sd = base.groupby(["design", "coef"])["beta_hat"].std(ddof=1).rename("sd")
        table = (
            paired.groupby(["design", "estimator", "coef"], sort=False)["abs_diff"]
            .agg(pairs="size", median_abs="median", max_abs="max")
            .reset_index()
            .join(sd, on=["design", "coef"])
        )
        table.insert(2, "reference", reference)
        table["max_over_sd"] = table["max_abs"] / table["sd"]
        tables.append(table.drop(columns="sd"))
    if not tables:
        return pd.DataFrame(
            columns=[
                "design",
                "estimator",
                "reference",
                "coef",
                "pairs",
                "median_abs",
                "max_abs",
                "max_over_sd",
            ]
        )
    return pd.concat(tables, ignore_index=True)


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


def _row_labels(summary: pd.DataFrame) -> pd.Series:
    """``design`` alone, or ``design · coef`` for designs with several coefficients."""
    n_coefs = summary.groupby("design")["coef"].transform("nunique")
    return summary["design"].where(n_coefs == 1, summary["design"] + " · " + summary["coef"])


def _matrix(
    summary: pd.DataFrame,
    estimators: list[str],
    cell: Callable[[pd.Series], str],
) -> pd.DataFrame:
    """Design × estimator table of formatted cells."""
    frame = summary.assign(row=_row_labels(summary), cell=summary.apply(cell, axis=1))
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


def _knobs(row: pd.Series) -> str:
    """Non-zero inference knobs of a design, e.g. ``hetero_unit 0.75``."""
    parts = [f"{name} {row[name]:g}" for name in KNOBS if row.get(name, 0)]
    return ", ".join(parts) or "–"


def point_estimators(estimators: list[str]) -> list[str]:
    """Estimators with their own ``β̂``: all but the covariance variants."""
    return [name for name in estimators if name not in SHARES_BETA]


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
    points = point_estimators(estimators)
    shared = [name for name in estimators if name in SHARES_BETA]
    shared_note = (
        f"\n\n{', '.join(shared)} share β̂ with linear_ife and are left out." if shared else ""
    )
    with_se = summary[summary["mean_se"].notna()]
    weak = flags(summary)
    versions = ", ".join(f"{name} {version}" for name, version in meta["versions"].items())
    sections = [
        (
            "Run",
            f"- {meta['reps']} replications per design, seed {meta['seed']}, "
            f"tol {meta['tol']:g}, max_iter {meta['max_iter']}\n"
            f"- {meta['seconds']:.0f} s on {meta['jobs']} processes, created {meta['created']}\n"
            f"- {versions}",
        ),
        (
            "Flags",
            markdown_table(weak, ("design", "estimator", "coef", "problems"))
            if not weak.empty
            else "No flags.",
        ),
        (
            "Designs",
            markdown_table(
                designs.assign(
                    missing=(100 * designs["missing_rate"]).map("{:.0f}%".format),
                    sigma=designs["sigma"].map("{:g}".format),
                    x_loading=designs["x_loading"].map("{:g}".format),
                    knobs=designs.apply(_knobs, axis=1),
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
                        "knobs",
                        "note",
                    ]
                ],
                text_columns=("design", "effects", "knobs", "note"),
            ),
        ),
        (
            "Bias of β̂",
            markdown_table(_matrix(summary, points, _bias_cell))
            + "\n\n`*` bias more than two Monte Carlo standard errors from zero."
            + shared_note,
        ),
        (
            "RMSE of β̂",
            markdown_table(_matrix(summary, points, lambda row: _number(row["rmse"], 4)))
            + shared_note,
        ),
    ]
    if not with_se.empty:
        sections += [
            (
                "Coverage of the 95% interval",
                markdown_table(_matrix(with_se, estimators, _coverage_cell))
                + "\n\n`*` outside the Monte Carlo band around 0.95.",
            ),
            (
                "Mean SE / sampling SD",
                markdown_table(_matrix(with_se, estimators, _se_ratio_cell))
                + "\n\nBelow 1: standard errors too small. `*` outside the Monte Carlo band.",
            ),
        ]
    if not agree.empty:
        pair = agree["estimator"] + " vs " + agree["reference"]
        agree_rows = agree.assign(reps=1, failed=0, estimator=pair)
        pairs = [f"{name} vs {REFERENCES[name]}" for name in estimators if name in REFERENCES]
        sections.append(
            (
                "Agreement with the R reference",
                markdown_table(_matrix(agree_rows, pairs, _agreement_cell))
                + "\n\nLargest |β̂ − β̂_ref| over replications, as a share of the "
                f"reference's sampling SD. `*` above {AGREEMENT_FLAG:g}. "
                "linear_ife_bc and xtife_bc use different bias formulas (Bai's Z against "
                "M_F X), so they agree closely but not exactly.",
            )
        )
    sections.append(
        (
            "Median fit time (ms)",
            markdown_table(
                _matrix(summary, estimators, lambda row: _milliseconds(row["median_ms"]))
            ),
        )
    )
    if (summary["not_converged"] > 0).any():
        sections.append(
            (
                f"Not converged in {meta['max_iter']} iterations (share of fits)",
                markdown_table(_matrix(summary, estimators, _not_converged_cell))
                + "\n\nThese fits still count in the tables above.",
            )
        )
    failures = summary[summary["failed"] > 0]
    if not failures.empty:
        failed = failures[["design", "estimator", "coef", "failed"]]
        sections.append(("Failures", markdown_table(failed, ("design", "estimator", "coef"))))
    return sections


# ----------------------------------------------------------------------
# Flags
# ----------------------------------------------------------------------
def _noise(row: pd.Series) -> tuple[float, float, float]:
    """Two-SE Monte Carlo bands for bias, coverage, and SE/SD."""
    ok = row["reps"] - row["failed"]
    if ok < 2:
        return np.nan, np.nan, np.nan
    return 2 * row["sd"] / np.sqrt(ok), 2 * np.sqrt(0.95 * 0.05 / ok), 2 / np.sqrt(2 * (ok - 1))


def flags(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per weak spot of a pyife estimator.

    Checks bias, coverage, and SE/SD against Monte Carlo error, failures and
    non-convergence, and RMSE and median time against the R reference on the
    same draws.
    """
    by_key = summary.set_index(["design", "estimator", "coef"])
    rows = []
    for _, row in summary[summary["estimator"].str.startswith("linear_ife")].iterrows():
        bias_band, coverage_band, ratio_band = _noise(row)
        problems = []
        if abs(row["bias"]) > bias_band:
            problems.append(f"bias {row['bias']:+.4f} (SD {row['sd']:.4f})")
        if abs(row["coverage"] - 0.95) > coverage_band:
            problems.append(f"coverage {row['coverage']:.3f}")
        if abs(row["se_over_sd"] - 1) > ratio_band:
            problems.append(f"SE/SD {row['se_over_sd']:.2f}")
        if row["failed"]:
            problems.append(f"failed {row['failed']}/{row['reps']}")
        if row["not_converged"] > 0:
            problems.append(f"not converged {row['not_converged']:.0%}")
        reference = REFERENCES.get(row["estimator"])
        key = (row["design"], reference, row["coef"])
        if reference and key in by_key.index:
            ref = by_key.loc[key]
            if row["rmse"] > RMSE_FLAG * ref["rmse"]:
                problems.append(f"RMSE {row['rmse']:.4f} vs {reference} {ref['rmse']:.4f}")
            slower = row["median_ms"] - ref["median_ms"]
            if row["median_ms"] > SLOW_RATIO * ref["median_ms"] and slower > SLOW_MS:
                problems.append(
                    f"{row['median_ms']:.0f} ms vs {reference} {ref['median_ms']:.0f} ms"
                )
        if problems:
            rows.append(
                {
                    "design": row["design"],
                    "estimator": row["estimator"],
                    "coef": row["coef"],
                    "problems": "; ".join(problems),
                }
            )
    return pd.DataFrame(rows, columns=["design", "estimator", "coef", "problems"])


def _not_converged_cell(row: pd.Series) -> str:
    value = row["not_converged"]
    return _flag(f"{value:.0%}" if np.isfinite(value) else "–", value > 0)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def write_report(
    results: pd.DataFrame,
    designs: pd.DataFrame,
    meta: dict,
    path: Path,
    extra: Sequence[tuple[str, pd.DataFrame]] = (),
) -> Path:
    """Write ``report.md`` and print the flags.

    ``extra`` holds ``(title, table)`` pairs appended after the β tables,
    such as the studies in ``extras.py``.
    """
    summary = summarize(results)
    sections = build_report(summary, agreement(results), designs, meta)
    for title, table in extra:
        sections.append((title, markdown_table(table.round(3).astype(str))))
    body = "\n\n".join(f"## {title}\n\n{text}" for title, text in sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Linear IFE benchmark\n\n{body}\n")
    print(f"\n{sections[1][1]}\n\nwrote {path}")
    return path
