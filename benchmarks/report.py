"""Summarize a benchmark run into one Markdown report.

The report answers three questions, in this order:

1. **pyife against R.** Each pyife estimator next to its R reference on the
   same draws, each scored against the true β: mean estimate, RMSE,
   coverage of its own 95% interval, median fit time, and non-convergence.
2. **Failures and non-convergence.** Every estimator, pyife or R, that
   failed on a draw or stopped at ``max_iter``.
3. **Statistical flags.** Where a pyife estimator is biased, covers badly,
   or has standard errors off scale, beyond Monte Carlo error.

Detail tables follow. A cell is flagged ``*`` when it is outside Monte Carlo
error: bias more than two standard errors from zero, coverage outside the
two-SE band around 0.95, or SE/SD outside the two-SE band around 1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

Z95 = 1.959964
# pyife estimator and the R estimator it is compared with on the same draws.
PAIRS = (
    ("linear_ife", "xtife"),
    ("linear_ife", "fect"),
    ("linear_ife_bc", "xtife_bc"),
    ("nuclear_norm", "fect_mc"),
)
SAME_RMSE = 0.05  # RMSE within 5% of the reference is a tie
# Faster only when this many times quicker and at least SAME_MS apart; R
# times have 1 ms resolution.
SPEED_RATIO, SAME_MS = 1.5, 5.0
# Covariance variants: same β̂ as linear_ife, different standard errors.
SHARES_BETA = ("linear_ife_hc1", "linear_ife_cluster", "linear_ife_boot")
KNOBS = (
    "x_unit_loading",
    "x_time_loading",
    "hetero_unit",
    "hetero_time",
    "ar1",
    "cell_hetero",
    "factor_mean",
    "lag_y",
    "missing_on_shock",
    "factor_strength",
    "fit_r",
    "unit_slope_sd",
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
    "linear_ife_nn",
    "nuclear_norm",
    "xtife",
    "xtife_bc",
    "fect",
    "fect_mc",
)


# ----------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------
def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, calibration, convergence, and speed per design, estimator, and coefficient.

    A fit counts when it returned coefficients, converged or not: that is
    what a user gets. ``not_converged`` is the share of those that hit
    ``max_iter``; ``message`` is the first failure message.
    """
    records = []
    keys = ["design", "estimator", "coef"]
    for (design, estimator, coef), group in results.groupby(keys, sort=False):
        ok = group[group["beta_hat"].notna()]
        error = (ok["beta_hat"] - ok["beta_true"]).to_numpy(dtype=float)
        se = ok["se"].to_numpy(dtype=float)
        has_se = bool(np.isfinite(se).any())
        sd = float(np.std(error, ddof=1)) if error.size > 1 else np.nan
        failed = group[group["beta_hat"].isna()]
        records.append(
            {
                "design": design,
                "estimator": estimator,
                "coef": coef,
                "reps": len(group),
                "failed": len(failed),
                "message": failed["message"].iloc[0] if len(failed) else "",
                "not_converged": float(1 - ok["converged"].mean()) if len(ok) else np.nan,
                "mean_iter": float(ok["n_iter"].mean()) if len(ok) else np.nan,
                "beta_true": float(group["beta_true"].iloc[0]),
                "mean": float(ok["beta_hat"].mean()) if len(ok) else np.nan,
                "bias": float(np.mean(error)) if error.size else np.nan,
                "rmse": float(np.sqrt(np.mean(error**2))) if error.size else np.nan,
                "sd": sd,
                "se_over_sd": float(np.nanmean(se)) / sd if has_se and sd > 0 else np.nan,
                "coverage": (float(np.mean(np.abs(error) <= Z95 * se)) if has_se else np.nan),
                "median_ms": 1000 * float(ok["seconds"].median()) if len(ok) else np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def head_to_head(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per design, coefficient, and pyife–R pair, scored against the true β.

    Both estimators fit the same draws. Each is judged by its own error
    against the truth (mean estimate, RMSE, coverage of its own 95%
    interval), not by how close it is to the other.
    """
    by_key = summary.set_index(["design", "estimator", "coef"])
    rows = []
    for mine, theirs in PAIRS:
        for (design, coef), group in summary.groupby(["design", "coef"], sort=False):
            if {mine, theirs} - set(group["estimator"]):
                continue
            a, b = by_key.loc[(design, mine, coef)], by_key.loc[(design, theirs, coef)]
            rows.append(
                {
                    "design": design,
                    "coef": coef,
                    "pair": f"{mine} vs {theirs}",
                    "true β": f"{a['beta_true']:g}",
                    "mean β̂": f"{_number(a['mean'], 4)} vs {_number(b['mean'], 4)}",
                    "rmse": f"{_number(a['rmse'], 4)} vs {_number(b['rmse'], 4)}",
                    "accuracy": _accuracy(a["rmse"], b["rmse"]),
                    "coverage": f"{_number(a['coverage'], 2)} vs {_number(b['coverage'], 2)}",
                    "ms": f"{_number(a['median_ms'], 0)} vs {_number(b['median_ms'], 0)}",
                    "speed": _speed(a["median_ms"], b["median_ms"]),
                    "not converged": f"{_share(a)} vs {_share(b)}",
                }
            )
    return pd.DataFrame(rows)


def _accuracy(mine: float, theirs: float) -> str:
    if not (np.isfinite(mine) and np.isfinite(theirs)):
        return "–"
    if mine < (1 - SAME_RMSE) * theirs:
        return "**pyife**"
    return "R" if mine > (1 + SAME_RMSE) * theirs else "tie"


def _speed(mine: float, theirs: float) -> str:
    if not (np.isfinite(mine) and np.isfinite(theirs)):
        return "–"
    if theirs > SPEED_RATIO * mine and theirs - mine > SAME_MS:
        return f"**pyife {theirs / mine:.0f}×**"
    if mine > SPEED_RATIO * theirs and mine - theirs > SAME_MS:
        return f"R {mine / theirs:.0f}×"
    return "similar"


def _share(row: pd.Series) -> str:
    """Share of draws that failed or did not converge."""
    bad = row["failed"] + np.nan_to_num(row["not_converged"]) * (row["reps"] - row["failed"])
    return f"{bad / row['reps']:.0%}"


def verdict_counts(table: pd.DataFrame) -> str:
    """One line per pair: how often pyife wins on accuracy and on speed."""
    lines = []
    for pair, group in table.groupby("pair", sort=False):
        accuracy = group["accuracy"].str.strip("*")
        speed = group["speed"].str.split().str[0].str.strip("*")
        lines.append(
            f"- **{pair}** ({len(group)} rows). Accuracy: pyife better "
            f"{(accuracy == 'pyife').sum()}, tie {(accuracy == 'tie').sum()}, "
            f"R better {(accuracy == 'R').sum()}. Speed: pyife faster "
            f"{(speed == 'pyife').sum()}, similar {(speed == 'similar').sum()}, "
            f"R faster {(speed == 'R').sum()}."
        )
    return "\n".join(lines)


def problems(summary: pd.DataFrame) -> pd.DataFrame:
    """Every estimator and design with a failed draw or a fit stopped at ``max_iter``."""
    bad = summary[(summary["failed"] > 0) | (summary["not_converged"] > 0)]
    bad = bad.drop_duplicates(["design", "estimator"])
    return pd.DataFrame(
        {
            "design": bad["design"],
            "estimator": bad["estimator"],
            "failed": bad["failed"].astype(str) + "/" + bad["reps"].astype(str),
            "not converged": bad["not_converged"].map(lambda v: _number(100 * v, 0) + "%"),
            "mean iter": bad["mean_iter"].map(lambda v: _number(v, 0)),
            "first error": bad["message"].str.slice(0, 80).replace("", "–"),
        }
    )


def flags(summary: pd.DataFrame) -> pd.DataFrame:
    """Bias, coverage, and SE/SD of pyife estimators outside Monte Carlo error."""
    rows = []
    for _, row in summary[summary["estimator"].str.startswith("linear_ife")].iterrows():
        bias_band, coverage_band, ratio_band = _bands(row)
        found = []
        if abs(row["bias"]) > bias_band:
            found.append(f"bias {row['bias']:+.4f} (SD {row['sd']:.4f})")
        if abs(row["coverage"] - 0.95) > coverage_band:
            found.append(f"coverage {row['coverage']:.3f}")
        if abs(row["se_over_sd"] - 1) > ratio_band:
            found.append(f"SE/SD {row['se_over_sd']:.2f}")
        if found:
            rows.append({**row[["design", "estimator", "coef"]], "problems": "; ".join(found)})
    return pd.DataFrame(rows, columns=["design", "estimator", "coef", "problems"])


def _bands(row: pd.Series) -> tuple[float, float, float]:
    """Two-SE Monte Carlo bands for bias, coverage, and SE/SD."""
    ok = row["reps"] - row["failed"]
    if ok < 2:
        return np.nan, np.nan, np.nan
    return 2 * row["sd"] / np.sqrt(ok), 2 * np.sqrt(0.95 * 0.05 / ok), 2 / np.sqrt(2 * (ok - 1))


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def build_report(
    results: pd.DataFrame, summary: pd.DataFrame, designs: pd.DataFrame, meta: dict
) -> list[tuple[str, str]]:
    """Report sections as ``(title, body)`` pairs, in reading order."""
    estimators = [name for name in DISPLAY_ORDER if name in meta["estimators"]]
    points = [name for name in estimators if name not in SHARES_BETA]
    versions = ", ".join(f"{name} {version}" for name, version in meta["versions"].items())
    versus = head_to_head(summary)
    bad, weak = problems(summary), flags(summary)
    with_se = summary[summary["se_over_sd"].notna()]
    text = ("design", "coef", "pair", "true β", "accuracy", "speed")
    sections = [
        (
            "Run",
            f"- {meta['reps']} replications per design, seed {meta['seed']}, "
            f"tol {meta['tol']:g}, max_iter {meta['max_iter']}\n"
            f"- {meta['seconds']:.0f} s on {meta['jobs']} processes, created {meta['created']}\n"
            f"- {versions}",
        ),
        (
            "pyife against R",
            "No R reference ran."
            if versus.empty
            else verdict_counts(versus)
            + "\n\n"
            + markdown_table(versus, text)
            + "\n\nSame draws for both; each is scored against the true β. Mean β̂: "
            f"average estimate. Accuracy: RMSE against the truth, a tie within {SAME_RMSE:.0%}. "
            "Coverage: share of draws whose own 95% interval holds the true β (0.95 is "
            f"right). Speed: median fit, faster when {SPEED_RATIO:g}× quicker and "
            f"{SAME_MS:g} ms apart. Not converged: share of draws that failed or stopped "
            "at max_iter.",
        ),
        (
            "Failures and non-convergence",
            "None: every fit of every estimator converged."
            if bad.empty
            else markdown_table(bad, ("design", "estimator", "first error"))
            + f"\n\nFits that stop at max_iter = {meta['max_iter']} still count in the tables.",
        ),
        (
            "Statistical flags (pyife)",
            "None."
            if weak.empty
            else markdown_table(weak, ("design", "estimator", "coef", "problems")),
        ),
        ("Bias of β̂", _matrix(summary, points, _bias_cell)),
        ("RMSE of β̂", _matrix(summary, points, lambda row: _number(row["rmse"], 4))),
    ]
    if not with_se.empty:
        sections += [
            ("Coverage of the 95% interval", _matrix(with_se, estimators, _coverage_cell)),
            ("Mean SE / sampling SD", _matrix(with_se, estimators, _se_ratio_cell)),
        ]
    sections += [
        (
            "Median fit time (ms)",
            _matrix(summary, estimators, lambda r: _number(r["median_ms"], 1)),
        ),
        ("Designs", _design_table(designs)),
    ]
    return sections


def write_report(
    results: pd.DataFrame,
    designs: pd.DataFrame,
    meta: dict,
    path: Path,
    extra: Sequence[tuple[str, pd.DataFrame]] = (),
) -> Path:
    """Write ``report.md`` and print its first three sections.

    ``extra`` holds ``(title, table)`` pairs appended at the end, such as the
    studies in ``extras.py``.
    """
    summary = summarize(results)
    sections = build_report(results, summary, designs, meta)
    sections += [(title, markdown_table(table.round(3).astype(str))) for title, table in extra]
    body = "\n\n".join(f"## {title}\n\n{text}" for title, text in sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Linear IFE benchmark\n\n{body}\n")
    print("\n\n".join(f"## {title}\n\n{text}" for title, text in sections[1:4]))
    print(f"\nwrote {path}")
    return path


# ----------------------------------------------------------------------
# Markdown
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


def _matrix(summary: pd.DataFrame, estimators: list[str], cell: Callable[[pd.Series], str]) -> str:
    """Design × estimator table of formatted cells, as Markdown."""
    n_coefs = summary.groupby("design")["coef"].transform("nunique")
    label = summary["design"].where(n_coefs == 1, summary["design"] + " · " + summary["coef"])
    frame = summary.assign(row=label, cell=summary.apply(cell, axis=1))
    present = [name for name in estimators if name in set(frame["estimator"])]
    table = frame.pivot(index="row", columns="estimator", values="cell")
    table = table.reindex(index=list(dict.fromkeys(frame["row"])), columns=present).fillna("–")
    return markdown_table(table.rename_axis(index="design", columns=None).reset_index())


def _design_table(designs: pd.DataFrame) -> str:
    knobs = designs.apply(
        lambda row: ", ".join(f"{k} {row[k]:g}" for k in KNOBS if row.get(k, 0)) or "–", axis=1
    )
    table = designs.assign(
        missing=(100 * designs["missing_rate"]).map("{:.0f}%".format),
        sigma=designs["sigma"].map("{:g}".format),
        x_loading=designs["x_loading"].map("{:g}".format),
        knobs=knobs,
    )
    columns = ["design", "n", "t", "r", "k", "effects", "missing", "x_loading", "sigma"]
    return markdown_table(
        table[[*columns, "knobs", "note"]], text_columns=("design", "effects", "knobs", "note")
    )


def _number(value: float, digits: int) -> str:
    """Fixed-point text, or an en dash for missing values."""
    return f"{value:.{digits}f}" if np.isfinite(value) else "–"


def _flag(text: str, flagged: bool) -> str:
    return f"{text}*" if flagged and text != "–" else text


def _bias_cell(row: pd.Series) -> str:
    text = f"{row['bias']:+.4f}" if np.isfinite(row["bias"]) else "–"
    return _flag(text, abs(row["bias"]) > _bands(row)[0])


def _coverage_cell(row: pd.Series) -> str:
    return _flag(_number(row["coverage"], 3), abs(row["coverage"] - 0.95) > _bands(row)[1])


def _se_ratio_cell(row: pd.Series) -> str:
    return _flag(_number(row["se_over_sd"], 2), abs(row["se_over_sd"] - 1) > _bands(row)[2])
