"""Diagnostic plots for fitted IFE models and panels.

Needs matplotlib (installed with pyife's ``plot`` extra). Importing this
module does not need it.

Functions
---------
plot_factors
    Estimated factors ``F`` over time.
plot_loadings
    Loadings ``Λ`` of two factors, one dot per unit.
plot_scree
    Share of residual variance per component, with the chosen ``R`` marked.
plot_observation_pattern
    Observed and missing cells of the panel.
plot_unit_fit
    Actual and fitted outcome of one unit.

Each function draws on ``ax`` (a new figure when None) and returns the axes.
Styling is set on those axes only; global matplotlib settings are untouched.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from pyife.factors import factor_standard_errors
from pyife.panel import PanelData

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from pyife.results import IFEResults

__all__ = [
    "plot_factors",
    "plot_loadings",
    "plot_observation_pattern",
    "plot_scree",
    "plot_unit_fit",
]

# Categorical slots in fixed order; markers and line styles repeat identity in print.
_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
_LINESTYLES = ("-", "--", ":", "-.")
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_MUTED = "#898781"
_BASELINE = "#c3c2b7"
_GRID = "#e1e0d9"
_SURFACE = "#ffffff"
_EMPTY = "#f0efec"
_OBSERVED = "#9ec5f4"


def _mpl() -> Any:
    """Import matplotlib and the submodules used here, or say how to install it."""
    try:
        import matplotlib
        import matplotlib.colors
        import matplotlib.dates
        import matplotlib.patches
        import matplotlib.pyplot
        import matplotlib.ticker
    except ImportError as error:
        raise ImportError(
            "pyife.plotting needs matplotlib: install matplotlib, or pyife's plot extra."
        ) from error
    return matplotlib


def _axes(ax: Axes | None, size: tuple[float, float] = (6.4, 3.6)) -> Axes:
    """Return ``ax``, or the axes of a new figure, styled for print."""
    if ax is None:
        _, ax = _mpl().pyplot.subplots(figsize=size, layout="constrained", facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_BASELINE, labelcolor=_INK_2, labelsize=9, length=3, width=0.8)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return ax


def _label(ax: Axes, x: str, y: str, title: str = "") -> None:
    ax.set_xlabel(x, color=_INK_2, fontsize=10)
    ax.set_ylabel(y, color=_INK_2, fontsize=10)
    if title:
        ax.set_title(title, color=_INK, fontsize=11, loc="left")


def _legend(ax: Axes, **kwargs: Any) -> None:
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK, **kwargs)


def _style(slot: int) -> dict[str, Any]:
    """Color, marker, and line style of categorical slot ``slot``."""
    return {
        "color": _COLORS[slot % len(_COLORS)],
        "marker": _MARKERS[slot % len(_MARKERS)],
        "linestyle": _LINESTYLES[slot // len(_COLORS) % len(_LINESTYLES)],
    }


def _periods(times: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return x values for period labels, and whether they are positions.

    Numeric and datetime labels are plotted as they are; other labels are
    plotted at ``0 .. T-1`` and written as tick labels.
    """
    index = pd.Index(times)
    if pd.api.types.is_numeric_dtype(index) or pd.api.types.is_datetime64_any_dtype(index):
        return index.to_numpy(), False
    return np.arange(len(index)), True


def _period_ticks(ax: Axes, times: np.ndarray, offset: float = 0.0, max_ticks: int = 10) -> None:
    """Write period labels at positions ``0 .. T-1``, at most ``max_ticks`` of them."""
    step = max(1, int(np.ceil(len(times) / max_ticks)))
    positions = np.arange(0, len(times), step)
    ax.set_xticks(positions + offset, list(pd.Index(times)[positions].astype(str)))


def _unit_ticks(ax: Axes, units: np.ndarray, offset: float = 0.0, max_ticks: int = 40) -> None:
    """Write unit labels on the y axis when there are few enough to read."""
    if len(units) <= max_ticks:
        ax.set_yticks(np.arange(len(units)) + offset, [str(unit) for unit in units])
    else:
        ax.set_yticks([])


def _share(value: float) -> str:
    return "" if np.isnan(value) else f" ({value:.0%})"


def plot_factors(
    results: IFEResults, ax: Axes | None = None, bands: bool = False, alpha: float = 0.05
) -> Axes:
    """Plot each estimated factor ``f_t`` over time.

    Factors are identified only up to rotation: any invertible ``H`` gives
    the same fit with ``F H`` and ``Λ H^{-T}``. Read the space the factors
    span, not the path of one factor.

    Parameters
    ----------
    results
        A fitted model with ``n_factors >= 1``.
    ax
        Axes to draw on. A new figure is made when None.
    bands
        Shade pointwise ``1 - alpha`` bands ``f̂_t ± z · se`` around each
        line, with ``se`` from :func:`pyife.factors.factor_standard_errors`.
    alpha
        Significance level of the bands.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with one line per factor, one shaded band per factor when
        ``bands`` is True, and a legend of variance shares.

    Raises
    ------
    ValueError
        If the model has no factors.
    """
    if results.n_factors == 0:
        raise ValueError("The model has no factors to plot (n_factors=0)")
    ax = _axes(ax)
    frame = results.factors_frame()
    x, positional = _periods(frame.index.to_numpy())
    every = max(1, len(x) // 12)
    ax.axhline(0.0, color=_BASELINE, linewidth=0.8, zorder=1)
    if bands:
        width = stats.norm.ppf(1 - alpha / 2) * factor_standard_errors(results)[0]
        for slot, name in enumerate(frame.columns):
            ax.fill_between(
                x,
                frame[name] - width[name],
                frame[name] + width[name],
                color=_style(slot)["color"],
                alpha=0.15,
                linewidth=0,
                zorder=1.5,
            )
    for slot, (name, share) in enumerate(zip(frame.columns, results.factor_shares, strict=True)):
        ax.plot(
            x,
            frame[name].to_numpy(),
            label=f"{name}{_share(share)}",
            linewidth=1.6,
            markersize=5,
            markevery=every,
            markeredgecolor=_SURFACE,
            markeredgewidth=0.8,
            **_style(slot),
        )
    if positional:
        _period_ticks(ax, frame.index.to_numpy())
    _label(ax, x=str(results.panel.spec.time), y="Factor value", title="Estimated factors")
    _legend(ax, loc="best", title="Share of residual variance", title_fontsize=9)
    return ax


def plot_loadings(
    results: IFEResults,
    components: tuple[int, int] = (0, 1),
    ax: Axes | None = None,
    labels: int | Sequence[Any] | None = None,
) -> Axes:
    """Plot unit loadings ``λ_i`` on two factors, one dot per unit.

    With one factor, draw a dot plot of the single loading, units sorted
    by value, and ignore ``components``.

    Parameters
    ----------
    results
        A fitted model with ``n_factors >= 1``.
    components
        Zero-based factor indices for the x and y axes.
    ax
        Axes to draw on. A new figure is made when None.
    labels
        None for no unit labels, an int ``n`` to label the ``n`` units
        farthest from the origin, or a sequence of unit labels to annotate.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with one scatter collection and one annotation per label.

    Raises
    ------
    ValueError
        If the model has no factors, or ``components`` are not two distinct
        factor indices.
    KeyError
        If ``labels`` names a unit not in the panel.
    """
    if results.n_factors == 0:
        raise ValueError("The model has no loadings to plot (n_factors=0)")
    frame = results.loadings_frame()
    units = frame.index
    shares = results.factor_shares
    if results.n_factors == 1:
        order = np.argsort(frame["f1"].to_numpy())
        units = units[order]
        points = np.column_stack([frame["f1"].to_numpy()[order], np.arange(len(order))])
        distance = np.abs(points[:, 0])
        ax = _axes(ax, size=(5.0, max(3.0, 0.18 * len(order) + 1.0)))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=_GRID, linewidth=0.8)
        ax.axvline(0.0, color=_BASELINE, linewidth=0.8, zorder=1)
        _unit_ticks(ax, units.to_numpy())
        _label(
            ax,
            x=f"Loading on f1{_share(shares[0])}",
            y=str(results.panel.spec.unit),
            title="Factor loadings",
        )
    else:
        first, second = components
        valid = range(results.n_factors)
        if first == second or first not in valid or second not in valid:
            raise ValueError(
                f"components must be two distinct indices in 0..{results.n_factors - 1}, "
                f"got {components}"
            )
        points = frame.iloc[:, [first, second]].to_numpy()
        distance = np.linalg.norm(points, axis=1)
        ax = _axes(ax, size=(5.0, 4.4))
        ax.grid(axis="x", color=_GRID, linewidth=0.8)
        ax.axhline(0.0, color=_BASELINE, linewidth=0.8, zorder=1)
        ax.axvline(0.0, color=_BASELINE, linewidth=0.8, zorder=1)
        _label(
            ax,
            x=f"Loading on f{first + 1}{_share(shares[first])}",
            y=f"Loading on f{second + 1}{_share(shares[second])}",
            title="Factor loadings",
        )
    ax.margins(0.08)
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=36,
        color=_COLORS[0],
        edgecolor=_SURFACE,
        linewidth=1,
        zorder=3,
    )
    for row in _label_rows(units, distance, labels):
        ax.annotate(
            str(units[row]),
            points[row],
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color=_INK_2,
        )
    return ax


def _label_rows(units: pd.Index, distance: np.ndarray, labels: Any) -> np.ndarray:
    """Rows to annotate for the ``labels`` argument of plot_loadings."""
    if labels is None:
        return np.array([], dtype=int)
    if isinstance(labels, (int, np.integer)):
        return np.argsort(-distance)[: int(labels)]
    rows = units.get_indexer(list(labels))
    if np.any(rows < 0):
        missing = [label for label, row in zip(labels, rows, strict=True) if row < 0]
        raise KeyError(f"Units not in the panel: {missing}")
    return rows


def plot_scree(
    results: IFEResults, ax: Axes | None = None, max_components: int | None = None
) -> Axes:
    """Plot each component's share of residual variance, ``s_k² / Σ s²``.

    The singular values come from the residual grid ``Y - Xβ̂`` net of
    additive effects. A vertical rule marks the chosen number of factors.

    Parameters
    ----------
    results
        A fitted model with ``singular_values``.
    ax
        Axes to draw on. A new figure is made when None.
    max_components
        Number of components to show. Defaults to ``max(10, 2R)``, capped at
        the number of singular values.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with one connecting line, the rule at ``R``, and the dots.

    Raises
    ------
    ValueError
        If ``results.singular_values`` is None.
    """
    if results.singular_values is None:
        raise ValueError("This result has no singular_values; refit to get a scree plot")
    power = np.asarray(results.singular_values, dtype=float) ** 2
    share = power / power.sum()
    count = max_components or max(10, 2 * results.n_factors)
    share = share[: min(count, share.size)]
    k = np.arange(1, share.size + 1)
    chosen = k <= results.n_factors
    ax = _axes(ax)
    ax.plot(k, share, color=_MUTED, linewidth=1.0, zorder=2)
    ax.scatter(
        k, share, s=40, color=np.where(chosen, _COLORS[0], _BASELINE), edgecolor=_SURFACE, zorder=3
    )
    rule = results.n_factors + 0.5
    ax.axvline(rule, color=_INK_2, linewidth=0.8, zorder=1)
    total = share[chosen].sum()
    ax.annotate(
        f"R = {results.n_factors}  ({total:.0%} of variance)",
        (rule, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(6, -4),
        textcoords="offset points",
        va="top",
        fontsize=9,
        color=_INK_2,
    )
    ax.set_xticks(k)
    ax.set_ylim(bottom=0.0)
    ax.yaxis.set_major_formatter(_mpl().ticker.FuncFormatter(lambda value, _: f"{value:.0%}"))
    _label(ax, x="Component", y="Share of residual variance", title="Scree plot")
    return ax


def plot_observation_pattern(panel: PanelData, ax: Axes | None = None, sort: bool = True) -> Axes:
    """Plot which ``(i, t)`` cells are observed, units by periods.

    Parameters
    ----------
    panel
        The panel.
    ax
        Axes to draw on. A new figure is made when None.
    sort
        Sort units by first, then last, observed period, so entry and exit
        show as a staircase. Otherwise keep the panel's unit order.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with one mesh of cells and a title giving the share observed.
    """
    mask = panel.observation_mask()
    units = panel.units
    if sort:
        first = np.argmax(mask, axis=1)
        last = mask.shape[1] - np.argmax(mask[:, ::-1], axis=1)
        order = np.lexsort((last, first))
        mask, units = mask[order], units[order]
    height = min(8.0, max(2.5, 0.2 * mask.shape[0] + 1.2))
    ax = _axes(ax, size=(6.4, height))
    ax.grid(visible=False)
    colors = _mpl().colors.ListedColormap([_EMPTY, _OBSERVED])
    small = max(mask.shape) <= 60
    ax.pcolormesh(
        mask.astype(int),
        cmap=colors,
        vmin=0,
        vmax=1,
        edgecolors=_SURFACE if small else "none",
        linewidth=1.0 if small else 0.0,
    )
    ax.set_xlim(0, mask.shape[1])
    ax.set_ylim(mask.shape[0], 0)
    _period_ticks(ax, panel.times, offset=0.5)
    _unit_ticks(ax, units, offset=0.5)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    patches = _mpl().patches
    _legend(
        ax,
        handles=[
            patches.Patch(color=_OBSERVED, label="Observed"),
            patches.Patch(color=_EMPTY, label="Missing"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=2,
        borderaxespad=0.2,
    )
    _label(ax, x=str(panel.spec.time), y=str(panel.spec.unit))
    ax.set_title(
        f"{mask.mean():.0%} of cells observed ({mask.sum()} of {mask.size})",
        color=_INK_2,
        fontsize=9,
        loc="right",
    )
    return ax


def plot_unit_fit(results: IFEResults, unit: Any, ax: Axes | None = None) -> Axes:
    """Plot one unit's actual outcome and fitted values over time.

    Periods where the unit is not observed are shaded, and the lines break
    there.

    Parameters
    ----------
    results
        A fitted model that holds residuals.
    unit
        A unit label from ``results.panel.units``.
    ax
        Axes to draw on. A new figure is made when None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with an actual and a fitted line and one span per gap.

    Raises
    ------
    KeyError
        If ``unit`` is not in the panel.
    """
    panel = results.panel
    code = pd.Index(panel.units).get_indexer([unit])[0]
    if code < 0:
        raise KeyError(f"Unit {unit!r} is not in the panel; see results.panel.units")
    rows = panel.unit_codes == code
    times = panel.time_codes[rows]
    actual = np.full(panel.n_times, np.nan)
    fitted = np.full(panel.n_times, np.nan)
    actual[times] = panel.y[rows]
    fitted[times] = results.fittedvalues[rows]
    x, positional = _periods(panel.times)
    ax = _axes(ax)
    edges = _edges(x)
    observed = np.zeros(panel.n_times, dtype=bool)
    observed[times] = True
    for start, stop in _runs(~observed):
        ax.axvspan(edges[start], edges[stop], color=_EMPTY, linewidth=0, zorder=0)
    line = {"linewidth": 1.6, "markersize": 5, "markeredgecolor": _SURFACE, "markeredgewidth": 0.8}
    ax.plot(x, actual, label="Actual", **_style(0), **line)
    ax.plot(x, fitted, label="Fitted", color=_COLORS[1], linestyle="--", linewidth=1.6)
    ax.set_xlim(edges[0], edges[-1])
    if positional:
        _period_ticks(ax, panel.times)
    handles, names = ax.get_legend_handles_labels()
    if not observed.all():
        patch = _mpl().patches.Patch(color=_EMPTY, label="Not observed")
        handles, names = [*handles, patch], [*names, "Not observed"]
    _legend(
        ax,
        handles=handles,
        labels=names,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncols=len(handles),
        borderaxespad=0.2,
    )
    _label(ax, x=str(panel.spec.time), y=str(panel.spec.outcome), title=f"Fit for {unit}")
    return ax


def _edges(x: np.ndarray) -> np.ndarray:
    """Cell edges around each period, halfway to its neighbours."""
    if np.issubdtype(x.dtype, np.datetime64):
        x = _mpl().dates.date2num(x)
    x = x.astype(float)
    if x.size == 1:
        return np.array([x[0] - 0.5, x[0] + 0.5])
    middle = (x[1:] + x[:-1]) / 2
    return np.concatenate([[2 * x[0] - middle[0]], middle, [2 * x[-1] - middle[-1]]])


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` index pairs of each run of True in ``flags``."""
    padded = np.concatenate([[False], flags, [False]]).astype(int)
    change = np.flatnonzero(np.diff(padded))
    return list(zip(change[::2], change[1::2], strict=True))
