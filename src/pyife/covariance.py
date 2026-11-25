"""Covariance of ``β̂`` for any IFE estimator.

An estimator supplies per-observation scores ``s_it`` and a bread ``B``
(for least squares, ``s_it = z_it ε̂_it`` and ``B = (Z'Z)⁻¹`` with Bai's
``Z``). Every type below is ``B Ω B``. The middle ``Ω`` comes from
statsmodels' ``sandwich_covariance``; the small-sample scale uses the IFE
degrees of freedom ``df``, which count the factor and effect parameters.

================  ==============================  ===========================  ====================
``cov_type``      ``cov_kwds``                    ``Ω``                        scale
================  ==============================  ===========================  ====================
``nonrobust``                                     ``σ̂² B⁻¹``, ``σ̂² = SSR/df``  1
``HC0``                                           ``Σ s s'``                   1
``HC1``                                           ``Σ s s'``                   ``n / df``
``cluster``       ``groups``: column or two       ``Σ_g S_g S_g'``             ``G/(G-1)·(n-1)/df``
``hac-panel``     ``maxlags``                     Newey–West within each unit  ``n / df``
``hac-groupsum``  ``maxlags``                     Driscoll–Kraay over periods  ``n / df``
``bootstrap``     ``reps``, ``seed``              refits on resampled units    –
================  ==============================  ===========================  ====================

``groups`` names one or two columns of the panel's table (default: the unit
column). Two columns give Cameron, Gelbach & Miller (2011) two-way
clustering: ``V_a + V_b - V_ab``. ``maxlags`` defaults to
``floor(4 (T/100)^(2/9))`` (Newey & West 1994). ``hac-panel`` orders each
unit's rows by period and ignores gaps; ``hac-groupsum`` sums scores by
period first, so it is robust to correlation across units.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pyife.resampling import unit_bootstrap

if TYPE_CHECKING:
    from pyife.panel import PanelData
    from pyife.results import IFEResults

CovType = Literal["nonrobust", "HC0", "HC1", "cluster", "hac-panel", "hac-groupsum", "bootstrap"]
COV_TYPES: tuple[str, ...] = (
    "nonrobust",
    "HC0",
    "HC1",
    "cluster",
    "hac-panel",
    "hac-groupsum",
    "bootstrap",
)
_OPTIONS = {
    "cluster": {"groups"},
    "hac-panel": {"maxlags"},
    "hac-groupsum": {"maxlags"},
    "bootstrap": {"reps", "seed"},
}


def cov_params(
    results: IFEResults, cov_type: str, cov_kwds: Mapping[str, Any] | None = None
) -> np.ndarray | None:
    """Covariance of ``results.params``.

    Parameters
    ----------
    results
        A fitted model.
    cov_type
        One of :data:`COV_TYPES`.
    cov_kwds
        Options for ``cov_type`` (see the module docstring).

    Returns
    -------
    numpy.ndarray or None
        ``(K, K)``, or None when ``β`` has no covariance (``K = 0``,
        ``df <= 0``, or a singular bread).
    """
    options = dict(cov_kwds or {})
    check_cov_type(cov_type, options)
    if cov_type == "bootstrap":
        seed = options.get("seed", results.model.random_state)
        return unit_bootstrap(results, reps=options.get("reps", 199), seed=seed)

    parts = results.model.scores_and_bread(results)
    n, df = results.nobs, results.df_resid
    if parts is None or df <= 0:
        return None
    scores, bread = parts
    if cov_type == "nonrobust":
        return results.scale * bread

    from statsmodels.stats import sandwich_covariance as sw

    pair = (scores, bread)
    if cov_type == "HC0":
        return sw.cov_white_simple(pair, use_correction=False)
    if cov_type == "HC1":
        return n / df * sw.cov_white_simple(pair, use_correction=False)
    if cov_type == "cluster":
        return _clustered(pair, _group_codes(results.panel, options.get("groups")), n, df)

    panel = results.panel
    maxlags = options.get("maxlags", int(4 * (panel.n_times / 100) ** (2 / 9)))
    if cov_type == "hac-panel":
        order = np.lexsort((panel.time_codes, panel.unit_codes))
        ends = np.cumsum(np.bincount(panel.unit_codes, minlength=panel.n_units))
        spans = list(zip(np.r_[0, ends[:-1]], ends, strict=True))
        omega = sw.cov_nw_panel((scores[order], bread), maxlags, spans, use_correction=False)
    else:
        omega = sw.cov_nw_groupsum(pair, maxlags, panel.time_codes, use_correction=False)
    return n / df * omega


def check_cov_type(cov_type: str, options: Mapping[str, Any]) -> None:
    """Reject unknown types and options instead of ignoring them."""
    if cov_type not in COV_TYPES:
        raise ValueError(f"Unknown cov_type {cov_type!r}. Expected one of {COV_TYPES}.")
    unknown = set(options) - _OPTIONS.get(cov_type, set())
    if unknown:
        raise ValueError(f"cov_type={cov_type!r} does not take {sorted(unknown)}")


def _group_codes(panel: PanelData, groups: str | list[str] | None) -> list[np.ndarray]:
    """Integer codes of one or two clustering columns; the unit column by default."""
    names = [panel.spec.unit] if groups is None else [groups] if isinstance(groups, str) else groups
    if not 1 <= len(names) <= 2:
        raise ValueError("groups must name one or two columns")
    return [pd.factorize(panel.frame[name])[0] for name in names]


def _clustered(
    pair: tuple[np.ndarray, np.ndarray], groups: list[np.ndarray], n: int, df: int
) -> np.ndarray:
    """One-way, or two-way as ``V_a + V_b - V_ab``, each with its own ``G``."""
    from statsmodels.stats import sandwich_covariance as sw

    def one_way(codes: np.ndarray) -> np.ndarray:
        n_groups = int(codes.max()) + 1
        if n_groups < 2:
            raise ValueError("Clustered standard errors need at least two clusters")
        scale = n_groups / (n_groups - 1) * (n - 1) / df
        return scale * sw.cov_cluster(pair, codes, use_correction=False)

    if len(groups) == 1:
        return one_way(groups[0])
    first, second = groups
    both = pd.factorize(pd.MultiIndex.from_arrays([first, second]))[0]
    return one_way(first) + one_way(second) - one_way(both)
