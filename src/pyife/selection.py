"""Choose the number of interactive factors ``R``.

:func:`select_n_factors` fits :class:`~pyife.LinearIFE` for every
``r = 0 .. r_max`` and scores each ``r`` with five criteria.

- **IC1, IC2, IC3** (Bai & Ng 2002, Econometrica 70(1), Prop. 1; applied to
  IFE residuals as in Bai 2009, §9 and its supplement). ``IC_j(r) = ln V(r) + r g_j`` with
  ``V(r) = SSR(r) / n_obs`` and, writing ``C² = min(N, T)``::

      g1 = (N + T) / (N T) · ln(N T / (N + T))
      g2 = (N + T) / (N T) · ln(C²)
      g3 = ln(C²) / C²

  The chosen ``r`` minimizes the criterion. The penalties match the R
  package ``xtife``.
- **ER and GR** (Ahn & Horenstein 2013, Econometrica 81(3)). With
  ``μ_k = s_k² / (N T)`` the eigenvalues of the residual ``Y - Xβ̂`` net of
  additive effects at the ``r_max`` fit, and ``V(k) = Σ_{j>k} μ_j``::

      ER(k) = μ_k / μ_{k+1}
      GR(k) = ln(V(k-1) / V(k)) / ln(V(k) / V(k+1))

  For ``k = 0`` the paper's mock eigenvalue ``μ_0 = V(0) / ln(min(N, T))``
  is used, so ``R = 0`` can be chosen. The chosen ``r`` maximizes the ratio.

IC2 and ER are the usual defaults. IC1–IC3 can over-select when
``min(N, T)`` is small (below about 60); ER and GR are more robust there but
need a clear gap in the eigenvalues. When in doubt, err on the high side:
Moon & Weidner (2015) show that including more factors than the truth does
not change the limiting distribution of ``β̂``.

For an unbalanced panel, ``V(r)`` averages over the observed cells, the
penalties keep the full ``N`` and ``T``, and the eigenvalues come from the
solver's residual grid, whose missing cells hold the fitted ``λ'f``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from pyife.linear import LinearIFE
from pyife.panel import PanelData

_MINIMIZE = ("IC1", "IC2", "IC3")
_MAXIMIZE = ("ER", "GR")


@dataclass
class FactorSelection:
    """Criteria for each candidate number of factors.

    Parameters
    ----------
    table
        One row per ``r = 0 .. r_max`` (index ``"r"``) with columns ``ssr``,
        ``V``, ``IC1``, ``IC2``, ``IC3``, ``ER``, ``GR``, and ``converged``.
    selected
        The ``r`` chosen by each criterion, such as ``{"IC2": 2, ...}``.
    """

    table: pd.DataFrame
    selected: dict[str, int]

    def summary(self) -> str:
        """Return the table and the chosen ``r`` as text."""
        choices = "  ".join(f"{name} -> {r}" for name, r in self.selected.items())
        return f"{self.table.to_string()}\n\nSelected r:  {choices}"

    def __repr__(self) -> str:
        return f"FactorSelection(selected={self.selected})"


def select_n_factors(
    panel: PanelData,
    r_max: int | None = None,
    *,
    intercept: bool = True,
    additive_unit_fe: bool = False,
    additive_time_fe: bool = False,
    tol: float = 1e-8,
    max_iter: int = 1000,
    cv_folds: int = 0,
    random_state: int | None = None,
) -> FactorSelection:
    """Score ``r = 0 .. r_max`` factors with Bai–Ng, Ahn–Horenstein, and optional CV.

    Parameters
    ----------
    panel
        Balanced or unbalanced panel.
    r_max
        Largest number of factors to try. Defaults to
        ``min(8, min(N, T) // 2)``, as in ``xtife``.
    intercept, additive_unit_fe, additive_time_fe
        Additive terms, passed to :class:`~pyife.LinearIFE`.
    tol, max_iter
        Solver settings, passed to :class:`~pyife.LinearIFE`.
    cv_folds
        With ``k >= 2``, add a ``CV`` column: the mean squared error of
        predicting held-out observed cells, over ``k`` random folds, as in
        ``fect``. A held-out cell whose unit or period has no training cell
        is skipped. 0 (default) skips it; it costs ``k · (r_max + 1)`` fits.
    random_state
        Seed for the folds.

    Returns
    -------
    FactorSelection
        The criteria table and the ``r`` each criterion selects.

    Raises
    ------
    ValueError
        If ``r_max < 1``, or ``r_max + 1 >= min(N, T)`` so ER and GR at
        ``r_max`` lack eigenvalues.

    Notes
    -----
    A fit that does not converge emits :class:`~pyife.ConvergenceWarning`
    and is flagged in the ``converged`` column.
    """
    n, t = panel.n_units, panel.n_times
    m = min(n, t)
    if r_max is None:
        r_max = min(8, m // 2)
    if r_max < 1:
        raise ValueError(f"r_max must be at least 1, got {r_max}")
    if r_max + 1 >= m:
        raise ValueError(f"r_max must be below min(N, T) - 1 = {m - 1}, got {r_max}")
    if cv_folds == 1 or cv_folds < 0:
        raise ValueError("cv_folds must be 0 or at least 2")

    model = LinearIFE(
        intercept=intercept,
        additive_unit_fe=additive_unit_fe,
        additive_time_fe=additive_time_fe,
        cov_type=None,
        tol=tol,
        max_iter=max_iter,
    )
    ranks = np.arange(r_max + 1)
    fits = [replace(model, n_factors=r).fit(panel) for r in ranks]
    ssr = np.array([fit.ssr for fit in fits])
    V = ssr / panel.n_obs
    # ER and GR use the eigenvalues of the r_max fit's residual grid.
    table = pd.DataFrame(
        {
            "ssr": ssr,
            "V": V,
            **_bai_ng(V, n, t),
            **_ahn_horenstein(fits[-1].singular_values, n, t, r_max),
        },
        index=pd.Index(ranks, name="r"),
    )
    table["converged"] = [fit.converged for fit in fits]
    minimize = list(_MINIMIZE)
    if cv_folds:
        table["CV"] = [
            _cv_error(panel, replace(model, n_factors=r), cv_folds, random_state) for r in ranks
        ]
        minimize.append("CV")
    selected = {name: int(table[name].idxmin()) for name in minimize}
    selected |= {name: int(table[name].idxmax()) for name in _MAXIMIZE}
    return FactorSelection(table=table, selected=selected)


def _cv_error(panel: PanelData, model: LinearIFE, folds: int, seed: int | None) -> float:
    """Mean squared error on held-out cells over ``folds`` random folds."""
    fold = np.random.default_rng(seed).integers(0, folds, size=panel.n_obs)
    errors = []
    for k in range(folds):
        train = panel.subset(fold != k)
        test = panel.frame[fold == k]
        seen = test[panel.spec.unit].isin(train.units) & test[panel.spec.time].isin(train.times)
        prediction = model.fit(train).predict(test[seen])
        errors.append(test.loc[seen, panel.spec.outcome].to_numpy() - prediction.to_numpy())
    error = np.concatenate(errors)
    return float(error @ error / error.size)


def _bai_ng(V: np.ndarray, n: int, t: int) -> dict[str, np.ndarray]:
    """Bai & Ng (2002) IC1, IC2, IC3 for ``V[r]``, ``r = 0, 1, ...``."""
    nt = n * t
    c2 = min(n, t)
    penalties = {
        "IC1": (n + t) / nt * np.log(nt / (n + t)),
        "IC2": (n + t) / nt * np.log(c2),
        "IC3": np.log(c2) / c2,
    }
    r = np.arange(len(V))
    return {name: np.log(V) + r * g for name, g in penalties.items()}


def _ahn_horenstein(
    singular_values: np.ndarray, n: int, t: int, r_max: int
) -> dict[str, np.ndarray]:
    """Ahn & Horenstein (2013) ER and GR for ``k = 0 .. r_max``.

    ``singular_values`` are those of the residual grid, descending. Needs at
    least ``r_max + 2`` of them.
    """
    mu = singular_values**2 / (n * t)
    tail = np.cumsum(mu[::-1])[::-1]  # tail[j] = Σ_{i≥j} μ_i, 0-based
    mock = tail[0] / np.log(min(n, t))
    mu = np.concatenate([[mock], mu])  # mu[k] = μ_k with μ_0 the mock eigenvalue
    V = np.concatenate([[tail[0] + mock], tail])  # V[k + 1] = Σ_{j>k} μ_j
    k = np.arange(r_max + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        er = mu[k] / mu[k + 1]
        gr = np.log(V[k] / V[k + 1]) / np.log(V[k + 1] / V[k + 2])
    return {"ER": er, "GR": gr}
