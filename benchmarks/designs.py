"""Named Monte Carlo designs and the suites that group them.

Every design changes one or two things relative to ``baseline``: a balanced
40 × 40 panel with one factor, one regressor, ``beta = 1``, and a regressor
that loads on the factor (``x_loading = 1``), so ignoring the factors biases
``beta``.

``standard``, the default run, picks 18 designs across the groups, one per
thing that can go wrong.
``core`` holds the designs for point estimates. ``inference`` adds designs
for the bias corrections and standard errors: heteroskedastic noise that
creates Bai's (2009) bias terms ``B / N`` and ``C / T``, and serially
correlated noise that needs clustered standard errors. ``solver`` holds the
designs where the factor structure is hard to find: a weak factor, a wrong
``R``, many factors, and a slope per unit.
"""

from __future__ import annotations

from dataclasses import dataclass

from dgp import LinearIFEDGP


@dataclass(frozen=True)
class Design:
    """A data-generating process and what it is meant to test."""

    dgp: LinearIFEDGP
    note: str

    @property
    def name(self) -> str:
        """Design name, as written in the results."""
        return self.dgp.name


def _design(name: str, note: str, **changes: object) -> Design:
    """Build a design from the baseline settings plus ``changes``."""
    settings = {"n": 40, "t": 40, "r": 1, "beta": (1.0,), **changes}
    return Design(LinearIFEDGP(name=name, **settings), note)


_BOTH = {"additive_unit_fe": True, "additive_time_fe": True}
_HETERO_UNIT = {"x_time_loading": 1.0, "hetero_unit": 0.75}
_HETERO_TIME = {"x_unit_loading": 1.0, "hetero_time": 0.75}
_HETERO_BOTH = {**_HETERO_UNIT, **_HETERO_TIME}
_TRENDS = {"x_trend_loading": 3.0, **_HETERO_BOTH, **_BOTH}

_CORE = (
    _design("baseline", "Balanced 40 × 40, R = 1, X loads on the factor"),
    _design("exogenous", "X independent of the factor", x_loading=0.0),
    _design("strong_x", "X loads 3× on the factor; hard start for LS", x_loading=3.0),
    _design("low_noise", "Noise SD 0.25", sigma=0.25),
    _design("unit_fe", "Adds unit effects", additive_unit_fe=True),
    _design("time_fe", "Adds time effects", additive_time_fe=True),
    _design("twoway_fe", "Adds unit and time effects", **_BOTH),
    _design("twoway_r0", "Two-way FE only, no factors", r=0, **_BOTH),
    _design("k2_r2", "Two regressors, two factors", r=2, beta=(1.0, 3.0)),
    _design("tall", "N > T: 60 × 20, R = 2", n=60, t=20, r=2),
    _design("wide", "N < T: 20 × 60, R = 2", n=20, t=60, r=2),
    _design("large", "80 × 80, R = 2", n=80, t=80, r=2),
    _design("miss20", "20% of cells missing at random", missing_rate=0.2),
    _design("miss40", "40% of cells missing at random", missing_rate=0.4),
    _design(
        "miss20_unit", "20% missing, with unit effects", missing_rate=0.2, additive_unit_fe=True
    ),
    _design("miss20_twoway", "20% missing, with two-way effects", missing_rate=0.2, **_BOTH),
)

_INFERENCE = (
    _design(
        "hetero_unit",
        "Noise variance rises with λ_i1, X loads on f_t: bias B/N; BC removes it",
        **_HETERO_UNIT,
    ),
    _design(
        "hetero_time",
        "Noise variance rises with f_t1, X loads on λ_i: bias C/T; BC removes it",
        **_HETERO_TIME,
    ),
    _design(
        "hetero_both", "Both hetero sources: bias B/N + C/T; BC removes most of it", **_HETERO_BOTH
    ),
    _design(
        "hetero_large",
        "hetero_both at 80 × 80: bias shrinks, but not relative to the SD; BC still needed",
        n=80,
        t=80,
        **_HETERO_BOTH,
    ),
    _design(
        "hetero_miss20",
        "hetero_both, 20% missing: analytic BC corrects (Su, Wang & Wang 2025 on missing cells)",
        missing_rate=0.2,
        **_HETERO_BOTH,
    ),
    _design(
        "ar1",
        "AR(1) 0.5 in X and noise: nonrobust and HC1 SE too small; cluster covers",
        ar1=0.5,
    ),
    _design(
        "unit_trends",
        "hetero_both plus unit trends as controls, X trends with them: LS and SE fine; "
        "the corrections refuse",
        trend_group=1,
        **_TRENDS,
    ),
    _design(
        "pair_trends",
        "As unit_trends with trends per pair of units: BC removes B/N + C/T",
        trend_group=2,
        **_TRENDS,
    ),
    _design(
        "group_trends",
        "As unit_trends with trends per group of 4 units: BC removes B/N + C/T",
        trend_group=4,
        **_TRENDS,
    ),
)
_FEATURES = (
    _design(
        "weighted",
        "Cell noise varies, known precision weights: WLS beats unweighted LS",
        cell_hetero=1.5,
    ),
    _design(
        "weighted_miss20",
        "As weighted, with 20% missing cells",
        cell_hetero=1.5,
        missing_rate=0.2,
    ),
    _design(
        "dynamic",
        "Y depends on its lag (0.5): ylag is predetermined, O(1/T) bias; dynamic BC removes it",
        lag_y=0.5,
    ),
    _design(
        "mnar",
        "20% missing, bad shocks drop out more often: every estimator is biased",
        missing_rate=0.2,
        missing_on_shock=1.0,
    ),
    _design(
        "level",
        "λ and f centered at 1, so λ'f has mean 1: demeaning first is not least squares",
        factor_mean=1.0,
    ),
    _design(
        "level_miss20",
        "As level, with 20% missing cells",
        factor_mean=1.0,
        missing_rate=0.2,
    ),
)

_SOLVER = (
    _design(
        "weak_factor",
        "R = 2, second factor at 0.3 strength, near the noise: LS blends it with noise, "
        "bias about 0.4 SD, coverage about 0.88; start='best' still finds the lowest SSR",
        r=2,
        factor_strength=0.3,
    ),
    _design(
        "r_over",
        "baseline's draws, every estimator fits R = 2: LS stays consistent (Moon & Weidner "
        "2015), its RMSE and SE/SD a few percent worse; the jackknife SE is too small",
        fit_r=2,
    ),
    _design("r4", "Four factors, 60 × 60: LS converges, unbiased, and covers", n=60, t=60, r=4),
    _design(
        "unit_slopes",
        "x1's slope differs by unit (SD 0.5), fitted as N columns x1 · 1{unit}: nonrobust SEs "
        "cover x1_mean and x1_unit (pooled); HC1 runs short, cluster collapses (one cluster "
        "per slope); the corrections refuse",
        unit_slope_sd=0.5,
        additive_unit_fe=True,
    ),
)

DESIGNS: dict[str, Design] = {
    design.name: design for design in (*_CORE, *_INFERENCE, *_FEATURES, *_SOLVER)
}

SUITES: dict[str, tuple[str, ...]] = {
    # The default run: one design per thing that can go wrong, in about a minute.
    "standard": (
        "baseline",
        "strong_x",
        "k2_r2",
        "wide",
        "miss40",
        "miss20_twoway",
        "hetero_both",
        "hetero_miss20",
        "ar1",
        "unit_trends",
        "group_trends",
        "weighted_miss20",
        "dynamic",
        "mnar",
        "level",
        "level_miss20",
        "weak_factor",
        "r_over",
    ),
    "smoke": ("baseline", "twoway_fe", "miss20_twoway"),
    "core": tuple(design.name for design in _CORE),
    "inference": ("baseline", *(design.name for design in _INFERENCE)),
    "features": ("baseline", *(design.name for design in _FEATURES)),
    "solver": ("baseline", "strong_x", *(design.name for design in _SOLVER)),
    "all": tuple(DESIGNS),
}
