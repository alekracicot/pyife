"""Named Monte Carlo designs and the suites that group them.

Every design changes one or two things relative to ``baseline``: a balanced
40 × 40 panel with one factor, one regressor, ``beta = 1``, and a regressor
that loads on the factor (``x_loading = 1``), so ignoring the factors biases
``beta``.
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

DESIGNS: dict[str, Design] = {
    design.name: design
    for design in (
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
}

SUITES: dict[str, tuple[str, ...]] = {
    "smoke": ("baseline", "twoway_fe", "miss20_twoway"),
    "core": tuple(DESIGNS),
}
