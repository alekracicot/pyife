"""pyife: interactive fixed effects for large panel and network data."""

from pyife.base import IFEEstimator
from pyife.exceptions import ConvergenceWarning
from pyife.factors import (
    ObservedFactorR2,
    factor_standard_errors,
    observed_factor_r2,
    varimax,
)
from pyife.linear import LinearIFE
from pyife.panel import DemeanInfo, PanelData, PanelSpec
from pyife.results import IFEResults
from pyife.selection import FactorSelection, select_n_factors

__all__ = [
    "ConvergenceWarning",
    "DemeanInfo",
    "FactorSelection",
    "IFEEstimator",
    "IFEResults",
    "LinearIFE",
    "ObservedFactorR2",
    "PanelData",
    "PanelSpec",
    "__version__",
    "factor_standard_errors",
    "observed_factor_r2",
    "select_n_factors",
    "varimax",
]

__version__ = "0.1.0"
