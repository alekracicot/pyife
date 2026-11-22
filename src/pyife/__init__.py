"""pyife: interactive fixed effects for large panel and network data."""

from pyife.data import PanelData, PanelSpec
from pyife.estimators.base import IFEEstimator, IFEResults

__all__ = [
    "IFEEstimator",
    "IFEResults",
    "PanelData",
    "PanelSpec",
    "__version__",
]

__version__ = "0.1.0"
