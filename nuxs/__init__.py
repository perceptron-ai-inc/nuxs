"""Collapsed-null expert systems: pure Torch core, explicitly selected native backends."""

from .contract import (
    GATED_ACTIVATIONS,
    BackendUnavailableError,
    ExecutionRoutes,
    GatedActivation,
    LogicalRoutes,
    MoEOutput,
    NullExpertConfig,
    RouterAuxiliaryLosses,
    RouterStatistics,
    UnsupportedProfileError,
    to_execution_routes,
)
from .initialization import (
    CalibrationResult,
    fit_calibrated_null_row,
    mean_null_row,
    quantile_null_row,
    route_statistics,
    scaled_min_null_row,
)
from .reference import SharedExpert, gated_experts, route_reference
from .routing.auxiliary import auxiliary_losses, auxiliary_losses_from_statistics

__all__ = [
    "GATED_ACTIVATIONS",
    "BackendUnavailableError",
    "CalibrationResult",
    "ExecutionRoutes",
    "GatedActivation",
    "LogicalRoutes",
    "MoEOutput",
    "NullExpertConfig",
    "RouterAuxiliaryLosses",
    "RouterStatistics",
    "SharedExpert",
    "UnsupportedProfileError",
    "auxiliary_losses",
    "auxiliary_losses_from_statistics",
    "fit_calibrated_null_row",
    "gated_experts",
    "mean_null_row",
    "quantile_null_row",
    "route_reference",
    "route_statistics",
    "scaled_min_null_row",
    "to_execution_routes",
]
