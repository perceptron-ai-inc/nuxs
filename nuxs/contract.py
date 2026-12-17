"""Version-one tensor contract. Native dependencies are never imported here."""

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import torch
from torch import Tensor

GatedActivation = Literal["swiglu", "swiglu-tanh", "swiglu_oai", "swiglu_oai-tanh", "reglu", "geglu", "glu"]
GATED_ACTIVATIONS = get_args(GatedActivation)


class BackendUnavailableError(RuntimeError):
    """The explicitly requested implementation is not installed or executable."""


class UnsupportedProfileError(RuntimeError):
    """The implementation does not support the supplied tensor/runtime profile."""


@dataclass(frozen=True)
class NullExpertConfig:
    """Define routing over real experts and logical null slots backed by one null logit."""

    num_real_experts: int
    num_null_slots: int
    top_k: int
    score_function: Literal["softmax", "sigmoid"] = "softmax"
    route_scale: float = 1.0
    shared_expert_mode: Literal["absent", "ungated_additive", "sigmoid_gated_additive"] = "absent"
    uses_expert_bias: bool = False
    activation: GatedActivation = "swiglu"

    def __post_init__(self):
        for name in ("num_real_experts", "num_null_slots", "top_k"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.num_real_experts + self.num_null_slots:
            raise ValueError("top_k exceeds the logical expert count")
        scores = ("softmax", "sigmoid")
        if self.score_function not in scores:
            raise ValueError(f"unsupported score_function {self.score_function!r}; expected one of {scores}")
        if not math.isfinite(self.route_scale):
            raise ValueError("route_scale must be finite")
        modes = ("absent", "ungated_additive", "sigmoid_gated_additive")
        if self.shared_expert_mode not in modes:
            raise ValueError(f"unsupported shared_expert_mode {self.shared_expert_mode!r}; expected one of {modes}")
        if type(self.uses_expert_bias) is not bool:
            raise ValueError("uses_expert_bias must be boolean")
        if self.activation not in GATED_ACTIVATIONS:
            raise ValueError(f"unsupported activation {self.activation!r}; expected one of {GATED_ACTIVATIONS}")


def validate_route_slots(weights: Tensor, expert_ids: Tensor) -> None:
    """Check slot tensor metadata without inspecting device values."""
    if weights.ndim != 2 or weights.shape != expert_ids.shape:
        raise ValueError("route weights and IDs must have the same [T,K] shape")
    if not weights.is_floating_point():
        raise ValueError("route weights must be floating point")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("route IDs must be int32 or int64")
    if weights.device != expert_ids.device:
        raise ValueError("route weights and IDs must share a device")


@dataclass(frozen=True, slots=True)
class _RouteSlots:
    weights: Tensor
    expert_ids: Tensor

    def __post_init__(self) -> None:
        validate_route_slots(self.weights, self.expert_ids)


class LogicalRoutes(_RouteSlots):
    """Selected logical IDs: real `[0,E)` and null `[E,E+M)`."""

    __slots__ = ()


class ExecutionRoutes(_RouteSlots):
    """Execution slots: real `[0,E)` and inactive `-1` with zero weight."""

    __slots__ = ()


def to_execution_routes(
    routes: LogicalRoutes,
    num_real_experts: int,
    *,
    indices_dtype: torch.dtype | None = None,
    weights_dtype: torch.dtype | None = None,
) -> ExecutionRoutes:
    """Replace non-real slots with -1 and zero weight; keep real IDs even at zero weight."""
    if type(num_real_experts) is not int or num_real_experts <= 0:
        raise ValueError("num_real_experts must be a positive integer")
    if indices_dtype not in (None, torch.int32, torch.int64):
        raise ValueError("execution indices must use int32 or int64")
    real = (routes.expert_ids >= 0) & (routes.expert_ids < num_real_experts)
    weights = torch.where(real, routes.weights, 0)
    ids = torch.where(real, routes.expert_ids, -1)
    if weights_dtype is not None:
        weights = weights.to(weights_dtype)
    if indices_dtype is not None:
        ids = ids.to(indices_dtype)
    return ExecutionRoutes(weights, ids)


class RouterAuxiliaryLosses(NamedTuple):
    """Unweighted scalar objectives; the caller chooses how to combine them."""

    load_balancing_loss: Tensor
    z_loss: Tensor


class RouterStatistics(NamedTuple):
    """Selected counts and differentiable logical softmax statistics.

    Counts and probability columns align. A backend may collapse identical
    null columns: the last count is then their sum, with per-null probability.
    """

    counts: Tensor
    probabilities: Tensor
    log_partition: Tensor
    num_logical_experts: int


@dataclass(frozen=True)
class MoEOutput:
    """Expert output with optional router statistics, never losses."""

    output: Tensor
    router_statistics: RouterStatistics | None = None
