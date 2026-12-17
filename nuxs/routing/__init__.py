"""Explicit compressed CUDA routing and fixed-capacity live-prefix metadata."""

from enum import StrEnum
from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from .._ops import Function
from ..contract import (
    BackendUnavailableError,
    LogicalRoutes,
    NullExpertConfig,
    UnsupportedProfileError,
    validate_route_slots,
)
from ..reference import _validate_logits, route_reference


class LiveRouteMetadata(NamedTuple):
    """Fixed-capacity route buffers; offsets end at the live extent, not capacity."""

    compact_scores: Tensor
    expert_offsets: Tensor
    gather_indices: Tensor
    scatter_indices: Tensor
    reverse_scatter: Tensor
    token_offsets: Tensor


_MAX_TRITON_EXPERTS = 1024
_MAX_TRITON_TOP_K = 64
_MAX_SIGNED_INT32 = (1 << 31) - 1


class RoutingBackend(StrEnum):
    """Explicit choice between the CUDA selector and the Torch reference."""

    TRITON = "triton"
    REFERENCE = "reference"


class _RouteContext(Protocol):
    saved_tensors: tuple[Tensor, Tensor, Tensor]
    config: NullExpertConfig

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...


class _Route(Function):
    @staticmethod
    def forward(
        ctx: _RouteContext, logits: Tensor, expert_bias: Tensor | None, config: NullExpertConfig
    ) -> tuple[Tensor, Tensor]:
        try:
            from ._triton import select  # noqa: PLC0415 - CUDA dependency is optional.
        except (ImportError, OSError) as error:
            raise BackendUnavailableError("Triton routing requires the optional CUDA/Triton environment") from error
        weights, ids = select(logits, config, expert_bias)
        ctx.save_for_backward(logits, weights, ids)
        ctx.config = config
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx: _RouteContext, *grad_outputs: Tensor | None) -> tuple[Tensor, None, None]:
        grad_weights, _ = grad_outputs
        logits, weights, ids = ctx.saved_tensors
        if grad_weights is None:
            return torch.zeros_like(logits), None, None
        from ._triton import select_vjp  # noqa: PLC0415 - CUDA dependency is optional.

        return select_vjp(grad_weights, logits, weights, ids, ctx.config), None, None


def validate_geometry(config: NullExpertConfig) -> None:
    """Check the Triton selector limits without importing Triton or allocating buffers."""
    if (
        config.num_real_experts > _MAX_TRITON_EXPERTS
        or config.top_k > _MAX_TRITON_TOP_K
        or config.num_real_experts + config.num_null_slots > _MAX_SIGNED_INT32
    ):
        raise UnsupportedProfileError("triton routing requires E<=1024, K<=64 and int32 logical IDs")


def route(
    logits: Tensor,
    config: NullExpertConfig,
    expert_bias: Tensor | None = None,
    *,
    backend: RoutingBackend | str = RoutingBackend.TRITON,
) -> LogicalRoutes:
    """Select exactly K logical IDs without allocating M null copies on CUDA.

    Selection is nondifferentiable; bias receives no task gradient. Native VJP
    is first-order; use the explicit reference for higher-order derivatives.
    Finite logits/bias are a caller precondition; no host sync occurs here.
    """
    try:
        selected = RoutingBackend(backend)
    except ValueError as error:
        raise UnsupportedProfileError(f"unknown routing backend: {backend}") from error
    match selected:
        case RoutingBackend.REFERENCE:
            return route_reference(logits, config, expert_bias)
        case RoutingBackend.TRITON:
            _validate_logits(logits, config, expert_bias)
            validate_geometry(config)
            if not logits.is_cuda:
                raise BackendUnavailableError("Triton routing requires CUDA; select reference explicitly for CPU")
            if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise UnsupportedProfileError("triton routing supports FP16/BF16/FP32 logits")
            weights, expert_ids = _Route.apply(logits, expert_bias, config)
            return LogicalRoutes(weights=weights, expert_ids=expert_ids)


def _metadata_buffers(
    top_scores: Tensor, selected_experts: Tensor, num_compute_experts: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Allocate fixed capacity without consulting the number of live routes."""
    capacity = selected_experts.numel()
    return (
        top_scores.new_empty((capacity,)),
        selected_experts.new_empty((num_compute_experts + 1,), dtype=torch.int32),
        selected_experts.new_empty((capacity,), dtype=torch.int32),
        selected_experts.new_empty((capacity,), dtype=torch.int32),
        selected_experts.new_empty((capacity,), dtype=torch.int32),
        selected_experts.new_empty((selected_experts.shape[0] + 1,), dtype=torch.int32),
    )


def _cpu_metadata(weights: Tensor, ids: Tensor, e: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    buffers = _metadata_buffers(weights, ids, e)
    compact, expert_offsets, gather, scatter, reverse, token_offsets = buffers
    t, k = ids.shape
    flat_ids = ids.reshape(-1)
    valid = (flat_ids >= 0) & (flat_ids < e)
    entries = torch.nonzero(valid).flatten()
    live_ids = flat_ids[entries].long()
    ordering = live_ids.argsort(stable=True)
    expert_offsets[0] = token_offsets[0] = 0
    torch.cumsum(torch.bincount(live_ids, minlength=e), 0, dtype=torch.int32, out=expert_offsets[1:])
    torch.cumsum(valid.reshape(t, k).sum(-1), 0, dtype=torch.int32, out=token_offsets[1:])
    # Only the prefix is defined. Invert the stable grouping without sorting again.
    live = entries.numel()
    compact[:live] = weights.reshape(-1)[entries]
    gather[:live] = entries[ordering] // k
    scatter[:live] = ordering
    reverse[ordering] = torch.arange(live, dtype=torch.int32, device=ids.device)
    return buffers


def make_live_metadata(weights: Tensor, expert_ids: Tensor, num_real_experts: int) -> LiveRouteMetadata:
    """Return compact scores, expert offsets, gather, scatter, reverse, token offsets.

    compact is in token/slot order; gather maps expert-grouped rows to tokens;
    scatter maps grouped rows to compact rows; reverse is its live inverse.
    All capacity buffers have length T*K but only [0,A) is defined, with
    A=expert_offsets[E]=token_offsets[T]. Real-ID zero scores are included.
    """
    validate_route_slots(weights, expert_ids)
    if type(num_real_experts) is not int or num_real_experts <= 0:
        raise ValueError("num_real_experts must be positive")
    if weights.shape[1] == 0:
        raise ValueError("metadata requires K>=1")
    if weights.device.type == "cpu":
        return LiveRouteMetadata(*_cpu_metadata(weights, expert_ids, num_real_experts))
    if not weights.is_cuda:
        raise UnsupportedProfileError("metadata supports CPU or CUDA only")
    if (
        num_real_experts > _MAX_TRITON_EXPERTS
        or expert_ids.shape[1] > _MAX_TRITON_TOP_K
        or expert_ids.numel() > _MAX_SIGNED_INT32
    ):
        raise UnsupportedProfileError("native metadata requires E<=1024, K<=64, capacity<=int32")
    from ._compact import compact_routes  # noqa: PLC0415 - register native ops only for CUDA.

    return LiveRouteMetadata(*compact_routes(weights, expert_ids.contiguous(), num_real_experts))


__all__ = ["LiveRouteMetadata", "RoutingBackend", "make_live_metadata", "route", "validate_geometry"]
