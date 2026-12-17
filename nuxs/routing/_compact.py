"""CUDA compaction for standalone routing and preselected training routes."""

from typing import Protocol

from torch import Tensor

from .._ops import custom_op
from ..contract import BackendUnavailableError, validate_route_slots
from . import _metadata_buffers

METADATA_MAX_EXPERTS = 0xFFFF  # The packed sort key reserves 0xFFFF for inactive routes.
METADATA_MAX_TOP_K = 1024  # Maximum number of route entries in a metadata tile.


@custom_op("nuxs::make_live_metadata", mutates_args=())
def compact_routes(
    top_scores: Tensor, selected_experts: Tensor, num_compute_experts: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Keep real IDs even at zero score; only the live prefix of each route buffer is defined."""
    validate_route_slots(top_scores, selected_experts)
    if not top_scores.is_cuda:
        raise ValueError("make_live_metadata requires CUDA scores and IDs")
    if not 0 < num_compute_experts <= METADATA_MAX_EXPERTS or not 0 < top_scores.shape[1] <= METADATA_MAX_TOP_K:
        raise ValueError(
            f"make_live_metadata requires 1..{METADATA_MAX_EXPERTS} real experts and 1..{METADATA_MAX_TOP_K} routes"
        )
    try:
        from ._metadata import metadata  # noqa: PLC0415 - CUDA dependency is optional.
    except (ImportError, OSError) as error:
        raise BackendUnavailableError("Triton metadata requires the optional CUDA/Triton environment") from error
    return metadata(top_scores.contiguous(), selected_experts.contiguous(), num_compute_experts)


compact_routes.register_fake(_metadata_buffers)


@custom_op("nuxs::masked_metadata_score_backward", mutates_args=())
def _score_backward(
    grad_compact_scores: Tensor,
    selected_experts: Tensor,
    expert_offsets: Tensor,
    token_offsets: Tensor,
    num_compute_experts: int,
) -> Tensor:
    from ._metadata import metadata_score_backward  # noqa: PLC0415 - CUDA dependency is optional.

    return metadata_score_backward(
        grad_compact_scores, selected_experts, expert_offsets, token_offsets, num_compute_experts
    )


@_score_backward.register_fake
def _score_backward_fake(
    grad_compact_scores: Tensor,
    selected_experts: Tensor,
    expert_offsets: Tensor,
    token_offsets: Tensor,
    num_compute_experts: int,
) -> Tensor:
    del expert_offsets, token_offsets, num_compute_experts
    return grad_compact_scores.new_empty(selected_experts.shape)


class MetadataContext(Protocol):
    """Saved routes for computing score gradients without reading inactive slots."""

    num_compute_experts: int
    saved_tensors: tuple[Tensor, ...]

    def set_materialize_grads(self, value: bool) -> None: ...
    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...


def _setup_context(ctx: MetadataContext, inputs: tuple[Tensor, Tensor, int], output: tuple[Tensor, ...]) -> None:
    _, selected_experts, ctx.num_compute_experts = inputs
    _, expert_offsets, _, _, _, token_offsets = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(selected_experts.contiguous(), expert_offsets, token_offsets)
    ctx.mark_non_differentiable(*output[1:])


def _backward(
    ctx: MetadataContext, grad_compact_scores: Tensor | None, *_grad_maps: None
) -> tuple[Tensor | None, None, None]:
    if grad_compact_scores is None:
        return None, None, None
    ids, expert_offsets, token_offsets = ctx.saved_tensors
    return _score_backward(grad_compact_scores, ids, expert_offsets, token_offsets, ctx.num_compute_experts), None, None


compact_routes.register_autograd(_backward, setup_context=_setup_context)
