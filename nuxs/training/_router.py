"""Fused router, live-route metadata, and their autograd operators."""

from functools import cache
from types import SimpleNamespace
from typing import NamedTuple, Protocol

import torch
from torch.nn import functional as F

from .._ops import custom_op
from ..routing import LiveRouteMetadata, _metadata_buffers
from ..routing._compact import METADATA_MAX_EXPERTS, METADATA_MAX_TOP_K, MetadataContext
from .constants import ROUTER_ALIGNMENT, ROUTER_WARPS, SCORE_BLOCK_SIZE


# SonicMoE and QuACK: Dao-AILab, Apache-2.0.
@cache
def _triton_kernels():
    """Define the device kernels once, without importing Triton on the reference path."""
    import triton
    import triton.language as tl

    @triton.jit
    def _aligned_null_router_forward_kernel(
        real_logits_ptr,
        null_logits_ptr,
        real_topk_indices_ptr,
        top_scores_ptr,
        selected_experts_ptr,
        partial_sum_ptr,
        null_partial_sum_ptr,
        physical_probs_ptr,
        log_z_ptr,
        tokens,
        num_tiles,
        stride_logits,
        stride_null_logits,
        num_compute_experts: tl.constexpr,
        num_null_experts: tl.constexpr,
        top_k: tl.constexpr,
        collect_auxiliary: tl.constexpr,
        block_experts: tl.constexpr,
        block_top_k: tl.constexpr,
        block_tokens: tl.constexpr,
        tokens_per_tile: tl.constexpr,
    ):
        tile = tl.program_id(0)
        expert_offsets = tl.arange(0, block_experts)
        real_mask = expert_offsets < num_compute_experts
        route_offsets = tl.arange(0, block_top_k)
        route_mask = route_offsets < top_k
        tile_counts = tl.zeros([block_experts], tl.int32)
        # Auxiliary probabilities span all experts, so they may take several passes per tile.
        # A runtime limit skips empty passes on the last tile. It also keeps the compiler
        # from specializing the loop on a fixed trip count, which can keep more values live
        # at once. On SM90 the fixed bound took 166 registers/thread vs. 114 here, so only
        # one CTA could fit in an SM's register file.
        for token_start in range(0, tl.minimum(tokens - tile * tokens_per_tile, tokens_per_tile), block_tokens):
            token = tile * tokens_per_tile + token_start + tl.arange(0, block_tokens)
            token_mask = token < tokens
            null_logit = tl.load(null_logits_ptr + token * stride_null_logits, mask=token_mask, other=0.0).to(
                tl.float32
            )
            real_topk_indices = tl.load(
                real_topk_indices_ptr + token[:, None] * top_k + route_offsets[None, :],
                mask=token_mask[:, None] & route_mask[None, :],
                other=0,
            )
            selected_logits = tl.full([block_tokens, block_top_k], -float("inf"), tl.float32)
            selected_ids = tl.zeros([block_tokens, block_top_k], tl.int32)
            real_position = tl.zeros([block_tokens], tl.int32)
            null_position = tl.zeros([block_tokens], tl.int32)
            for route_index in tl.static_range(0, top_k):
                real_candidate_id = tl.sum(
                    tl.where(route_offsets[None, :] == real_position[:, None], real_topk_indices, 0), axis=1
                )
                real_available = real_position < top_k
                real_candidate_logit = tl.load(
                    real_logits_ptr + token * stride_logits + real_candidate_id,
                    mask=token_mask & real_available,
                    other=-float("inf"),
                ).to(tl.float32)
                null_available = null_position < num_null_experts
                choose_real = real_available & (~null_available | (real_candidate_logit >= null_logit))
                selected_logit = tl.where(choose_real, real_candidate_logit, null_logit)
                selected_id = tl.where(choose_real, real_candidate_id, num_compute_experts + null_position)
                selected_logits = tl.where(
                    route_offsets[None, :] == route_index, selected_logit[:, None], selected_logits
                )
                selected_ids = tl.where(route_offsets[None, :] == route_index, selected_id[:, None], selected_ids)
                real_position += choose_real.to(tl.int32)
                null_position += (~choose_real).to(tl.int32)

            entry_mask = token_mask[:, None] & route_mask[None, :]
            selected_real = entry_mask & (selected_ids < num_compute_experts)
            selected_real_max = tl.max(tl.where(selected_real, selected_logits, -float("inf")), axis=1)
            has_real_route = tl.sum(selected_real.to(tl.int32), axis=1) > 0
            selected_real_max = tl.where(has_real_route, selected_real_max, 0.0)
            selected_exp = tl.where(selected_real, tl.exp(selected_logits - selected_real_max[:, None]), 0.0)
            selected_mass = tl.sum(selected_exp, axis=1)
            selected_scores = tl.where(selected_real, selected_exp / tl.maximum(selected_mass[:, None], 1e-20), 0.0)
            route_positions = token[:, None] * top_k + route_offsets[None, :]
            tl.store(top_scores_ptr + route_positions, selected_scores, mask=entry_mask)
            tl.store(selected_experts_ptr + route_positions, selected_ids, mask=entry_mask)
            flat_real = tl.reshape(selected_real, [block_tokens * block_top_k])
            flat_ids = tl.reshape(tl.where(selected_real, selected_ids, 0), [block_tokens * block_top_k])
            tile_counts += tl.histogram(flat_ids, block_experts, mask=flat_real)

            if collect_auxiliary:
                real_logits = tl.load(
                    real_logits_ptr + token[:, None] * stride_logits + expert_offsets[None, :],
                    mask=token_mask[:, None] & real_mask[None, :],
                    other=-float("inf"),
                ).to(tl.float32)
                real_max = tl.max(tl.where(real_mask[None, :], real_logits, -float("inf")), axis=1)
                logical_max = tl.maximum(real_max, null_logit)
                real_exp = tl.where(real_mask[None, :], tl.exp(real_logits - logical_max[:, None]), 0.0)
                null_exp = tl.exp(null_logit - logical_max)
                logical_mass = tl.sum(real_exp, axis=1) + num_null_experts * null_exp
                physical_probs = tl.where(real_mask[None, :], real_exp / logical_mass[:, None], 0.0)
                tl.store(
                    physical_probs_ptr + token[:, None] * (num_compute_experts + 1) + expert_offsets[None, :],
                    physical_probs,
                    mask=token_mask[:, None] & real_mask[None, :],
                )
                tl.store(
                    physical_probs_ptr + token * (num_compute_experts + 1) + num_compute_experts,
                    null_exp / logical_mass,
                    mask=token_mask,
                )
                tl.store(log_z_ptr + token, logical_max + tl.log(logical_mass), mask=token_mask)

        # Each CTA owns one histogram column, so no global counter initialization races.
        tl.store(partial_sum_ptr + expert_offsets * num_tiles + tile, tile_counts, mask=real_mask)
        tile_routes = tl.minimum(tokens - tile * tokens_per_tile, tokens_per_tile) * top_k
        tl.store(null_partial_sum_ptr + tile, tile_routes - tl.sum(tile_counts, axis=0))

    @triton.jit
    def _scale_live_scores_kernel(
        source, dest, offsets, stride, E: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = index < tl.load(offsets + E)
        value = tl.load(source + index * stride, mask=live, other=0.0)
        tl.store(dest + index, value * SCALE, mask=live)

    return SimpleNamespace(
        router_forward=_aligned_null_router_forward_kernel,
        router_backward=_make_router_backward_kernel(),
        scale_scores=_scale_live_scores_kernel,
    )


def _make_router_backward_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _aligned_null_router_backward_kernel(
        grad_top_scores_ptr,
        grad_compact_scores_ptr,
        token_offsets_ptr,
        grad_physical_probs_ptr,
        grad_log_z_ptr,
        top_scores_ptr,
        selected_experts_ptr,
        physical_probs_ptr,
        grad_real_logits_ptr,
        grad_null_logits_ptr,
        stride_grad_real_logits,
        stride_grad_scores_token,
        stride_grad_scores_route,
        stride_grad_compact_scores,
        stride_grad_probs_token,
        stride_grad_probs_expert,
        stride_grad_log_z,
        num_compute_experts: tl.constexpr,
        num_null_experts: tl.constexpr,
        top_k: tl.constexpr,
        block_experts: tl.constexpr,
        block_top_k: tl.constexpr,
        has_top_score_grad: tl.constexpr,
        has_compact_score_grad: tl.constexpr,
        has_prob_grad: tl.constexpr,
        has_log_z_grad: tl.constexpr,
    ):
        token = tl.program_id(0)
        expert_offsets = tl.arange(0, block_experts)
        real_mask = expert_offsets < num_compute_experts
        grad_real_logits = tl.full([block_experts], 0.0, tl.float32)
        grad_null_logit = tl.full((), 0.0, tl.float32)
        if has_prob_grad or has_log_z_grad:
            prob_row = physical_probs_ptr + token * (num_compute_experts + 1)
            physical_probs = tl.load(prob_row + expert_offsets, mask=real_mask, other=0.0).to(tl.float32)
            null_prob = tl.load(prob_row + num_compute_experts).to(tl.float32)
            if has_prob_grad:
                grad_prob_row = grad_physical_probs_ptr + token * stride_grad_probs_token
                grad_probs = tl.load(
                    grad_prob_row + expert_offsets * stride_grad_probs_expert, mask=real_mask, other=0.0
                ).to(tl.float32)
                grad_null_prob = tl.load(grad_prob_row + num_compute_experts * stride_grad_probs_expert).to(tl.float32)
                prob_grad_dot = tl.sum(tl.where(real_mask, physical_probs * grad_probs, 0.0), axis=0)
                prob_grad_dot += null_prob * grad_null_prob
                grad_real_logits = tl.where(real_mask, physical_probs * (grad_probs - prob_grad_dot), 0.0)
                grad_null_logit = null_prob * grad_null_prob - num_null_experts * null_prob * prob_grad_dot
            if has_log_z_grad:
                grad_z = tl.load(grad_log_z_ptr + token * stride_grad_log_z).to(tl.float32)
                grad_real_logits += tl.where(real_mask, grad_z * physical_probs, 0.0)
                grad_null_logit += grad_z * num_null_experts * null_prob

        # A globally normalized singleton has constant weight 1. Auxiliary
        # gradients above still apply, even when no task-side score work is needed.
        if top_k > 1 and (has_top_score_grad or has_compact_score_grad):
            route_offsets = tl.arange(0, block_top_k)
            route_mask = route_offsets < top_k
            route_positions = token * top_k + route_offsets
            # Dense-only consumers retain their original ID-based count/load path.
            if has_compact_score_grad:
                compact_start = tl.load(token_offsets_ptr + token)
                real_survivors = tl.load(token_offsets_ptr + token + 1) - compact_start
            else:
                selected_ids = tl.load(
                    selected_experts_ptr + route_positions,
                    mask=route_mask,
                    other=num_compute_experts,
                )
                selected_real = route_mask & (selected_ids >= 0) & (selected_ids < num_compute_experts)
                real_survivors = tl.sum(selected_real.to(tl.int32), axis=0)

            if real_survivors > 1:
                if has_compact_score_grad:
                    selected_ids = tl.load(
                        selected_experts_ptr + route_positions,
                        mask=route_mask,
                        other=num_compute_experts,
                    )
                    selected_real = route_mask & (selected_ids >= 0) & (selected_ids < num_compute_experts)
                selected_scores = tl.load(top_scores_ptr + route_positions, mask=route_mask, other=0.0).to(tl.float32)
                grad_selected_scores = tl.full([block_top_k], 0.0, tl.float32)
                if has_top_score_grad:
                    grad_row_ptr = grad_top_scores_ptr + token * stride_grad_scores_token
                    grad_selected_scores = tl.load(
                        grad_row_ptr + route_offsets * stride_grad_scores_route,
                        mask=route_mask,
                        other=0.0,
                    ).to(tl.float32)
                if has_compact_score_grad:
                    local_real_prefix = tl.cumsum(selected_real.to(tl.int32), axis=0)
                    compact_positions = compact_start + local_real_prefix - 1
                    grad_selected_scores += tl.load(
                        grad_compact_scores_ptr + compact_positions * stride_grad_compact_scores,
                        mask=selected_real,
                        other=0.0,
                    ).to(tl.float32)
                selected_grad_dot = tl.sum(
                    tl.where(selected_real, selected_scores * grad_selected_scores, 0.0),
                    axis=0,
                )
                selected_logit_grads = tl.where(
                    selected_real,
                    selected_scores * (grad_selected_scores - selected_grad_dot),
                    0.0,
                )
                for route_index in tl.static_range(0, top_k):
                    route_id = tl.sum(tl.where(route_offsets == route_index, selected_ids, 0))
                    route_grad = tl.sum(tl.where(route_offsets == route_index, selected_logit_grads, 0.0))
                    grad_real_logits += tl.where(expert_offsets == route_id, route_grad, 0.0)

        tl.store(
            grad_real_logits_ptr + token * stride_grad_real_logits + expert_offsets,
            grad_real_logits,
            mask=real_mask,
        )
        tl.store(grad_null_logits_ptr + token, grad_null_logit)

    return _aligned_null_router_backward_kernel


def _run_aligned_router_forward(
    real_logits: torch.Tensor,
    null_logits: torch.Tensor,
    real_topk_indices: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    collect_auxiliary: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton

    from ..routing._metadata import aux_pass_tokens, reduce_histogram, route_tile_tokens

    tokens = real_logits.shape[0]
    device = real_logits.device
    top_scores = torch.empty(tokens, top_k, dtype=torch.float32, device=device)
    selected_experts = torch.empty(tokens, top_k, dtype=torch.int32, device=device)
    physical_probs = torch.empty(
        (tokens, num_compute_experts + 1) if collect_auxiliary else (0,), dtype=torch.float32, device=device
    )
    log_z = torch.empty(tokens if collect_auxiliary else 0, dtype=torch.float32, device=device)
    block_experts = triton.next_power_of_2(num_compute_experts)
    block_top_k = triton.next_power_of_2(top_k)
    tokens_per_tile = route_tile_tokens(tokens, block_top_k, block_experts)
    num_tiles = triton.cdiv(tokens, tokens_per_tile)
    partial_sum = torch.empty(num_compute_experts, num_tiles, dtype=torch.int32, device=device)
    null_partial_sum = torch.empty(num_tiles, dtype=torch.int32, device=device)
    # Without auxiliary outputs one pass covers the tile.
    block_tokens = min(tokens_per_tile, aux_pass_tokens(block_experts)) if collect_auxiliary else tokens_per_tile
    _triton_kernels().router_forward[(num_tiles,)](
        real_logits,
        null_logits,
        real_topk_indices,
        top_scores,
        selected_experts,
        partial_sum,
        null_partial_sum,
        physical_probs,
        log_z,
        tokens,
        num_tiles,
        real_logits.stride(0),
        null_logits.stride(0),
        num_compute_experts=num_compute_experts,
        num_null_experts=num_null_experts,
        top_k=top_k,
        collect_auxiliary=collect_auxiliary,
        block_experts=block_experts,
        block_top_k=block_top_k,
        block_tokens=block_tokens,
        tokens_per_tile=tokens_per_tile,
        num_warps=ROUTER_WARPS,
    )
    physical_counts = reduce_histogram(partial_sum, null_partial_sum)
    return top_scores, selected_experts, physical_counts, physical_probs, log_z, partial_sum, null_partial_sum


def _logit_grad_buffers(
    reference: torch.Tensor, tokens: int, num_compute_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return reference.new_empty((tokens, num_compute_experts)), reference.new_empty((tokens,))


@custom_op("nuxs::aligned_router_backward", mutates_args=())
def _aligned_router_backward(
    grad_top_scores: torch.Tensor | None,
    grad_physical_probs: torch.Tensor | None,
    grad_log_z: torch.Tensor | None,
    top_scores: torch.Tensor,
    selected_experts: torch.Tensor,
    physical_probs: torch.Tensor,
    reference: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    grad_compact_scores: torch.Tensor | None = None,
    token_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate the requested score and auxiliary VJPs at the physical logits."""
    import triton

    if grad_compact_scores is not None and token_offsets is None:
        raise ValueError("compact score gradients require source token offsets")
    tokens = top_scores.shape[0]
    grad_real_logits, grad_null_logits = _logit_grad_buffers(reference, tokens, num_compute_experts)
    if tokens == 0:
        return grad_real_logits, grad_null_logits
    _triton_kernels().router_backward[(tokens,)](
        grad_top_scores,
        grad_compact_scores,
        token_offsets if grad_compact_scores is not None else None,
        grad_physical_probs,
        grad_log_z,
        top_scores,
        selected_experts,
        physical_probs,
        grad_real_logits,
        grad_null_logits,
        grad_real_logits.stride(0),
        grad_top_scores.stride(0) if grad_top_scores is not None else 0,
        grad_top_scores.stride(1) if grad_top_scores is not None else 0,
        grad_compact_scores.stride(0) if grad_compact_scores is not None else 0,
        grad_physical_probs.stride(0) if grad_physical_probs is not None else 0,
        grad_physical_probs.stride(1) if grad_physical_probs is not None else 0,
        grad_log_z.stride(0) if grad_log_z is not None else 0,
        num_compute_experts=num_compute_experts,
        num_null_experts=num_null_experts,
        top_k=top_k,
        block_experts=triton.next_power_of_2(num_compute_experts),
        block_top_k=triton.next_power_of_2(top_k),
        has_top_score_grad=grad_top_scores is not None,
        has_compact_score_grad=grad_compact_scores is not None,
        has_prob_grad=grad_physical_probs is not None,
        has_log_z_grad=grad_log_z is not None,
        num_warps=ROUTER_WARPS,
    )
    return grad_real_logits, grad_null_logits


@_aligned_router_backward.register_fake
def _aligned_router_backward_fake(
    grad_top_scores: torch.Tensor | None,
    grad_physical_probs: torch.Tensor | None,
    grad_log_z: torch.Tensor | None,
    top_scores: torch.Tensor,
    selected_experts: torch.Tensor,
    physical_probs: torch.Tensor,
    reference: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    grad_compact_scores: torch.Tensor | None = None,
    token_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _logit_grad_buffers(reference, top_scores.shape[0], num_compute_experts)


class _RouteContext(MetadataContext, Protocol):
    num_null_experts: int
    top_k: int


class RoutingResult(NamedTuple):
    """Named view of the flat tensors returned by the fused routing operator."""

    aligned_logits: torch.Tensor
    top_scores: torch.Tensor
    compact_scores: torch.Tensor
    selected_experts: torch.Tensor
    physical_counts: torch.Tensor
    physical_probs: torch.Tensor
    log_z: torch.Tensor
    expert_offsets: torch.Tensor
    gather_indices: torch.Tensor
    scatter_indices: torch.Tensor
    reverse_scatter: torch.Tensor
    token_offsets: torch.Tensor

    def live_metadata(self, route_scale: float) -> LiveRouteMetadata:
        scores = self.compact_scores
        if route_scale != 1.0:
            scores = scale_live_scores(scores, self.expert_offsets, route_scale)
        return LiveRouteMetadata(
            scores,
            self.expert_offsets,
            self.gather_indices,
            self.scatter_indices,
            self.reverse_scatter,
            self.token_offsets,
        )


def route(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    collect_auxiliary: bool = True,
) -> RoutingResult:
    return RoutingResult(*_route(x, router_weight, num_compute_experts, num_null_experts, top_k, collect_auxiliary))


def _aligned_router_rows(num_compute_experts: int) -> int:
    # Include the physical null logit, then pad each token's logits to whole BF16 vectors.
    physical_rows = num_compute_experts + 1
    return physical_rows + (-physical_rows % ROUTER_ALIGNMENT)


# PyTorch infers the operator schema from a fixed-length tuple, not the named view.
_RouteOutputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@custom_op("nuxs::routing", mutates_args=())
def _route(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    collect_auxiliary: bool = True,
) -> _RouteOutputs:
    """Route with analytical logical nulls and optional auxiliary statistics."""
    from ..routing._metadata import metadata
    from ._topk import run_strided_topk

    if not x.is_cuda or x.dim() != 2:
        raise ValueError("x must be a two-dimensional CUDA tensor")
    if router_weight.shape != (num_compute_experts + 1, x.shape[1]):
        raise ValueError("router_weight must contain aligned real rows followed by one physical null row")
    if (
        not 0 < top_k <= min(num_compute_experts, METADATA_MAX_TOP_K)
        or num_compute_experts > METADATA_MAX_EXPERTS
        or num_null_experts < 0
    ):
        raise ValueError(
            f"route requires 1..{METADATA_MAX_EXPERTS} real experts, nonnegative null multiplicity and valid top_k"
        )
    if x.shape[0] == 0:
        return _route_buffers(x, router_weight, num_compute_experts, num_null_experts, top_k, collect_auxiliary)

    # Compute the null scalar in the aligned router GEMM rather than widening
    # the projection to the specialization-breaking E+1 shape.
    aligned_rows = _aligned_router_rows(num_compute_experts)
    physical_rows = num_compute_experts + 1
    aligned_weight = F.pad(router_weight, (0, 0, 0, aligned_rows - physical_rows))
    aligned_logits = F.linear(x, aligned_weight)
    real_logits = aligned_logits[:, :num_compute_experts]
    null_logits = aligned_logits[:, num_compute_experts]
    real_topk_indices = run_strided_topk(real_logits, top_k)
    top_scores, selected_experts, physical_counts, physical_probs, log_z, partial_sum, null_partial_sum = (
        _run_aligned_router_forward(
            real_logits,
            null_logits,
            real_topk_indices,
            num_compute_experts,
            num_null_experts,
            top_k,
            collect_auxiliary,
        )
    )
    compact_scores, expert_offsets, gather_indices, scatter_indices, reverse_scatter, token_offsets = metadata(
        top_scores, selected_experts, num_compute_experts, histogram=(physical_counts, partial_sum, null_partial_sum)
    )
    return (
        aligned_logits,
        top_scores,
        compact_scores,
        selected_experts,
        physical_counts,
        physical_probs,
        log_z,
        expert_offsets,
        gather_indices,
        scatter_indices,
        reverse_scatter,
        token_offsets,
    )


def _route_buffers(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    num_compute_experts: int,
    num_null_experts: int,
    top_k: int,
    collect_auxiliary: bool = True,
) -> _RouteOutputs:
    """Supply the layout for fake tensors and zero the counts and offsets for empty batches."""
    tokens = x.shape[0]
    device = x.device
    physical_rows = num_compute_experts + 1
    aligned_rows = _aligned_router_rows(num_compute_experts)
    scores = x.new_empty((tokens, top_k), dtype=torch.float32)
    ids = x.new_empty((tokens, top_k), dtype=torch.int32)
    compact, offsets, gather, scatter, reverse, token_offsets = _metadata_buffers(scores, ids, num_compute_experts)
    return (
        torch.empty(tokens, aligned_rows, dtype=x.dtype, device=device),
        scores,
        compact,
        ids,
        torch.zeros(physical_rows, dtype=torch.int32, device=device),
        torch.empty((tokens, physical_rows) if collect_auxiliary else (0,), dtype=torch.float32, device=device),
        torch.empty(tokens if collect_auxiliary else 0, dtype=torch.float32, device=device),
        offsets.zero_(),
        gather,
        scatter,
        reverse,
        token_offsets.zero_(),
    )


_route.register_fake(_route_buffers)


def _route_setup_context(
    ctx: _RouteContext,
    inputs: tuple[torch.Tensor, torch.Tensor, int, int, int, bool],
    output: tuple[torch.Tensor, ...],
) -> None:
    x, router_weight, num_compute_experts, num_null_experts, top_k, collect_auxiliary = inputs
    routed = RoutingResult(*output)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        x,
        router_weight,
        routed.top_scores,
        routed.selected_experts,
        routed.physical_probs,
        routed.token_offsets,
    )
    ctx.num_compute_experts = num_compute_experts
    ctx.num_null_experts = num_null_experts
    ctx.top_k = top_k
    ctx.mark_non_differentiable(
        routed.selected_experts,
        routed.physical_counts,
        routed.expert_offsets,
        routed.gather_indices,
        routed.scatter_indices,
        routed.reverse_scatter,
        routed.token_offsets,
        *((routed.physical_probs, routed.log_z) if not collect_auxiliary else ()),
    )


def _route_backward(
    ctx: _RouteContext,
    grad_aligned_logits: torch.Tensor | None,
    grad_top_scores: torch.Tensor | None,
    grad_compact_scores: torch.Tensor | None,
    _grad_selected_experts: None,
    _grad_physical_counts: None,
    grad_physical_probs: torch.Tensor | None,
    grad_log_z: torch.Tensor | None,
    *_grad_metadata: None,
) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
    x, router_weight, top_scores, selected_experts, physical_probs, token_offsets = ctx.saved_tensors
    routing_grad_real_logits, grad_null_logits = _aligned_router_backward(
        grad_top_scores,
        grad_physical_probs,
        grad_log_z,
        top_scores,
        selected_experts,
        physical_probs,
        x,
        ctx.num_compute_experts,
        ctx.num_null_experts,
        ctx.top_k,
        grad_compact_scores=grad_compact_scores,
        token_offsets=token_offsets,
    )
    if grad_aligned_logits is not None:
        routing_grad_real_logits = routing_grad_real_logits + grad_aligned_logits[:, : ctx.num_compute_experts]
        grad_null_logits = grad_null_logits + grad_aligned_logits[:, ctx.num_compute_experts]
    real_weight = router_weight[: ctx.num_compute_experts]
    grad_x = routing_grad_real_logits.matmul(real_weight)
    grad_x = grad_x + grad_null_logits.unsqueeze(1) * router_weight[ctx.num_compute_experts].unsqueeze(0)
    grad_real_weight = routing_grad_real_logits.transpose(0, 1).matmul(x)
    grad_null_weight = grad_null_logits.unsqueeze(0).matmul(x)
    grad_router_weight = torch.cat((grad_real_weight, grad_null_weight), dim=0)
    return grad_x, grad_router_weight, None, None, None, None


_route.register_autograd(
    _route_backward,
    setup_context=_route_setup_context,
)


@custom_op("nuxs::scale_live_scores", mutates_args=())
def scale_live_scores(scores: torch.Tensor, expert_offsets: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale only [0,A); the capacity suffix remains unread and undefined."""
    import triton

    out = torch.empty_like(scores)
    if scores.numel():
        with torch.cuda.device(scores.device):
            _triton_kernels().scale_scores[(triton.cdiv(scores.numel(), SCORE_BLOCK_SIZE),)](
                scores,
                out,
                expert_offsets,
                scores.stride(0),
                expert_offsets.numel() - 1,
                scale,
                SCORE_BLOCK_SIZE,
            )
    return out


@scale_live_scores.register_fake
def _scale_live_scores_fake(scores: torch.Tensor, expert_offsets: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(scores)


class _ScaleContext(Protocol):
    """Save the forward scale and offsets so backward rescales only the live score prefix."""

    scale: float
    saved_tensors: tuple[torch.Tensor]

    def save_for_backward(self, offsets: torch.Tensor) -> None: ...


def _scale_live_scores_setup(
    ctx: _ScaleContext, inputs: tuple[torch.Tensor, torch.Tensor, float], output: torch.Tensor
) -> None:
    _, offsets, ctx.scale = inputs
    ctx.save_for_backward(offsets)


def _scale_live_scores_backward(ctx: _ScaleContext, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
    (offsets,) = ctx.saved_tensors
    return scale_live_scores(grad, offsets, ctx.scale), None, None


scale_live_scores.register_autograd(_scale_live_scores_backward, setup_context=_scale_live_scores_setup)
