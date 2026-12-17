# Routing metadata adapted from Dao-AILab/sonic-moe (3a03559), Apache-2.0.
# Copyright (c) 2026, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# The keyed scan comes from Triton's bitmatrix.py (434aecb), MIT. See THIRD_PARTY_NOTICES.md.
# Akshat Shrivastava and Philipp Guevorguian adapted the kernels to compact real routes and count nulls.

"""Shared Triton live-prefix metadata for standalone routing and fused training."""

import torch
import triton
import triton.language as tl

from . import _metadata_buffers

# Routing and metadata CTAs per call. On an H100, 128, 256 and 512 stayed within 1% of each other
# across E16-512 and K1-16; re-sweep on other GPUs.
_ROUTE_TARGET_TILES = 256


def aux_pass_tokens(block_experts: int) -> int:
    """Tokens per auxiliary pass; dense auxiliary rows cap a pass at about 4096 elements."""
    return min(16, max(1, 4096 // block_experts))


def route_tile_tokens(tokens: int, block_top_k: int, block_experts: int) -> int:
    """Power-of-two tokens per routing/metadata CTA, shared by the router and metadata kernels."""
    wanted = triton.next_power_of_2(max(1, triton.cdiv(tokens, _ROUTE_TARGET_TILES)))
    # At least 32 route lanes per CTA, but never a floor wider than one auxiliary pass: a 32-token
    # floor at K=1 cost two to four serial passes. At most 1024 lanes.
    return min(1024 // block_top_k, max(wanted, min(32 // block_top_k, aux_pass_tokens(block_experts))))


@triton.jit
def _masked_metadata_keyed_add(x, y):
    # Scan sorted (expert ID, count) pairs. Keep one copy of the high 16-bit ID when adding
    # counts; at an expert boundary take y alone so each expert's rank starts over.
    key_mask: tl.constexpr = 0xFFFF0000
    x_key = x & key_mask
    y_key = y & key_mask
    return tl.where(x_key == y_key, x + y - x_key, y)


@triton.jit
def _masked_metadata_histogram_kernel(
    selected_experts_ptr,
    partial_sum_ptr,
    null_partial_sum_ptr,
    tokens,
    num_tiles,
    num_compute_experts: tl.constexpr,
    top_k: tl.constexpr,
    block_experts: tl.constexpr,
    block_top_k: tl.constexpr,
    tokens_per_tile: tl.constexpr,
):
    tile = tl.program_id(0)
    expert_offsets = tl.arange(0, block_experts)
    token_offsets = tile * tokens_per_tile + tl.arange(0, tokens_per_tile)
    route_offsets = tl.arange(0, block_top_k)
    token_mask = token_offsets < tokens
    route_mask = route_offsets < top_k
    selected = tl.load(
        selected_experts_ptr + token_offsets[:, None] * top_k + route_offsets[None, :],
        mask=token_mask[:, None] & route_mask[None, :],
        other=num_compute_experts,
    )
    flat_selected = tl.reshape(selected, [tokens_per_tile * block_top_k])
    flat_mask = tl.reshape(token_mask[:, None] & route_mask[None, :], [tokens_per_tile * block_top_k])
    real_mask = flat_mask & (flat_selected >= 0) & (flat_selected < num_compute_experts)
    tl.store(null_partial_sum_ptr + tile, tl.sum((flat_mask & ~real_mask).to(tl.int32)))
    tile_counts = tl.histogram(tl.where(real_mask, flat_selected, 0).to(tl.int32), block_experts, mask=real_mask)
    tl.store(
        partial_sum_ptr + expert_offsets * num_tiles + tile,
        tile_counts,
        mask=expert_offsets < num_compute_experts,
    )


@triton.jit
def metadata_counts_kernel(
    partial_sum_ptr,
    null_partial_sum_ptr,
    physical_counts_ptr,
    num_tiles,
    num_compute_experts: tl.constexpr,
    block_tiles: tl.constexpr,
):
    expert = tl.program_id(0)
    tiles = tl.arange(0, block_tiles)
    if expert < num_compute_experts:
        counts = tl.load(partial_sum_ptr + expert * num_tiles + tiles, mask=tiles < num_tiles, other=0)
    else:
        counts = tl.load(null_partial_sum_ptr + tiles, mask=tiles < num_tiles, other=0)
    tl.store(physical_counts_ptr + expert, tl.sum(counts, axis=0))


def reduce_histogram(partial_sum: torch.Tensor, null_partial_sum: torch.Tensor) -> torch.Tensor:
    """Sum each expert's tile counts, including the physical null row, before the in-place prefix scan."""
    experts, tiles = partial_sum.shape
    counts = partial_sum.new_empty((experts + 1,))
    metadata_counts_kernel[(experts + 1,)](
        partial_sum, null_partial_sum, counts, tiles, experts, triton.next_power_of_2(tiles)
    )
    return counts


@triton.jit
def _masked_metadata_prefix_kernel(
    expert_frequency_ptr,
    expert_offsets_ptr,
    partial_sum_ptr,
    null_partial_sum_ptr,
    num_tiles,
    num_compute_experts: tl.constexpr,
    block_tiles: tl.constexpr,
    block_experts: tl.constexpr,
):
    expert = tl.program_id(0)
    if expert < num_compute_experts:
        tile_offsets = tl.arange(0, block_tiles)
        tile_counts = tl.load(
            partial_sum_ptr + expert * num_tiles + tile_offsets,
            mask=tile_offsets < num_tiles,
            other=0,
        )
        exclusive_counts = tl.cumsum(tile_counts, axis=0) - tile_counts
        tl.store(
            partial_sum_ptr + expert * num_tiles + tile_offsets,
            exclusive_counts,
            mask=tile_offsets < num_tiles,
        )
    elif expert == num_compute_experts:
        expert_offsets = tl.arange(0, block_experts)
        frequencies = tl.load(
            expert_frequency_ptr + expert_offsets,
            mask=expert_offsets < num_compute_experts,
            other=0,
        )
        exclusive_offsets = tl.cumsum(frequencies, axis=0) - frequencies
        tl.store(
            expert_offsets_ptr + expert_offsets,
            exclusive_offsets,
            mask=expert_offsets < num_compute_experts,
        )
        tl.store(expert_offsets_ptr + num_compute_experts, tl.sum(frequencies, axis=0))
    else:
        tile_offsets = tl.arange(0, block_tiles)
        null_counts = tl.load(
            null_partial_sum_ptr + tile_offsets,
            mask=tile_offsets < num_tiles,
            other=0,
        )
        exclusive_null_counts = tl.cumsum(null_counts, axis=0) - null_counts
        tl.store(
            null_partial_sum_ptr + tile_offsets,
            exclusive_null_counts,
            mask=tile_offsets < num_tiles,
        )


@triton.jit
def _masked_metadata_scatter_kernel(
    top_scores_ptr,
    selected_experts_ptr,
    partial_sum_ptr,
    expert_offsets_ptr,
    compact_scores_ptr,
    gather_indices_ptr,
    scatter_indices_ptr,
    reverse_scatter_ptr,
    token_offsets_ptr,
    null_partial_sum_ptr,
    tokens,
    num_tiles,
    num_compute_experts: tl.constexpr,
    top_k: tl.constexpr,
    block_top_k: tl.constexpr,
    tokens_per_tile: tl.constexpr,
):
    tile = tl.program_id(0)
    block_size: tl.constexpr = tokens_per_tile * block_top_k
    local_offsets = tl.arange(0, block_size)
    token_in_tile = local_offsets // block_top_k
    route = local_offsets % block_top_k
    token = tile * tokens_per_tile + token_in_tile
    entry = token * top_k + route
    entry_mask = (token < tokens) & (route < top_k)
    selected = tl.load(
        selected_experts_ptr + entry,
        mask=entry_mask,
        other=num_compute_experts,
    )
    real_mask = entry_mask & (selected >= 0) & (selected < num_compute_experts)
    null_before_tile = tl.load(null_partial_sum_ptr + tile)
    real_before_tile = tile * tokens_per_tile * top_k - null_before_tile
    local_real_prefix = tl.cumsum(real_mask.to(tl.int32), axis=0)
    local_real_rank = local_real_prefix - 1
    token_end_mask = entry_mask & (route == top_k - 1)
    tl.store(token_offsets_ptr + token + 1, real_before_tile + local_real_prefix, mask=token_end_mask)
    tl.store(token_offsets_ptr + local_offsets, 0, mask=(tile == 0) & (local_offsets == 0))

    # Empty tiles still publish token offsets, but never sort or touch live maps.
    if tl.sum(real_mask.to(tl.int32), axis=0) > 0:
        compact_position = real_before_tile + local_real_rank
        scores = tl.load(top_scores_ptr + entry, mask=real_mask, other=0.0)
        tl.store(compact_scores_ptr + compact_position, scores, mask=real_mask)
        inactive_expert: tl.constexpr = 0xFFFF
        sort_expert = tl.where(real_mask, selected, inactive_expert).to(tl.uint32)
        key_value = tl.sort(((sort_expert << 16) | local_offsets).to(tl.uint32), 0)
        sorted_expert = key_value >> 16
        sorted_real_mask = sorted_expert != inactive_expert
        scan_input = (key_value & 0xFFFF0000) | 1
        within_expert_rank = (tl.associative_scan(scan_input, 0, _masked_metadata_keyed_add) - 1) & 0xFFFF
        grouped_position = tl.load(
            partial_sum_ptr + tile + sorted_expert * num_tiles,
            mask=sorted_real_mask,
            other=0,
        )
        grouped_position += tl.load(
            expert_offsets_ptr + sorted_expert,
            mask=sorted_real_mask,
            other=0,
        )
        grouped_position += within_expert_rank
        original_local_offset = key_value & 0xFFFF
        original_token_in_tile = original_local_offset // block_top_k
        original_token = tile * tokens_per_tile + original_token_in_tile
        original_real_rank = tl.gather(local_real_rank, original_local_offset, 0)
        original_compact_position = real_before_tile + original_real_rank
        tl.store(reverse_scatter_ptr + original_compact_position, grouped_position, mask=sorted_real_mask)
        tl.store(scatter_indices_ptr + grouped_position, original_compact_position, mask=sorted_real_mask)
        tl.store(gather_indices_ptr + grouped_position, original_token, mask=sorted_real_mask)


def metadata(
    top_scores: torch.Tensor,
    selected_experts: torch.Tensor,
    num_compute_experts: int,
    *,
    histogram: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build live maps, reusing the fused router's counts and tile histograms when available."""
    tokens, top_k = selected_experts.shape
    buffers = _metadata_buffers(top_scores, selected_experts, num_compute_experts)
    compact_scores, expert_offsets, gather_indices, scatter_indices, reverse_scatter, token_offsets = buffers
    if tokens == 0:
        # No tiles to scan or scatter. Empty forwards still return zeroed prefix offsets.
        expert_offsets.zero_()
        token_offsets.zero_()
        return buffers

    block_top_k = triton.next_power_of_2(top_k)
    block_experts = triton.next_power_of_2(num_compute_experts)
    tokens_per_tile = route_tile_tokens(tokens, block_top_k, block_experts)
    num_tiles = triton.cdiv(tokens, tokens_per_tile)
    if histogram is None:
        partial_sum = torch.empty(num_compute_experts, num_tiles, dtype=torch.int32, device=selected_experts.device)
        null_partial_sum = torch.empty(num_tiles, dtype=torch.int32, device=selected_experts.device)
        _masked_metadata_histogram_kernel[(num_tiles,)](
            selected_experts,
            partial_sum,
            null_partial_sum,
            tokens,
            num_tiles,
            num_compute_experts=num_compute_experts,
            top_k=top_k,
            block_experts=block_experts,
            block_top_k=block_top_k,
            tokens_per_tile=tokens_per_tile,
        )
        physical_counts = reduce_histogram(partial_sum, null_partial_sum)
    else:
        physical_counts, partial_sum, null_partial_sum = histogram
    _masked_metadata_prefix_kernel[(num_compute_experts + 2,)](
        physical_counts,
        expert_offsets,
        partial_sum,
        null_partial_sum,
        num_tiles,
        num_compute_experts=num_compute_experts,
        block_tiles=triton.next_power_of_2(num_tiles),
        block_experts=block_experts,
    )
    _masked_metadata_scatter_kernel[(num_tiles,)](
        top_scores,
        selected_experts,
        partial_sum,
        expert_offsets,
        compact_scores,
        gather_indices,
        scatter_indices,
        reverse_scatter,
        token_offsets,
        null_partial_sum,
        tokens,
        num_tiles,
        num_compute_experts=num_compute_experts,
        top_k=top_k,
        block_top_k=block_top_k,
        tokens_per_tile=tokens_per_tile,
    )
    return buffers


@triton.jit
def _masked_metadata_score_backward_kernel(
    grad_compact_scores_ptr,
    selected_experts_ptr,
    expert_offsets_ptr,  # noqa: ARG001 - preserve the native launch signature
    token_offsets_ptr,
    grad_top_scores_ptr,
    tokens,
    num_compute_experts: tl.constexpr,
    top_k: tl.constexpr,
    block_top_k: tl.constexpr,
):
    token = tl.program_id(0)
    routes = tl.arange(0, block_top_k)
    route_mask = (token < tokens) & (routes < top_k)
    entries = token * top_k + routes
    selected = tl.load(selected_experts_ptr + entries, mask=route_mask, other=num_compute_experts)
    real_mask = route_mask & (selected >= 0) & (selected < num_compute_experts)
    local_real_prefix = tl.cumsum(real_mask.to(tl.int32), axis=0)
    real_before_token = tl.load(token_offsets_ptr + token)
    compact_positions = real_before_token + local_real_prefix - 1
    grad_scores = tl.load(grad_compact_scores_ptr + compact_positions, mask=real_mask, other=0.0)
    tl.store(grad_top_scores_ptr + entries, grad_scores, mask=route_mask)


def metadata_score_backward(
    grad_compact_scores: torch.Tensor,
    selected_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    token_offsets: torch.Tensor,
    num_compute_experts: int,
) -> torch.Tensor:
    grad_compact_scores = grad_compact_scores.contiguous()
    tokens, top_k = selected_experts.shape
    grad_top_scores = torch.empty(
        selected_experts.shape, dtype=grad_compact_scores.dtype, device=selected_experts.device
    )
    if tokens == 0:
        return grad_top_scores
    _masked_metadata_score_backward_kernel[(tokens,)](
        grad_compact_scores,
        selected_experts,
        expert_offsets,
        token_offsets,
        grad_top_scores,
        tokens,
        num_compute_experts=num_compute_experts,
        top_k=top_k,
        block_top_k=triton.next_power_of_2(top_k),
    )
    return grad_top_scores
