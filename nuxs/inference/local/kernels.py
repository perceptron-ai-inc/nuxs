"""Local real-route Triton kernels, contributed by Perceptron.

Native GEMM tile arithmetic remains in pinned vLLM (Apache-2.0).
Import this optional module and the shared Triton gates only during explicit preparation.
Lowered route IDs are real IDs or -1. Null rows are resolved before activation loads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl

from ...weights import FP8_BLOCK_SIZE
from .._gated import gated_activation
from . import _DECODE_BLOCK_M, _PREFILL_BLOCK_M, ActivationPath, _fp8_activation_path

if TYPE_CHECKING:
    from ...contract import GatedActivation

_MOE_SUM_BLOCK_N = 1024
_MOE_SUM_NUM_WARPS = 4
_ACTIVATION_BLOCK_N = 512
_ACTIVATION_NUM_WARPS = 4
_SHARED_COMBINE_BLOCK_N = 1024
_DECODE_FAST_ALIGN_NUM_WARPS = 2
_DECODE_ATOMIC_GEMM2_BLOCK_N = 64
_DECODE_ATOMIC_GEMM2_BLOCK_K = 64
_DECODE_ATOMIC_GEMM2_NUM_WARPS = 2
_DECODE_ATOMIC_GEMM2_NUM_STAGES = 4


@triton.jit
def _local_decode_fast_align_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_route_slots: tl.constexpr,
    topk: tl.constexpr,
    num_experts: tl.constexpr,
    block_routes: tl.constexpr,
    block_init: tl.constexpr,
):
    route_offsets = tl.arange(0, block_routes)
    route_mask = route_offsets < num_route_slots
    logical_experts = tl.load(topk_ids_ptr + route_offsets, mask=route_mask, other=num_experts).to(tl.int64)
    local_experts = tl.load(
        expert_map_ptr + logical_experts,
        mask=route_mask & (logical_experts >= 0) & (logical_experts < num_experts),
        other=-1,
    ).to(tl.int64)
    valid_routes = route_mask & (local_experts >= 0)

    invalid_key = (num_experts + 1) * num_route_slots
    route_keys = tl.where(valid_routes, local_experts * num_route_slots + route_offsets, invalid_key)
    route_keys = tl.sort(route_keys)
    sorted_experts = route_keys // num_route_slots
    sorted_slots = route_keys - sorted_experts * num_route_slots
    sorted_valid = sorted_experts < num_experts

    tl.store(sorted_token_ids_ptr + route_offsets, route_keys, mask=route_mask)
    tl.debug_barrier()
    previous_keys = tl.load(
        sorted_token_ids_ptr + route_offsets - 1,
        mask=route_mask & (route_offsets > 0),
        other=invalid_key,
    )
    previous_experts = previous_keys // num_route_slots
    group_start = sorted_valid & ((route_offsets == 0) | (sorted_experts != previous_experts))
    group_ids = tl.cumsum(group_start.to(tl.int32), axis=0) - 1
    num_groups = tl.sum(group_start.to(tl.int32), axis=0)

    init_offsets = tl.arange(0, block_init)
    init_limit = num_route_slots * 16
    tl.store(sorted_token_ids_ptr + init_offsets, num_route_slots, mask=init_offsets < init_limit)
    tl.debug_barrier()

    token_indices = sorted_slots // topk
    # Each expert group reserves 16 entries, matching the decode alignment block.
    output_offsets = group_ids * 16 + token_indices
    tl.store(sorted_token_ids_ptr + output_offsets, sorted_slots, mask=sorted_valid)
    tl.store(expert_ids_ptr + group_ids, sorted_experts, mask=group_start)
    tl.store(num_tokens_post_padded_ptr, num_groups * 16)


def _local_decode_fast_align(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    num_experts: int,
    topk: int,
) -> None:
    """Launch with the fixed decode capacity reserved by the executor."""
    num_route_slots = topk_ids.numel()
    block_routes = triton.next_power_of_2(num_route_slots)
    block_init = triton.next_power_of_2(num_route_slots * 16)
    kernel: Any = _local_decode_fast_align_kernel
    kernel[(1,)](
        topk_ids,
        expert_map,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_route_slots,
        topk,
        num_experts,
        block_routes,
        block_init,
        num_warps=_DECODE_FAST_ALIGN_NUM_WARPS,
    )


# Prefill alignment. vLLM counts the routes of each expert in one 1024-thread block: 64 us for 131072
# routes on an H100. These kernels run the same counting sort across the GPU and return the same layout.
# As in vLLM, the order of routes within one expert is not deterministic; no consumer depends on it.
# The atomics cost 6 us per kernel when neighbouring routes hit neighbouring counters and 35 us when the
# experts are random, as vLLM's own scatter does; merging a program's duplicates first did not help.
@triton.jit
def _local_align_count_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    counts_ptr,
    num_route_slots,
    num_experts,
    BLOCK: tl.constexpr,
):
    route_offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    route_mask = route_offsets < num_route_slots
    logical_experts = tl.load(topk_ids_ptr + route_offsets, mask=route_mask, other=num_experts)
    local_experts = tl.load(
        expert_map_ptr + logical_experts,
        mask=route_mask & (logical_experts >= 0) & (logical_experts < num_experts),
        other=-1,
    )
    # Only later kernels read the counters, so the atomics need no ordering between programs.
    tl.atomic_add(counts_ptr + local_experts, 1, mask=local_experts >= 0, sem="relaxed")


@triton.jit
def _local_align_layout_kernel(
    counts_ptr,
    cursors_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_experts,
    num_m_blocks,
    block_m,
    EXPERTS: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    experts = tl.arange(0, EXPERTS)
    counts = tl.load(counts_ptr + experts, mask=experts < num_experts, other=0)
    padded_counts = (counts + block_m - 1) // block_m * block_m
    ends = tl.cumsum(padded_counts, axis=0)
    if tl.program_id(0) == 0:
        tl.store(cursors_ptr + experts, ends - padded_counts, mask=experts < num_experts)
        tl.store(num_tokens_post_padded_ptr, tl.max(ends, axis=0))
    blocks = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    # A block belongs to the first expert whose padded range ends after the block starts. Blocks past
    # the valid prefix get expert 0, as in vLLM.
    passed_experts = tl.sum((ends[None, :] <= (blocks * block_m)[:, None]).to(tl.int32), axis=1)
    block_experts = tl.where(passed_experts < num_experts, passed_experts, 0)
    tl.store(expert_ids_ptr + blocks, block_experts, mask=blocks < num_m_blocks)


@triton.jit
def _local_align_scatter_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    cursors_ptr,
    sorted_token_ids_ptr,
    num_route_slots,
    num_experts,
    BLOCK: tl.constexpr,
):
    route_offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    route_mask = route_offsets < num_route_slots
    logical_experts = tl.load(topk_ids_ptr + route_offsets, mask=route_mask, other=num_experts)
    local_experts = tl.load(
        expert_map_ptr + logical_experts,
        mask=route_mask & (logical_experts >= 0) & (logical_experts < num_experts),
        other=-1,
    )
    valid_routes = local_experts >= 0
    positions = tl.atomic_add(cursors_ptr + local_experts, 1, mask=valid_routes, sem="relaxed")
    tl.store(sorted_token_ids_ptr + positions, route_offsets, mask=valid_routes)


@triton.jit
def _local_fused_gemm1_kernel(
    hidden_ptr,
    w1_ptr,
    output_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_route_slots: tl.constexpr,
    hidden_dim: tl.constexpr,
    activation_dim: tl.constexpr,
    topk: tl.constexpr,
    align_block_m: tl.constexpr,
    hidden_stride_m: tl.constexpr,
    hidden_stride_k: tl.constexpr,
    w1_stride_e: tl.constexpr,
    w1_stride_n: tl.constexpr,
    w1_stride_k: tl.constexpr,
    output_stride_m: tl.constexpr,
    output_stride_n: tl.constexpr,
    sorted_capacity: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    pid = tl.program_id(0)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    num_pid_m = tl.cdiv(num_tokens_post_padded, block_m)
    num_pid_n = tl.cdiv(activation_dim, block_n)
    num_tiles = num_pid_m * num_pid_n
    if pid >= num_tiles:
        return

    num_pid_in_group = group_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_m
    group_size_m = min(num_pid_m - first_pid_m, group_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    sorted_start = pid_m * block_m
    sorted_offsets = sorted_start + tl.arange(0, block_m)
    route_slots = tl.load(
        sorted_token_ids_ptr + sorted_offsets,
        mask=sorted_offsets < sorted_capacity,
        other=num_route_slots,
    ).to(tl.int64)
    route_mask = route_slots < num_route_slots
    token_indices = route_slots // topk
    expert_id = tl.load(expert_ids_ptr + sorted_start // align_block_m).to(tl.int64)

    col_offsets = pid_n * block_n + tl.arange(0, block_n)
    col_mask = col_offsets < activation_dim
    k_offsets = tl.arange(0, block_k)
    hidden_ptrs = hidden_ptr + token_indices[:, None] * hidden_stride_m + k_offsets[None, :] * hidden_stride_k
    gate_weight_ptrs = (
        w1_ptr + expert_id * w1_stride_e + col_offsets[None, :] * w1_stride_n + k_offsets[:, None] * w1_stride_k
    )
    up_weight_ptrs = gate_weight_ptrs + activation_dim * w1_stride_n

    gate_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    up_accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, hidden_dim, block_k):
        k_mask = k_offsets < hidden_dim - k_start
        hidden = tl.load(hidden_ptrs, mask=route_mask[:, None] & k_mask[None, :], other=0.0)
        gate_weight = tl.load(gate_weight_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        up_weight = tl.load(up_weight_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        gate_accumulator = tl.dot(hidden, gate_weight, acc=gate_accumulator)
        up_accumulator = tl.dot(hidden, up_weight, acc=up_accumulator)
        hidden_ptrs += block_k * hidden_stride_k
        gate_weight_ptrs += block_k * w1_stride_k
        up_weight_ptrs += block_k * w1_stride_k

    gate = gate_accumulator.to(tl.bfloat16).to(tl.float32)
    up = up_accumulator.to(tl.bfloat16).to(tl.float32)
    activated = gated_activation(gate, up, ACTIVATION)
    output_ptrs = output_ptr + route_slots[:, None] * output_stride_m + col_offsets[None, :] * output_stride_n
    tl.store(output_ptrs, activated, mask=route_mask[:, None] & col_mask[None, :])


def _local_fused_gemm1(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    output: torch.Tensor,
    *,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    align_block_m: int,
    decode: bool,
    activation: GatedActivation,
) -> None:
    """Launch on prepared BF16 buffers; path selection guarantees tile/expert alignment."""
    block_m, block_n, block_k, group_m, num_warps, num_stages = (
        (_DECODE_BLOCK_M, 32, 64, 1, 4, 5) if decode else (_PREFILL_BLOCK_M, 64, 64, 8, 8, 3)
    )
    num_route_slots = output.shape[0]
    grid = (triton.cdiv(sorted_token_ids.numel(), block_m) * triton.cdiv(output.shape[1], block_n),)
    kernel: Any = _local_fused_gemm1_kernel
    kernel[grid](
        hidden_states,
        w1,
        output,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_route_slots,
        hidden_states.shape[1],
        output.shape[1],
        topk,
        align_block_m,
        hidden_states.stride(0),
        hidden_states.stride(1),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        output.stride(0),
        output.stride(1),
        sorted_token_ids.numel(),
        block_m,
        block_n,
        block_k,
        group_m,
        ACTIVATION=activation,
        num_warps=num_warps,
        num_stages=num_stages,
    )


# Decode GEMM2 accumulates weighted expert outputs directly into token outputs.
@triton.jit
def _local_decode_atomic_gemm2_kernel(
    activated_ptr,
    w2_ptr,
    output_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_route_slots: tl.constexpr,
    hidden_dim: tl.constexpr,
    activation_dim: tl.constexpr,
    align_block_m: tl.constexpr,
    activated_stride_m: tl.constexpr,
    activated_stride_k: tl.constexpr,
    w2_stride_e: tl.constexpr,
    w2_stride_n: tl.constexpr,
    w2_stride_k: tl.constexpr,
    output_stride_m: tl.constexpr,
    output_stride_n: tl.constexpr,
    sorted_capacity: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid = tl.program_id(0)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    num_pid_m = tl.cdiv(num_tokens_post_padded, block_m)
    num_pid_n = tl.cdiv(hidden_dim, block_n)
    if pid >= num_pid_m * num_pid_n:
        return
    pid_m = pid // num_pid_n
    pid_n = pid - pid_m * num_pid_n

    sorted_start = pid_m * block_m
    sorted_offsets = sorted_start + tl.arange(0, block_m)
    route_slots = tl.load(
        sorted_token_ids_ptr + sorted_offsets,
        mask=sorted_offsets < sorted_capacity,
        other=num_route_slots,
    ).to(tl.int64)
    route_mask = route_slots < num_route_slots
    expert_id = tl.load(expert_ids_ptr + sorted_start // align_block_m).to(tl.int64)
    col_offsets = pid_n * block_n + tl.arange(0, block_n)
    col_mask = col_offsets < hidden_dim
    k_offsets = tl.arange(0, block_k)
    accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)

    for k_start in range(0, activation_dim, block_k):
        k = k_start + k_offsets
        k_mask = k < activation_dim
        activated = tl.load(
            activated_ptr + route_slots[:, None] * activated_stride_m + k[None, :] * activated_stride_k,
            mask=route_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        weights = tl.load(
            w2_ptr + expert_id * w2_stride_e + col_offsets[None, :] * w2_stride_n + k[:, None] * w2_stride_k,
            mask=k_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        accumulator = tl.dot(activated, weights, acc=accumulator)

    route_weights = tl.load(topk_weights_ptr + route_slots, mask=route_mask, other=0.0).to(tl.float32)
    weighted = accumulator * route_weights[:, None]
    # This decode kernel is only launched for top_k == 8; each eight route slots
    # belong to one token and must atomically accumulate into that token's output.
    token_indices = route_slots // 8
    tl.atomic_add(
        output_ptr + token_indices[:, None] * output_stride_m + col_offsets[None, :] * output_stride_n,
        weighted,
        mask=route_mask[:, None] & col_mask[None, :],
    )


def _local_decode_atomic_gemm2(
    activated: torch.Tensor,
    w2: torch.Tensor,
    output: torch.Tensor,
    *,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
) -> None:
    """Launch on prepared top-8 BF16 routes and the zeroed FP32 accumulator."""
    num_route_slots = activated.shape[0]
    hidden_dim = output.shape[1]
    activation_dim = activated.shape[1]
    grid = (
        triton.cdiv(sorted_token_ids.numel(), _DECODE_BLOCK_M) * triton.cdiv(hidden_dim, _DECODE_ATOMIC_GEMM2_BLOCK_N),
    )
    kernel: Any = _local_decode_atomic_gemm2_kernel
    kernel[grid](
        activated,
        w2,
        output,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_route_slots,
        hidden_dim,
        activation_dim,
        _DECODE_BLOCK_M,
        activated.stride(0),
        activated.stride(1),
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        output.stride(0),
        output.stride(1),
        sorted_token_ids.numel(),
        _DECODE_BLOCK_M,
        _DECODE_ATOMIC_GEMM2_BLOCK_N,
        _DECODE_ATOMIC_GEMM2_BLOCK_K,
        num_warps=_DECODE_ATOMIC_GEMM2_NUM_WARPS,
        num_stages=_DECODE_ATOMIC_GEMM2_NUM_STAGES,
    )


@triton.jit
def _local_gated_activation_valid_routes_kernel(
    input_ptr,
    output_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    topk: tl.constexpr,
    input_stride_m: tl.constexpr,
    input_stride_k: tl.constexpr,
    input_stride_n: tl.constexpr,
    output_stride_m: tl.constexpr,
    output_stride_n: tl.constexpr,
    ids_stride_m: tl.constexpr,
    ids_stride_k: tl.constexpr,
    activation_dim: tl.constexpr,
    block_n: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    route_slot = tl.program_id(0)
    col_offsets = tl.program_id(1) * block_n + tl.arange(0, block_n)
    token_index = route_slot // topk
    route_index = route_slot - token_index * topk
    expert_id = tl.load(topk_ids_ptr + token_index * ids_stride_m + route_index * ids_stride_k).to(tl.int64)
    local_expert_id = tl.load(expert_map_ptr + expert_id, mask=expert_id >= 0, other=-1)
    col_mask = col_offsets < activation_dim
    output_base = output_ptr + route_slot * output_stride_m
    # Null routes skip activation, so their reused workspace rows would retain stale, possibly non-finite values.
    # Block-FP8 scales each row independently today, but a future quantizer sharing scales across rows could let
    # that garbage corrupt valid routes. Zero inline to keep the dense quantizer input safe without another memset.
    if local_expert_id == -1:
        tl.store(output_base + col_offsets * output_stride_n, 0.0, mask=col_mask)
        return

    input_base = input_ptr + token_index * input_stride_m + route_index * input_stride_k
    gate = tl.load(input_base + col_offsets * input_stride_n, mask=col_mask, other=0.0).to(tl.float32)
    up = tl.load(input_base + (col_offsets + activation_dim) * input_stride_n, mask=col_mask, other=0.0).to(tl.float32)
    activated = gated_activation(gate, up, ACTIVATION)
    tl.store(output_base + col_offsets * output_stride_n, activated, mask=col_mask)


def local_gated_activation_valid_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    output: torch.Tensor,
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    activation: GatedActivation = "swiglu",
) -> None:
    """Apply the gate to local routes and zero the other output rows."""
    if not input.is_cuda:
        raise ValueError("local_gated_activation_valid_routes requires CUDA tensors")
    if input.ndim != 3 or output.ndim != 2:
        raise ValueError("expected input [tokens, topk, 2N] and output [tokens*topk, N]")
    token_count, topk, doubled_dim = input.shape
    activation_dim = doubled_dim // 2
    if doubled_dim != activation_dim * 2 or output.shape != (token_count * topk, activation_dim):
        raise ValueError("activation input/output shapes are inconsistent")
    _local_gated_activation_valid_routes(input, output, topk_ids=topk_ids, expert_map=expert_map, activation=activation)


def _local_gated_activation_valid_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    output: torch.Tensor,
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    activation: GatedActivation,
) -> None:
    topk = input.shape[1]
    route_count, activation_dim = output.shape
    block_n = min(_ACTIVATION_BLOCK_N, triton.next_power_of_2(activation_dim))
    kernel: Any = _local_gated_activation_valid_routes_kernel
    kernel[(route_count, triton.cdiv(activation_dim, block_n))](
        input,
        output,
        topk_ids,
        expert_map,
        topk=topk,
        input_stride_m=input.stride(0),
        input_stride_k=input.stride(1),
        input_stride_n=input.stride(2),
        output_stride_m=output.stride(0),
        output_stride_n=output.stride(1),
        ids_stride_m=topk_ids.stride(0),
        ids_stride_k=topk_ids.stride(1),
        activation_dim=activation_dim,
        block_n=block_n,
        ACTIVATION=activation,
        num_warps=_ACTIVATION_NUM_WARPS,
    )


@triton.jit
def _local_gated_activation_per_block_quant_valid_routes_kernel(
    input_ptr,
    output_ptr,
    scales_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    eps,
    topk: tl.constexpr,
    input_stride_m: tl.constexpr,
    input_stride_k: tl.constexpr,
    ids_stride_m: tl.constexpr,
    ids_stride_k: tl.constexpr,
    activation_dim: tl.constexpr,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    block_n: tl.constexpr,
    group_size: tl.constexpr,
    store_nulls: tl.constexpr,
    routes_per_program: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    first_slot = tl.program_id(0).to(tl.int64) * routes_per_program
    tile = tl.program_id(1)
    col_offsets = tile * block_n + tl.arange(0, block_n)
    group_offsets = tile * (block_n // group_size) + tl.arange(0, block_n // group_size)
    col_mask = col_offsets < activation_dim
    group_mask = group_offsets < activation_dim // group_size
    for route_in_program in range(routes_per_program):
        route_slot = first_slot + route_in_program
        token_index = route_slot // topk
        route_index = route_slot - token_index * topk
        expert_id = tl.load(topk_ids_ptr + token_index * ids_stride_m + route_index * ids_stride_k).to(tl.int64)
        local_expert_id = tl.load(expert_map_ptr + expert_id, mask=expert_id >= 0, other=-1)
        output_base = output_ptr + route_slot * activation_dim
        scales_base = scales_ptr + route_slot * (activation_dim // group_size)
        # Skipped GEMM1 rows may contain poison. Resolve nulls before either activation load.
        if local_expert_id == -1:
            if store_nulls:
                zero_scale = tl.math.exp2(tl.ceil(tl.log2(eps)))
                tl.store(output_base + col_offsets, 0.0, mask=col_mask)
                tl.store(scales_base + group_offsets, zero_scale, mask=group_mask)
        else:
            input_base = input_ptr + token_index * input_stride_m + route_index * input_stride_k
            gate = tl.load(input_base + col_offsets, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(input_base + col_offsets + activation_dim, mask=col_mask, other=0.0).to(tl.float32)
            # Preserve both native BF16 stores before selecting the scale and encoding FP8.
            rounded = gated_activation(gate, up, ACTIVATION)
            grouped = tl.reshape(rounded, (block_n // group_size, group_size))
            # The native CUDA quantizer floors the scale, unlike its Triton fallback's amax floor.
            # Apply the same floor to tiny valid groups and null groups before power-of-two rounding.
            absmax = tl.max(tl.abs(grouped), axis=1)
            scale_raw = tl.maximum(absmax * (1.0 / fp8_max), eps)
            scales = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
            scaled = grouped / scales[:, None]
            # Native fminf(fmaxf(x, min), max) maps NaN, including inf/inf, to the lower bound.
            # Triton's clamp can choose the upper bound for NaN; make the native policy explicit.
            # Elementwise Triton NaN check.
            quantized = tl.where(scaled != scaled, fp8_min, tl.clamp(scaled, fp8_min, fp8_max))  # noqa: PLR0124
            quantized = tl.reshape(quantized, (block_n,)).to(output_ptr.dtype.element_ty)
            tl.store(output_base + col_offsets, quantized, mask=col_mask)
            tl.store(scales_base + group_offsets, scales, mask=group_mask)


def local_gated_activation_per_block_quant_valid_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    activation: GatedActivation = "swiglu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse null-aware gating and E8M0-compatible block128 FP8 activation quantization.

    Input is BF16 [tokens, topk, 2N]; outputs are contiguous E4M3fn
    [tokens*topk, N] and FP32 scales [tokens*topk, N/128], not packed E8M0.
    IDs must be real in-bounds IDs or the executable -1 null sentinel.
    Null rows do not read activation storage. The epsilon and rounding order match
    the pinned two-stage quantizer, including its nonzero zero-block scale.
    Allocations and launches use the current stream; no host tensor reads occur.
    """
    if input.device.type != "cuda":
        raise ValueError("local_gated_activation_per_block_quant_valid_routes requires CUDA tensors")
    if input.ndim != 3 or input.dtype != torch.bfloat16:
        raise ValueError("expected BF16 activation input [tokens, topk, 2N]")
    token_count, topk, doubled_dim = input.shape
    activation_dim = doubled_dim // 2
    if doubled_dim % 2 or activation_dim == 0 or activation_dim % FP8_BLOCK_SIZE or topk == 0:
        raise ValueError(f"activation width must be a positive multiple of {FP8_BLOCK_SIZE} and topk must be positive")
    if input.stride(2) != 1:
        raise ValueError("activation columns must be contiguous")
    if topk_ids.shape != (token_count, topk) or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must be signed integer [tokens, topk]")
    if expert_map.ndim != 1 or expert_map.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_map must be a signed integer vector")
    if expert_map.numel() == 0 or expert_map.stride(0) != 1:
        raise ValueError("expert_map must be nonempty and contiguous")
    if topk_ids.device != input.device or expert_map.device != input.device:
        raise ValueError("activations, topk_ids and expert_map must share a CUDA device")

    route_count = token_count * topk
    output = torch.empty((route_count, activation_dim), device=input.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((route_count, activation_dim // FP8_BLOCK_SIZE), device=input.device, dtype=torch.float32)
    if route_count:
        _gated_activation_per_block_quant_routes(
            input,
            topk_ids=topk_ids,
            expert_map=expert_map,
            path=_fp8_activation_path(route_count),
            store_nulls=True,
            output=output,
            scales=scales,
            activation=activation,
        )
    return output, scales


def _gated_activation_per_block_quant_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    path: ActivationPath,
    store_nulls: bool,
    output: torch.Tensor,
    scales: torch.Tensor,
    activation: GatedActivation,
) -> None:
    topk = input.shape[1]
    route_count, activation_dim = output.shape

    block_n = min(_ACTIVATION_BLOCK_N, triton.next_power_of_2(activation_dim))
    finfo = torch.finfo(torch.float8_e4m3fn)
    kernel: Any = _local_gated_activation_per_block_quant_valid_routes_kernel
    routes_per_program = topk if path is ActivationPath.FP8_INPUT_GRID else 1
    kernel[(route_count // routes_per_program, triton.cdiv(activation_dim, block_n))](
        input,
        output,
        scales,
        topk_ids,
        expert_map,
        1e-10,
        topk=topk,
        input_stride_m=input.stride(0),
        input_stride_k=input.stride(1),
        ids_stride_m=topk_ids.stride(0),
        ids_stride_k=topk_ids.stride(1),
        activation_dim=activation_dim,
        fp8_min=finfo.min,
        fp8_max=finfo.max,
        block_n=block_n,
        group_size=FP8_BLOCK_SIZE,
        store_nulls=store_nulls,
        routes_per_program=routes_per_program,
        ACTIVATION=activation,
        num_warps=_ACTIVATION_NUM_WARPS,
    )


# Fallback reduction: sum only valid expert-route outputs for each token.
@triton.jit
def _local_moe_sum_valid_routes_kernel(
    input_ptr,
    output_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    topk: tl.constexpr,
    hidden_dim: tl.constexpr,
    input_stride_m: tl.constexpr,
    input_stride_k: tl.constexpr,
    input_stride_n: tl.constexpr,
    output_stride_m: tl.constexpr,
    output_stride_n: tl.constexpr,
    ids_stride_m: tl.constexpr,
    ids_stride_k: tl.constexpr,
    block_n: tl.constexpr,
):
    token_index = tl.program_id(0)
    col_offsets = tl.program_id(1) * block_n + tl.arange(0, block_n)
    col_mask = col_offsets < hidden_dim
    accumulator = tl.zeros((block_n,), dtype=tl.float32)
    for route_index in tl.static_range(0, topk):
        route_ptrs = (
            input_ptr + token_index * input_stride_m + route_index * input_stride_k + col_offsets * input_stride_n
        )
        expert_id = tl.load(topk_ids_ptr + token_index * ids_stride_m + route_index * ids_stride_k).to(tl.int64)
        local_expert_id = tl.load(expert_map_ptr + expert_id, mask=expert_id >= 0, other=-1)
        route_values = tl.load(
            route_ptrs,
            # Logical null routes are invalid mappings and contribute zero.
            mask=col_mask & (local_expert_id != -1),
            other=0.0,
        ).to(tl.float32)
        accumulator += route_values
    tl.store(output_ptr + token_index * output_stride_m + col_offsets * output_stride_n, accumulator, mask=col_mask)


def local_moe_sum_valid_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    output: torch.Tensor,
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
) -> None:
    """Sum local expert outputs per token without reading invalid routes."""
    if not input.is_cuda:
        raise ValueError("local_moe_sum_valid_routes requires CUDA tensors")
    if input.ndim != 3 or output.ndim != 2:
        raise ValueError("expected input [tokens, topk, hidden] and output [tokens, hidden]")
    if output.shape != (input.shape[0], input.shape[2]):
        raise ValueError("reduction input/output shapes are inconsistent")
    _local_moe_sum_valid_routes(input, output, topk_ids=topk_ids, expert_map=expert_map)


def _local_moe_sum_valid_routes(
    input: torch.Tensor,  # noqa: A002 - tensor input name
    output: torch.Tensor,
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
) -> None:
    token_count, topk, hidden_dim = input.shape
    block_n = min(_MOE_SUM_BLOCK_N, triton.next_power_of_2(hidden_dim))
    kernel: Any = _local_moe_sum_valid_routes_kernel
    kernel[(token_count, triton.cdiv(hidden_dim, block_n))](
        input,
        output,
        topk_ids,
        expert_map,
        topk=topk,
        hidden_dim=hidden_dim,
        input_stride_m=input.stride(0),
        input_stride_k=input.stride(1),
        input_stride_n=input.stride(2),
        output_stride_m=output.stride(0),
        output_stride_n=output.stride(1),
        ids_stride_m=topk_ids.stride(0),
        ids_stride_k=topk_ids.stride(1),
        block_n=block_n,
        num_warps=_MOE_SUM_NUM_WARPS,
    )


# Gated shared-expert combine. vLLM runs `sigmoid(gate) * shared` and `shared + routed` as two Torch
# passes over [tokens, hidden]; this is one pass with the same result for every non-NaN value.
@triton.jit
def _local_gated_shared_combine_kernel(
    routed_ptr,
    shared_ptr,
    gate_ptr,
    output_ptr,
    hidden_dim,
    routed_stride_m,
    routed_stride_n,
    shared_stride_m,
    shared_stride_n,
    gate_stride_m,
    block_n: tl.constexpr,
):
    token_index = tl.program_id(0)
    col_offsets = tl.program_id(1) * block_n + tl.arange(0, block_n)
    col_mask = col_offsets < hidden_dim
    gate = tl.load(gate_ptr + token_index * gate_stride_m).to(tl.float32)
    shared = tl.load(
        shared_ptr + token_index * shared_stride_m + col_offsets * shared_stride_n,
        mask=col_mask,
        other=0.0,
    ).to(tl.float32)
    routed = tl.load(
        routed_ptr + token_index * routed_stride_m + col_offsets * routed_stride_n,
        mask=col_mask,
        other=0.0,
    ).to(tl.float32)
    product = gate * shared
    # Torch rounds the gated output to BF16 before the add. Triton drops a float32 -> BF16 -> float32
    # cast pair (16-27% of outputs then differ), so round to nearest even on the bits; NaN passes through.
    bits = product.to(tl.uint32, bitcast=True)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).to(tl.float32, bitcast=True)
    gated = tl.where(product == product, rounded, product)  # noqa: PLR0124 - Elementwise Triton NaN check.
    tl.store(output_ptr + token_index * hidden_dim + col_offsets, (gated + routed).to(tl.bfloat16), mask=col_mask)


def local_gated_shared_combine(
    routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor, *, output: torch.Tensor | None = None
) -> torch.Tensor:
    """``gate * shared + routed`` for BF16 [tokens, hidden] tensors and one gate value per token."""
    # Direct callers have no prepared profile. LocalMoE validates at its own boundary.
    if not (routed.is_cuda and routed.device == shared.device == gate.device):
        raise ValueError("combine tensors must share a CUDA device")
    if not (routed.dtype == shared.dtype == gate.dtype == torch.bfloat16):
        raise ValueError("gated shared combine requires BF16 tensors")
    if routed.ndim != 2 or shared.shape != routed.shape or gate.shape != (routed.shape[0], 1):
        raise ValueError("expected routed and shared [tokens, hidden] and gate [tokens, 1]")
    if output is None:
        output = torch.empty(routed.shape, dtype=routed.dtype, device=routed.device)
    elif (
        output.shape != routed.shape
        or output.dtype != torch.bfloat16
        or output.device != routed.device
        or not output.is_contiguous()
    ):
        raise ValueError("combine output must be contiguous BF16 [tokens,hidden] on the routed device")
    _local_gated_shared_combine(routed, shared, gate, output)
    return output


def _local_gated_shared_combine(
    routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor, output: torch.Tensor
) -> None:
    token_count, hidden_dim = routed.shape
    block_n = min(_SHARED_COMBINE_BLOCK_N, triton.next_power_of_2(hidden_dim))
    kernel: Any = _local_gated_shared_combine_kernel
    kernel[(token_count, triton.cdiv(hidden_dim, block_n))](
        routed,
        shared,
        gate,
        output,
        hidden_dim,
        routed.stride(0),
        routed.stride(1),
        shared.stride(0),
        shared.stride(1),
        gate.stride(0),
        block_n=block_n,
    )


@triton.jit
def _quantize_input_kernel(
    input_ptr, values_ptr, scales_ptr, width: tl.constexpr, row_stride: tl.constexpr, group_size: tl.constexpr
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offsets = group * group_size + tl.arange(0, group_size)
    values = tl.load(input_ptr + row * row_stride + offsets).to(tl.float32)
    scale_raw = tl.maximum(tl.max(tl.abs(values), axis=0) * (1.0 / 448.0), 1e-10)
    scale = tl.exp2(tl.ceil(tl.log2(scale_raw)))
    scaled = values / scale
    # Elementwise Triton NaN check.
    quantized = tl.where(scaled != scaled, -448.0, tl.clamp(scaled, -448.0, 448.0))  # noqa: PLR0124
    tl.store(values_ptr + row * width + offsets, quantized)
    tl.store(scales_ptr + row * (width // group_size) + group, scale)


def quantize_input(input: torch.Tensor, values: torch.Tensor, scales: torch.Tensor) -> None:  # noqa: A002
    """Native E8M0-compatible dynamic block128 input quantization into fixed buffers."""
    if input.ndim != 2 or input.dtype != torch.bfloat16 or not input.is_cuda or input.stride(1) != 1:
        raise ValueError("input must be CUDA BF16 [tokens,D] with contiguous columns")
    if input.shape[1] == 0 or input.shape[1] % FP8_BLOCK_SIZE:
        raise ValueError(f"input width must be a positive multiple of {FP8_BLOCK_SIZE}")
    if values.shape != input.shape or values.dtype != torch.float8_e4m3fn or not values.is_contiguous():
        raise ValueError("values must be contiguous E4M3fn with the input shape")
    if (
        scales.shape != (input.shape[0], input.shape[1] // FP8_BLOCK_SIZE)
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
    ):
        raise ValueError(f"scales must be contiguous FP32 [tokens,D/{FP8_BLOCK_SIZE}]")
    if values.device != input.device or scales.device != input.device:
        raise ValueError("input quantization buffers must share a device")
    _quantize_input(input, values, scales)


def _quantize_input(input: torch.Tensor, values: torch.Tensor, scales: torch.Tensor) -> None:  # noqa: A002
    _quantize_input_kernel[scales.shape](
        input, values, scales, input.shape[1], input.stride(0), group_size=FP8_BLOCK_SIZE, num_warps=4
    )
