# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# SPDX-License-Identifier: Apache-2.0
# Adapted by Perceptron from Dao-AILab/sonic-moe, commit 3a035591a9fa4e6c299f3d6c8675e57e9c033cf0.

"""Triton score permutations and per-token reductions for compact routes."""

import torch
import triton
import triton.language as tl

from .constants import SCORE_BLOCK_SIZE

_MAX_REDUCTION_TILE_ELEMENTS = 32768


# SonicMoE and QuACK: Dao-AILab, Apache-2.0.
@triton.jit
def _live_score_permute_kernel(
    source,
    destination,
    scatter_indices,
    expert_offsets,
    SOURCE_STRIDE: tl.constexpr,
    DESTINATION_STRIDE: tl.constexpr,
    E: tl.constexpr,
    SCATTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    live_count = tl.load(expert_offsets + E)
    # In particular, an all-null batch never dereferences a route map.
    if start >= live_count:
        return
    grouped = start + tl.arange(0, BLOCK)
    live = grouped < live_count
    compact = tl.load(scatter_indices + grouped, mask=live, other=0)
    live = live & (compact >= 0) & (compact < live_count)
    if SCATTER:
        values = tl.load(source + grouped * SOURCE_STRIDE, mask=live, other=0)
        tl.store(destination + compact * DESTINATION_STRIDE, values, mask=live)
    else:
        values = tl.load(source + compact * SOURCE_STRIDE, mask=live, other=0)
        tl.store(destination + grouped * DESTINATION_STRIDE, values, mask=live)


def permute_live_scores(
    source: torch.Tensor,
    destination: torch.Tensor,
    scatter_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    scatter: bool,
) -> None:
    """Gather scores into expert order or scatter their gradients back into token order."""
    if destination.numel():
        with torch.cuda.device(destination.device):
            _live_score_permute_kernel[(triton.cdiv(destination.numel(), SCORE_BLOCK_SIZE),)](
                source,
                destination,
                scatter_indices,
                expert_offsets,
                source.stride(0),
                destination.stride(0),
                expert_offsets.numel() - 1,
                scatter,
                SCORE_BLOCK_SIZE,
            )


def _get_triton_autotune_configs() -> list[triton.Config]:
    return [
        triton.Config({"BLOCK_H": BLOCK_H, "BLOCK_K": BLOCK_K}, num_warps=num_warps, num_stages=4)
        for BLOCK_H in (256, 512, 1024, 2048, 4096)
        for BLOCK_K in (1, 2, 4, 8, 16, 32, 64, 128)
        for num_warps in (4, 8)
        if BLOCK_K * BLOCK_H <= _MAX_REDUCTION_TILE_ELEMENTS
    ]


def _prune_triton_autotune_config(configs, nargs, **kw):  # noqa: ARG001 - Triton supplies bound positional arguments.
    pruned_configs = []
    for c in configs:
        BLOCK_H = c.kwargs["BLOCK_H"]
        BLOCK_K = c.kwargs["BLOCK_K"]
        H = kw["H"]
        MAX_K = kw["MAX_K"]
        if (
            triton.next_power_of_2(H) >= BLOCK_H
            and triton.next_power_of_2(MAX_K) >= BLOCK_K
            and min(H * MAX_K, 1024) <= (BLOCK_H * BLOCK_K)
        ):
            pruned_configs.append(c)

    return pruned_configs or configs


@triton.autotune(
    configs=_get_triton_autotune_configs(),
    key=["H", "MAX_K", "w_is_None"],
    prune_configs_by={"early_config_prune": _prune_triton_autotune_config},
)
@triton.jit
def token_gather_sum_kernel(
    x_ptr,  # (Mtotal, H)
    w_ptr,  # (Mtotal,)
    M_perm_ptr,  # (Mtotal,) int32
    M_offset_ptr,  # (T+1,)   int32
    out_ptr,  # (T, H)
    H: tl.constexpr,
    MAX_K: tl.constexpr,  # noqa: ARG001 - Autotune key and pruning extent.
    # strides
    stride_xM: tl.constexpr,
    stride_xH: tl.constexpr,
    stride_outT: tl.constexpr,
    stride_outH: tl.constexpr,
    # tile sizes
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    w_is_None: tl.constexpr,
):
    # 1D tiling over T only
    pid_t = tl.program_id(axis=0)
    t_idx = pid_t.to(tl.int64)

    # Load segment starts and ends for this token
    Ms = tl.load(M_offset_ptr + t_idx).to(tl.int64)
    Me = tl.load(M_offset_ptr + t_idx + 1).to(tl.int64)
    K_this_token = Me - Ms  # actual K for this token

    # Outer loop over H tiles
    for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
        h_idx = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)  # [BLOCK_H]
        m_h = h_idx < H

        # Initialize accumulator for this H tile
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)  # [BLOCK_H]

        # Inner loop over K tiles
        for k_tile in tl.range(tl.cdiv(K_this_token, BLOCK_K)):
            k_offset = k_tile * BLOCK_K

            k_idx = (k_offset + tl.arange(0, BLOCK_K)).to(tl.int64)  # [BLOCK_K]

            # Mask for valid K indices
            m_k = k_idx < K_this_token  # [BLOCK_K]

            # Absolute positions into M_perm and w
            m_abs = Ms + k_idx  # [BLOCK_K]

            # Gather permuted indices
            perm_idx = tl.load(M_perm_ptr + m_abs, mask=m_k, other=0).to(tl.int64)  # [BLOCK_K]

            # Load x values: [BLOCK_K, BLOCK_H]
            x_ptrs = x_ptr + perm_idx[:, None] * stride_xM + h_idx[None, :] * stride_xH
            x_mask = m_k[:, None] & m_h[None, :]
            x_vals = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float32)

            # Reduce along K dimension and add to accumulator
            if w_is_None:
                acc += tl.sum(x_vals, axis=0)  # [BLOCK_H]
            else:
                w_vals = tl.load(w_ptr + m_abs, mask=m_k, other=0.0).to(tl.float32)  # [BLOCK_K]
                acc += tl.sum(x_vals * w_vals[:, None], axis=0)  # [BLOCK_H]

        # Store final result for this H tile (only once!)
        out_ptrs = out_ptr + t_idx * stride_outT + h_idx * stride_outH
        tl.store(out_ptrs, acc, mask=m_h)


def gather_and_sum(
    x: torch.Tensor,  # (Mtotal, H)
    w: torch.Tensor | None,  # (Mtotal,)
    out: torch.Tensor,  # (T, H)
    M_perm: torch.Tensor,  # (Mtotal,) int32
    M_offset: torch.Tensor,  # (T+1,)   int32, variable K per token
    T: int,
    MAX_K: int,  # maximum K across all tokens
    H: int,
) -> None:
    """Accumulate only the live routes in each token's offset range."""
    token_gather_sum_kernel[(T,)](
        x,
        w,
        M_perm,
        M_offset,
        out,
        H=H,
        MAX_K=MAX_K,
        stride_xM=x.stride(0),
        stride_xH=x.stride(1),
        stride_outT=out.stride(0),
        stride_outH=out.stride(1),
        w_is_None=(w is None),
    )
