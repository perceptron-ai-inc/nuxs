# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# SPDX-License-Identifier: Apache-2.0
# Adapted by Perceptron from Dao-AILab/sonic-moe, commit 3a035591a9fa4e6c299f3d6c8675e57e9c033cf0.

"""CuTe selector for the top-K real expert indices in strided router logits."""

# Adapted upstream from QuACK's top-k kernel.
import math
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import const_expr, cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from nuxs_kernels.quack import copy_utils, utils
from nuxs_kernels.quack.cute_dsl_utils import torch2cute_dtype_map
from nuxs_kernels.quack.sort.bitonic_sort import bitonic_topk
from triton import next_power_of_2

from .constants import FUSED_MAX_EXPERTS, FUSED_MAX_TOP_K, ROUTER_ALIGNMENT, TOPK_VECTOR_BITS

_STRIDED_TOPK_COMPILE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}


@dsl_user_op
def _domain_offset_i64(coord: cute.Coord, tensor: cute.Tensor, *, loc=None, ip=None) -> cute.Tensor:  # noqa: ARG001
    flat_coord_i64 = tuple(cutlass.Int64(c) for c in cute.flatten(coord))
    flat_stride = cute.flatten_to_tuple(tensor.stride)
    offset = sum(c * s for c, s in zip(flat_coord_i64, flat_stride, strict=True))
    assert isinstance(tensor.iterator, cute.Pointer)
    # The row tile offset preserves the input pointer alignment.
    new_ptr = cute.make_ptr(
        tensor.element_type,
        tensor.iterator.toint() + offset * tensor.element_type.width // 8,
        tensor.memspace,
        assumed_align=tensor.iterator.max_alignment,
    )
    return cute.make_tensor(new_ptr, tensor.layout)


class TopKIndices:
    """Select the K highest real logits per row, breaking ties by lower expert ID."""

    def __init__(
        self,
        input_dtype: type[cutlass.Numeric],
        N: int,
        k: int,
    ):
        self.input_dtype = input_dtype
        self.N = N
        self.input_vecsize = TOPK_VECTOR_BITS // input_dtype.width
        self.k = k
        self.next_power_of_2_N = next_power_of_2(N)
        self.next_power_of_2_K = next_power_of_2(k)
        assert k <= FUSED_MAX_TOP_K
        assert k <= N
        assert N <= FUSED_MAX_EXPERTS
        assert N % ROUTER_ALIGNMENT == 0
        assert input_dtype.width <= cutlass.Float32.width

    def _calculate_threads_per_row(self):
        N = self.next_power_of_2_N
        return max(min(N // self.k, 32, N // 64), 1)

    def _get_tv_layout(self):
        vecsize = self.input_vecsize
        N = self.next_power_of_2_N
        threads_per_row = self._calculate_threads_per_row()
        cols_per_block = 128 // threads_per_row
        num_blocks_N = cute.ceil_div(N // vecsize, threads_per_row)
        tiler_mn = (cols_per_block, vecsize * num_blocks_N * threads_per_row)
        tv_layout = cute.make_layout(
            ((threads_per_row, cols_per_block), (vecsize, num_blocks_N)),
            stride=(
                (vecsize * cols_per_block, 1),
                (cols_per_block, cols_per_block * vecsize * threads_per_row),
            ),
        )
        return tiler_mn, tv_layout

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mIndices: cute.Tensor,
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.input_dtype
        assert mIndices.element_type == cutlass.Int32
        input_tiler_mn, input_tv_layout = self._get_tv_layout()

        num_threads = cute.size(input_tv_layout, mode=[0])
        self.kernel(mX, mIndices, input_tv_layout, input_tiler_mn).launch(
            grid=[cute.ceil_div(mX.shape[0], input_tiler_mn[0]), 1, 1],
            block=[num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mIndices: cute.Tensor,
        input_tv_layout: cute.Layout,
        input_tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        shape = mX.shape
        idX = cute.make_identity_tensor(shape)
        # slice for CTAs
        # We use _domain_offset_i64 to deal with tensors larger than 2^31 elements
        mX = _domain_offset_i64((bidx * input_tiler_mn[0], 0), mX)
        gX = cute.local_tile(mX, input_tiler_mn, (0, 0))
        cX = cute.local_tile(idX, input_tiler_mn, (bidx, 0))

        copy_atom_load_X = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gX.element_type, num_bits_per_copy=128)
        thr_copy_X = cute.make_tiled_copy(copy_atom_load_X, input_tv_layout, input_tiler_mn).get_slice(tidx)
        tXgX = thr_copy_X.partition_S(gX)
        tXcX = thr_copy_X.partition_S(cX)[(0, None), None, None]

        # allocate fragments for gmem->rmem
        tXrX = cute.make_rmem_tensor_like(tXgX)

        is_even_N = const_expr(shape[1] == input_tiler_mn[1])
        tXpX = (
            copy_utils.predicate_k(thr_copy_X.partition_S(cX), limit=shape[1])
            if const_expr(not is_even_N or self.next_power_of_2_N != self.N)
            else None
        )
        if tXcX[0][0] < shape[0]:
            cute.copy(copy_atom_load_X, tXgX, tXrX, pred=tXpX)
        tXrX_f32 = cute.make_rmem_tensor(tXrX.shape, cutlass.Float32)
        tXrX_f32.store(tXrX.load().to(cutlass.Float32))

        idx_mask = const_expr(self.next_power_of_2_N - 1)
        input_vecsize = cutlass.const_expr(input_tv_layout.shape[1][0])
        tXrX_u32 = cute.recast_tensor(tXrX_f32, cutlass.Uint32)
        # Encode indices into the last log_N bits of tXrX_u32
        for i in cutlass.range(cute.size(tXrX_u32), unroll_full=True):
            # tXcX only keeps track of the indices for every @vecsize elements
            col_idx = cutlass.Uint32(tXcX[i // input_vecsize][1] + i % input_vecsize)
            # If positive, invert the bits of the index, so that if there's a tie,
            # indices coming from a earlier column will win.
            encoded_idx = ~col_idx if tXrX_f32[i] >= 0 else col_idx
            # Mask to keep only the last log_N bits of the encoded index
            encoded_idx = encoded_idx & idx_mask
            # Clear the last log_N bits and set them to our encoded index
            tXrX_u32[i] = (tXrX_u32[i] & ~idx_mask) | encoded_idx

        # Fill OOB values with -inf for top-k
        if const_expr(not is_even_N or self.next_power_of_2_N != self.N):
            utils.fill_oob(tXrX_f32, tXpX, -tXrX_f32.element_type.inf)

        threads_per_row = input_tv_layout.shape[0][0]
        topk_vals = bitonic_topk(tXrX_f32, self.next_power_of_2_K, warp_width=threads_per_row)

        # Decode the sign from the original logit, without the packed index bits.
        topk_vals_u32 = cute.recast_tensor(topk_vals, cutlass.Uint32)
        topk_indices = cute.make_rmem_tensor(self.k, cutlass.Int32)
        for i in cutlass.range_constexpr(self.k):
            encoded_idx = topk_vals_u32[i] & idx_mask
            topk_vals_u32[i] = topk_vals_u32[i] & ~idx_mask  # Clear last log_N bits
            col_idx = ~encoded_idx if topk_vals[i] >= 0 else encoded_idx
            topk_indices[i] = cutlass.Int32(col_idx & idx_mask)

        row = tXcX[0][0]
        if row < shape[0] and tXcX[0][1] == 0:
            elems_per_store = const_expr(math.gcd(TOPK_VECTOR_BITS // cutlass.Int32.width, self.k))
            mIndices_store = cute.tiled_divide(mIndices[row, None], (elems_per_store,))
            topk_indices_store = cute.tiled_divide(topk_indices, (elems_per_store,))
            for i in cutlass.range_constexpr(cute.size(topk_indices_store.shape, [1])):
                cute.autovec_copy(topk_indices_store[None, i], mIndices_store[None, i])


def run_strided_topk(router_logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Reuse compiled selectors for logits with the same padded row stride and geometry."""
    indices = torch.empty(router_logits.shape[0], top_k, dtype=torch.int32, device=router_logits.device)
    compile_key = (router_logits.shape, router_logits.stride(), router_logits.dtype, top_k)
    tensors = [from_dlpack(tensor.detach(), assumed_align=TOPK_VECTOR_BITS // 8) for tensor in (router_logits, indices)]
    current_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled_topk = _STRIDED_TOPK_COMPILE_CACHE.get(compile_key)
    if compiled_topk is None:
        topk_op = TopKIndices(torch2cute_dtype_map[router_logits.dtype], router_logits.shape[1], top_k)
        compiled_topk = cute.compile(topk_op, *tensors, current_stream)
        _STRIDED_TOPK_COMPILE_CACHE[compile_key] = compiled_topk
    compiled_topk(*tensors, current_stream)
    return indices
