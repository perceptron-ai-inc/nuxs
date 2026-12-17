"""Fixed-shape dispatch deduplication; no host route counts or compaction."""

import torch
from vllm.triton_utils import tl, triton

from . import _require_separate_dispatch_output


@triton.jit
def _unique_dispatch_ids(
    ids,  # noqa: ANN001 - Triton infers the pointer type.
    output,  # noqa: ANN001 - Triton infers the pointer type.
    stride_ir: tl.constexpr,
    stride_ic: tl.constexpr,
    stride_or: tl.constexpr,
    stride_oc: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(ids + row * stride_ir + columns * stride_ic, columns < TOP_K, other=-1)
    # Each output slot compares only against preceding slots in this token.
    equal = values[:, None] == values[None, :]
    earlier = columns[:, None] > columns[None, :]
    duplicate = tl.sum((equal & earlier).to(tl.int32), axis=1) > 0
    result = tl.where(duplicate, -1, values)
    tl.store(output + row * stride_or + columns * stride_oc, result, columns < TOP_K)


def unique_dispatch_ids_triton(ids: torch.Tensor, out: torch.Tensor) -> None:
    """Write each row to a separate buffer, replacing repeated expert IDs with -1."""
    if not ids.numel():
        return
    _require_separate_dispatch_output(ids, out)
    _unique_dispatch_ids[(ids.shape[0],)](
        ids,
        out,
        ids.stride(0),
        ids.stride(1),
        out.stride(0),
        out.stride(1),
        TOP_K=ids.shape[1],
        BLOCK=triton.next_power_of_2(ids.shape[1]),
        num_warps=1,
    )
