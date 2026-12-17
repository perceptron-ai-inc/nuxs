"""Metadata-only validation of natural gated expert banks before backend packing."""

from typing import NamedTuple

import torch
from torch import Tensor

from .contract import UnsupportedProfileError

# One FP32 scale per square block of FP8 weights in the native expert layout.
FP8_BLOCK_SIZE = 128


class ExpertBankShape(NamedTuple):
    """Natural gate/up `[local_E,2F,D]` and down `[local_E,D,F]` geometry."""

    local_experts: int
    hidden_size: int
    intermediate_size: int

    def block128_scale_shapes(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Return the gate/up and down scale shapes for 128x128 FP8 blocks."""
        e, d, f = self
        block = FP8_BLOCK_SIZE
        if d % block or f % block:
            raise UnsupportedProfileError(
                f"block{block} FP8 requires D%{block}=0 and F%{block}=0; unsupported widths are not rounded"
            )
        return (e, 2 * f // block, d // block), (e, d // block, f // block)

    def validate_block128_scales(
        self, device: torch.device, up_scales: Tensor | None, down_scales: Tensor | None
    ) -> None:
        """Require contiguous FP32 scales matching the banks on their device."""
        up_shape, down_shape = self.block128_scale_shapes()
        for name, scale, expected in (("up_scales", up_scales, up_shape), ("down_scales", down_scales, down_shape)):
            if scale is None or scale.shape != expected or scale.dtype != torch.float32:
                raise UnsupportedProfileError(f"{name} must be FP32 {expected} native block scales")
            if scale.device != device or not scale.is_contiguous():
                raise UnsupportedProfileError(f"{name} must be contiguous on the weights device")


def expert_bank_shape(up: Tensor, down: Tensor) -> ExpertBankShape:
    """Check natural bank shapes, a common device and floating dtype without reading tensor values."""
    if up.ndim != 3 or down.ndim != 3:
        raise UnsupportedProfileError("expert banks must have shapes [local_E,2F,D] and [local_E,D,F]")
    e, two_f, d = up.shape
    if e < 1 or d < 1 or two_f < 2 or two_f % 2 or down.shape != (e, d, two_f // 2):
        raise UnsupportedProfileError("incompatible [local_E,2F,D]/[local_E,D,F] expert banks")
    if up.device != down.device or up.dtype != down.dtype or not up.is_floating_point():
        raise UnsupportedProfileError("expert banks must share floating dtype and device")
    return ExpertBankShape(e, d, two_f // 2)


def validate_shared_gate(gate: torch.nn.Linear, up: Tensor) -> None:
    """Require a single logit per token without checking the output on every forward."""
    if type(gate) is not torch.nn.Linear or gate.bias is not None or gate.weight.shape != (1, up.shape[-1]):
        raise UnsupportedProfileError("shared_gate must be nn.Linear(D, 1, bias=False)")
    if gate.weight.dtype != up.dtype or gate.weight.device != up.device:
        raise UnsupportedProfileError("shared_gate must match the expert weights' dtype and device")
