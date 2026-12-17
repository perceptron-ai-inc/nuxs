"""L2 tolerances for BF16 execution against a same-precision reference."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class BF16Comparison:
    """Measure error relative to the reference, with an absolute allowance only for outputs."""

    error_norm: float
    reference_norm: float
    gradient: bool = False

    @property
    def bound(self) -> float:
        """A mean loss can make an entire gradient smaller than the output allowance."""
        return 0.01 * self.reference_norm + (0.0 if self.gradient else 1e-6)

    @property
    def passed(self) -> bool:
        """Reject invalid norms and require exact zero for a zero reference gradient."""
        return 0 <= self.reference_norm < math.inf and 0 <= self.error_norm <= self.bound


def compare_bf16(actual: torch.Tensor, reference: torch.Tensor, *, gradient: bool = False) -> BF16Comparison:
    """Compare outputs or gradients in FP64, including FP32 gradients of a BF16 layer."""
    if actual.shape != reference.shape or actual.device != reference.device or actual.dtype != reference.dtype:
        raise ValueError("Comparison requires matching shape/device/dtype")
    expected = reference.detach().double()
    error = torch.linalg.vector_norm(actual.detach() - expected)
    norm = torch.linalg.vector_norm(expected)
    return BF16Comparison(float(error), float(norm), gradient=gradient)
