"""Numerical admission, never a performance or model-quality certificate."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

import torch

from nuxs.tolerance import compare_bf16


class Gate(StrEnum):
    """Select the applicable numerical contract."""

    BF16 = "bf16"
    FP8 = "fp8"
    A1 = "a1"


@dataclass(frozen=True)
class GateResult:
    """Record the measured error and acceptance bound for one numerical gate."""

    passed: bool
    gate: str
    error_norm: float
    reference_norm: float
    bound: float
    reason: str = ""

    def record(self):
        return {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in asdict(self).items()
        }


def _comparison_tensors(
    actual: torch.Tensor, reference: torch.Tensor, *, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    # Check before promotion: a broadcast zero or a wrong-precision output can otherwise pass.
    if actual.shape != reference.shape or actual.device != reference.device or actual.dtype != reference.dtype:
        raise ValueError("Comparison requires matching shape/device/dtype")
    return actual.detach().to(dtype), reference.detach().to(dtype)


def bf16_gate(actual: torch.Tensor, reference: torch.Tensor, *, gradient: bool = False) -> GateResult:
    result = compare_bf16(actual, reference, gradient=gradient)
    if not math.isfinite(result.error_norm) or not math.isfinite(result.reference_norm):
        return GateResult(False, "norm", result.error_norm, result.reference_norm, math.nan, "nonfinite norm")
    return GateResult(result.passed, "norm", result.error_norm, result.reference_norm, result.bound)


def a1_component_gate(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    """Historical BF16-stored FP8 comparison: pointwise, strict 1% L2, exact zero."""
    if actual.dtype != torch.bfloat16:
        raise ValueError("A1 requires BF16 outputs")
    left, right = _comparison_tensors(actual, reference, dtype=torch.float32)
    if not bool(torch.isfinite(left).all() & torch.isfinite(right).all()):
        raise ValueError("Nonfinite A1 output")
    difference = left - right
    norm, denominator = float(difference.norm()), float(right.norm())
    exact_zero = denominator != 0 or torch.equal(actual, reference)
    relative = norm / denominator if denominator else (0.0 if exact_zero else math.inf)
    pointwise = torch.allclose(left, right, rtol=0.02, atol=1e-4)
    return {
        "gate": "a1-relative-l2-0.01",
        "relative_l2_error": relative if math.isfinite(relative) else "infinity",
        "max_absolute_error": float(difference.abs().max()) if difference.numel() else 0.0,
        "pointwise_close": pointwise,
        "exact_zero": exact_zero,
        "passed": pointwise and relative <= 0.01 and exact_zero,
    }


def fp8_gate(actual: torch.Tensor, reference: torch.Tensor) -> GateResult:
    """Same-precision/component comparison, not an FP8-versus-BF16 acceptance budget."""
    actual, reference = _comparison_tensors(actual, reference)
    error = float(torch.linalg.vector_norm(actual - reference))
    norm = float(torch.linalg.vector_norm(reference))
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    exact_zero = norm != 0 or bool((actual == 0).all())
    pointwise = bool(((actual - reference).abs() <= 0.02 + 0.05 * reference.abs()).all())
    passed = finite and exact_zero and error <= 0.05 * norm and pointwise
    return GateResult(
        passed,
        "fp8-layer-l2-and-pointwise",
        error,
        norm,
        0.05 * norm,
        "" if passed else "finite, exact-zero, L2 or pointwise contract failed",
    )


def exact_gate(actual: torch.Tensor, reference: torch.Tensor) -> bool:
    return (
        actual.shape == reference.shape
        and actual.dtype == reference.dtype
        and actual.device == reference.device
        and bool(
            torch.equal(
                actual.contiguous().reshape(-1).view(torch.uint8), reference.contiguous().reshape(-1).view(torch.uint8)
            )
        )
    )


def producer_gate(values: torch.Tensor, scales: torch.Tensor, *, power_of_two: bool) -> bool:
    """Local power-of-two scales and DeepEP ordinary /448 scales are distinct."""
    if values.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
        return False
    if not bool(torch.isfinite(values.float()).all() and torch.isfinite(scales).all() and (scales > 0).all()):
        return False
    return not power_of_two or bool((torch.log2(scales) == torch.log2(scales).round()).all())


def token_logprob_gate(actual_tokens, reference_tokens, actual_logprobs, reference_logprobs):
    """Historical selected logprobs are record-only, never equivalence admission."""
    actual, reference = actual_logprobs.detach().double(), reference_logprobs.detach().double()
    difference = float((actual - reference).abs().max()) if actual.numel() else 0.0
    return {
        "exact_tokens": exact_gate(actual_tokens, reference_tokens),
        "logprob_policy": "record-only-not-equivalence",
        "logprob_finite": bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()),
        "max_abs_logprob_difference": difference if math.isfinite(difference) else None,
    }


def execution_observations(
    actual: dict, *, output_shape: Sequence[int], device: str | int | torch.device, expect_zero: bool = False
) -> dict:
    """Inference execution invariants only; no cross-precision numerical comparison."""
    if actual.keys() != {"output"}:
        raise ValueError("Inference execution requires exactly the output observation")
    output = actual["output"]
    if not isinstance(output, torch.Tensor):
        raise TypeError("Observations must contain tensors only")
    expected_device = torch.device(device)
    if expected_device.type == "cuda" and expected_device.index is None:
        expected_device = torch.device("cuda", torch.cuda.current_device())
    if output.shape != tuple(output_shape) or output.device != expected_device or output.dtype != torch.bfloat16:
        raise ValueError("Inference output shape/device/dtype mismatch")
    finite = bool(torch.isfinite(output).all())
    zero = not expect_zero or bool((output == 0).all())
    return {
        "passed": finite and zero,
        "fields": {
            "output": {
                "passed": finite and zero,
                "gate": "execution-invariants",
                "finite": finite,
                "exact_zero_required": expect_zero,
            }
        },
        "accuracy_comparison": "not-run",
        "numerical_fidelity_verified": False,
    }


def compare_observations(actual: dict, reference: dict, *, gate: Gate = Gate.BF16) -> dict:
    if not actual or actual.keys() != reference.keys():
        raise ValueError("Output/gradient field coverage differs")
    gate = Gate(gate)
    results = {}
    for name, observed in actual.items():
        expected = reference[name]
        if not isinstance(observed, torch.Tensor) or not isinstance(expected, torch.Tensor):
            raise TypeError("Observations must contain tensors only")
        if name.startswith("exact:"):
            results[name] = {"passed": exact_gate(observed, expected), "gate": "exact"}
            continue
        match gate:
            case Gate.BF16:
                results[name] = bf16_gate(observed, expected, gradient=name.startswith("gradient:")).record()
            case Gate.FP8:
                results[name] = fp8_gate(observed, expected).record()
            case Gate.A1:
                results[name] = a1_component_gate(observed, expected)
    return {"passed": all(r["passed"] for r in results.values()), "fields": results}
