import json
import math

import pytest
import torch
from bench_gates import (
    Gate,
    a1_component_gate,
    bf16_gate,
    compare_observations,
    exact_gate,
    execution_observations,
    fp8_gate,
    producer_gate,
    token_logprob_gate,
)
from hypothesis import given
from hypothesis import strategies as st

from nuxs.tolerance import BF16Comparison, compare_bf16


@given(st.floats(min_value=0, max_value=1e6, allow_nan=False, allow_infinity=False))
def test_bf16_original_bound_is_inclusive(reference_norm):
    # The next representable error must fail; a rounded percentage would hide the difference.
    bound = 0.01 * reference_norm + 1e-6
    assert BF16Comparison(bound, reference_norm).passed
    assert not BF16Comparison(math.nextafter(bound, math.inf), reference_norm).passed


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_invalid_norms_never_pass_or_break_json(bad):
    decision = bf16_gate(torch.tensor([bad]), torch.ones(1))
    assert not decision.passed
    json.dumps(decision.record(), allow_nan=False)


def test_negative_norms_never_pass():
    assert not BF16Comparison(-1, 1).passed
    assert not BF16Comparison(0, -1).passed


def test_large_finite_gradients_do_not_overflow_the_norm():
    reference = torch.full((2,), 2.0**70, dtype=torch.bfloat16)
    result = compare_bf16(reference * 2, reference, gradient=True)
    assert math.isfinite(result.reference_norm)
    assert not result.passed


def test_actual_tensor_gradient_gate_and_coverage():
    reference = torch.tensor([0.14130975721920222], dtype=torch.float64)
    actual = reference + 0.0019531259313223526
    assert not bf16_gate(actual, reference).passed
    with pytest.raises(ValueError, match="field coverage differs"):
        compare_observations({"output": reference}, {"output": reference, "gradient:x": reference})


@pytest.mark.parametrize(
    ("field", "dtype"),
    [
        ("gradient:input", torch.bfloat16),
        ("gradient:router_weight", torch.bfloat16),
        ("gradient:scores", torch.float32),
    ],
)
def test_small_gradients_require_relative_accuracy(field, dtype):
    # Averaging the loss can shrink a gradient below the output's absolute tolerance.
    reference = torch.tensor([2**-22], dtype=dtype)
    zero = torch.zeros_like(reference)
    assert not compare_bf16(zero, reference, gradient=True).passed
    assert compare_bf16(zero, reference).passed
    assert not compare_observations({field: zero}, {field: reference})["passed"]
    assert not compare_observations({field: reference * 1.02}, {field: reference})["passed"]
    assert compare_observations({field: reference * 1.008}, {field: reference})["passed"]


def test_zero_gradient_is_exact_but_output_keeps_absolute_tolerance():
    zero = torch.zeros(1, dtype=torch.bfloat16)
    small = torch.tensor([2**-22], dtype=torch.bfloat16)
    reference = {"output": zero, "gradient:up": zero}
    assert compare_observations({"output": small, "gradient:up": zero}, reference)["passed"]
    assert not compare_observations({"output": zero, "gradient:up": small}, reference)["passed"]
    assert not compare_bf16(small, zero, gradient=True).passed


@pytest.mark.parametrize("gate", [Gate.BF16, Gate.FP8])
@pytest.mark.parametrize(
    ("shape", "dtype", "device"),
    [((1, 4), torch.bfloat16, "cpu"), ((8, 4), torch.float32, "cpu"), ((8, 4), torch.bfloat16, "meta")],
)
def test_numerical_admission_rejects_mismatched_all_null_outputs(gate, shape, dtype, device):
    # Every value is zero, so broadcasting or promoting before checking would look exact.
    reference = torch.zeros((8, 4), dtype=torch.bfloat16)
    actual = torch.zeros(shape, dtype=dtype, device=device)
    with pytest.raises(ValueError, match="shape/device/dtype"):
        compare_observations({"output": actual}, {"output": reference}, gate=gate)


def test_fp8_layer_gate_requires_both_l2_and_pointwise_and_exact_zero():
    # A large correct component can hide a bad one from the global L2 bound.
    assert not fp8_gate(torch.tensor([100.0, 0.03]), torch.tensor([100.0, 0.0])).passed
    assert not fp8_gate(torch.tensor([1e-10]), torch.zeros(1)).passed
    assert fp8_gate(torch.zeros(4), torch.zeros(4)).passed
    assert not fp8_gate(torch.tensor([float("nan")]), torch.ones(1)).passed


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_execution_invariants_reject_nonfinite_outputs(value):
    output = torch.tensor([[value]], dtype=torch.bfloat16)
    assert not execution_observations({"output": output}, output_shape=(1, 1), device="cpu")["passed"]


def test_execution_invariants_keep_all_null_exact_zero():
    output = torch.zeros((1, 2), dtype=torch.bfloat16)
    decision = execution_observations({"output": output}, output_shape=(1, 2), device="cpu", expect_zero=True)
    assert decision["passed"]
    assert decision["accuracy_comparison"] == "not-run"
    assert not decision["numerical_fidelity_verified"]
    output[0, 0] = 1e-10
    assert not execution_observations({"output": output}, output_shape=(1, 2), device="cpu", expect_zero=True)["passed"]


@pytest.mark.parametrize(
    ("shape", "dtype", "device"),
    [((2, 1), torch.bfloat16, "cpu"), ((1, 2), torch.float32, "cpu"), ((1, 2), torch.bfloat16, "meta")],
)
def test_execution_invariants_reject_wrong_output_contract(shape, dtype, device):
    output = torch.zeros((1, 2), dtype=dtype)
    with pytest.raises(ValueError, match="shape/device/dtype"):
        execution_observations({"output": output}, output_shape=shape, device=device)


@pytest.mark.parametrize("error", [0.0324, 0.0336])
def test_a1_failure_cannot_use_the_different_fp8_layer_gate(error):
    # Preserve the original failure even though the newer same-precision comparison permits 5%.
    reference = torch.ones(1, dtype=torch.bfloat16)
    actual = reference + error
    assert not a1_component_gate(actual, reference)["passed"]
    assert fp8_gate(actual, reference).passed


def test_a1_pointwise_pass_does_not_widen_strict_relative_gate():
    reference = torch.full((8, 8), 1e-6, dtype=torch.bfloat16)
    actual = (reference.float() * 1.02).to(torch.bfloat16)
    result = compare_observations({"output": actual}, {"output": reference}, gate=Gate.A1)
    assert result["fields"]["output"]["pointwise_close"]
    assert result["fields"]["output"]["relative_l2_error"] > 0.01
    assert not result["passed"]
    assert a1_component_gate(reference, reference)["passed"]


def test_a1_pointwise_and_exact_zero_are_required():
    reference = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    actual = torch.tensor([1.0, 0.001], dtype=torch.bfloat16)
    result = a1_component_gate(actual, reference)
    assert result["relative_l2_error"] <= 0.01
    assert not result["pointwise_close"]
    assert not result["passed"]

    reference.zero_()
    result = a1_component_gate(torch.full_like(reference, 1e-9), reference)
    assert result["pointwise_close"]
    assert not result["exact_zero"]
    assert not result["passed"]


def test_scale_producer_contracts_are_distinct():
    values = torch.zeros(4, dtype=torch.float8_e4m3fn)
    scales = torch.tensor([0.25, 0.5], dtype=torch.float32)
    assert producer_gate(values, scales, power_of_two=True)
    arbitrary = torch.tensor([0.3], dtype=torch.float32)
    assert producer_gate(values, arbitrary, power_of_two=False)
    assert not producer_gate(values, arbitrary, power_of_two=True)
    assert not producer_gate(values, torch.zeros(1), power_of_two=False)


def test_selected_logprobs_are_record_only_even_when_tokens_match():
    result = token_logprob_gate(torch.tensor([1]), torch.tensor([1]), torch.tensor([-1.0]), torch.tensor([-1.2]))
    assert result["exact_tokens"]
    assert result["logprob_policy"] == "record-only-not-equivalence"
    assert result["max_abs_logprob_difference"] > 0
    failed = token_logprob_gate(torch.tensor([1]), torch.tensor([2]), torch.tensor([-1.0]), torch.tensor([-1.0]))
    assert not failed["exact_tokens"]


def test_exact_contract_is_byte_exact_not_loose_float_equality():
    assert torch.equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not exact_gate(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert exact_gate(torch.tensor(3, dtype=torch.int64), torch.tensor(3, dtype=torch.int64))


def test_nonfinite_logprobs_fail_finiteness_and_remain_reportable():
    result = token_logprob_gate(torch.tensor([1]), torch.tensor([1]), torch.tensor([float("nan")]), torch.zeros(1))
    assert not result["logprob_finite"]
    assert result["max_abs_logprob_difference"] is None
    json.dumps(result, allow_nan=False)
