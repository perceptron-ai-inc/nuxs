"""DeepEP numerical and dispatch checks, run inside each torchrun rank."""

import json
import os
import sys
from functools import partial

import pytest
import torch
import torch.distributed as dist

from nuxs.contract import ExecutionRoutes, GatedActivation, LogicalRoutes
from nuxs.inference._ep_bundle import INTERMEDIATE_SIZE, NUM_EXPERTS
from nuxs.inference.deepep import unique_dispatch_ids
from nuxs.inference.deepep.fixtures import DOWN_GAIN_STEP, EXPERTS_PER_GAIN, GATE_GAIN, UP_GAIN, run_synthetic
from nuxs.reference import gated_activation, route_reference
from nuxs.tolerance import compare_bf16
from nuxs.weights import FP8_BLOCK_SIZE

# Bound both aggregate drift and individual outliers. FP8 must preserve exact zeros at zero norm.
FP8_RTOL, FP8_ATOL = 0.05, 0.02


def _fp8_round_trip(value):
    # Only the FP8 oracle needs vLLM's group quantizer.
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    q, scale = per_token_group_quant_fp8(value, FP8_BLOCK_SIZE, use_ue8m0=False)
    return (q.float().reshape(value.shape[0], -1, FP8_BLOCK_SIZE) * scale[..., None]).reshape_as(value)


def synthetic_reference(
    hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes, *, fp8: bool, activation: GatedActivation = "swiglu"
) -> torch.Tensor:
    if hidden.shape[0] == 0:
        # Native activation/quantization does not admit an empty launch grid.
        return torch.empty_like(hidden)
    source = (_fp8_round_trip(hidden) if fp8 else hidden.float())[:, :INTERMEDIATE_SIZE]
    gate, value = (source * GATE_GAIN).bfloat16(), (source * UP_GAIN).bfloat16()
    if activation == "swiglu":
        activated = torch.empty_like(gate)
        torch.ops._C.silu_and_mul(activated, torch.cat((gate, value), -1))
    else:
        activated = gated_activation(gate, value, activation)
    values = _fp8_round_trip(activated) if fp8 else activated.float()
    ids = routes.expert_ids
    # Null IDs are -1 after transport lowering, and beyond the real bank before it.
    weights = routes.weights.masked_fill((ids < 0) | (ids >= NUM_EXPERTS), 0)
    expected = torch.zeros_like(hidden, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        coefficient = (ids[:, slot, None].clamp_min(0) // EXPERTS_PER_GAIN + 1) * DOWN_GAIN_STEP
        expected[:, :INTERMEDIATE_SIZE] += (values * coefficient).to(torch.bfloat16).float() * weights[:, slot, None]
    return expected.to(torch.bfloat16)


def assert_synthetic_output(output, expected, *, fp8):
    if not fp8:
        result = compare_bf16(output, expected)
        if not result.passed:
            raise AssertionError(f"Invalid synthetic output: error={result.error_norm}, tolerance={result.bound}")
        return
    reference = expected.double()
    error = (output.double() - reference).norm()
    norm = reference.norm()
    tolerance = FP8_RTOL * norm
    if not torch.isfinite(error) or error > tolerance:
        raise AssertionError(f"Invalid synthetic output: error={error}, tolerance={tolerance}")
    torch.testing.assert_close(output, expected, rtol=FP8_RTOL, atol=FP8_ATOL)


def _check_dispatch(selected, counts, *, expect_peer_work):
    received = counts.sum().to(torch.int64)
    if expect_peer_work and int(received) <= 0:
        raise AssertionError("Empty source rank did not receive peer work")
    dist.all_reduce(selected)
    dist.all_reduce(received)
    if int(selected) != int(received):
        raise AssertionError("Dispatched and received route counts differ")


def _check_output(pattern, output, hidden, routing, shared_layer, transport, *, fp8, activation):
    routes = routing if isinstance(routing, ExecutionRoutes) else route_reference(*routing)
    expected = synthetic_reference(hidden, routes, fp8=fp8, activation=activation)
    shared_output = shared_layer(hidden) if shared_layer is not None and hidden.shape[0] else None
    if shared_output is not None:
        expected = (expected + shared_output).to(torch.bfloat16)
    assert_synthetic_output(output, expected, fp8=fp8)
    if pattern == "all-null":
        if shared_output is None and torch.count_nonzero(output):
            raise AssertionError("Expected zero output for all-null routes")
        if shared_output is not None and not torch.equal(output, shared_output):
            raise AssertionError("All-null output differs from the shared expert")
    if isinstance(routes, ExecutionRoutes):
        # Compare the actual sends with the CPU implementation, not a second run of the Triton kernel.
        sent = transport.dispatch_ids[0][: hidden.shape[0]]
        assert torch.equal(sent.cpu(), unique_dispatch_ids(routes.expert_ids.cpu()))
        selected = (sent >= 0).sum()
        if shared_layer is None and (routes.expert_ids < 0).all():
            assert torch.count_nonzero(output) == 0
    else:
        selected = (routes.expert_ids < NUM_EXPERTS).sum()
    _check_dispatch(
        selected,
        transport._metadata[0].expert_num_tokens,
        expect_peer_work=pattern == "empty-source" and dist.get_rank() == 0,
    )


def _check_terminal_poison():
    from nuxs.inference.deepep.transport import (
        mark_current_workspace_unhealthy,
        require_current_workspace_healthy,
    )

    # A terminal cached-replay guard must reject before launching another graph.
    mark_current_workspace_unhealthy("terminal poison")
    with pytest.raises(RuntimeError):
        require_current_workspace_healthy()


@pytest.mark.parametrize("fp8", [False, True])
def test_empty_source_oracle_and_output_guards_without_native_runtime(fp8):
    # A rank can have no source tokens but still participate in its peers' collectives.
    empty = torch.empty((0, 2048), dtype=torch.bfloat16)
    routes = LogicalRoutes(torch.empty((0, 8)), torch.empty((0, 8), dtype=torch.int64))
    expected = synthetic_reference(empty, routes, fp8=fp8)
    assert_synthetic_output(empty, expected, fp8=fp8)
    for invalid in (1.0, float("nan")):
        with pytest.raises(AssertionError, match="Invalid synthetic output"):
            assert_synthetic_output(torch.tensor([invalid]), torch.zeros(1), fp8=fp8)


if __name__ == "__main__":
    options = json.loads(sys.argv[1])
    torch.manual_seed(42 + int(os.environ["RANK"]))
    with torch.inference_mode():
        for record in run_synthetic(
            **options,
            observe=partial(
                _check_output, fp8=options.get("fp8", False), activation=options.get("activation", "swiglu")
            ),
            before_close=None if options.get("vllm_layer") else _check_terminal_poison,
        ):
            sys.stdout.write(json.dumps(record) + "\n")
