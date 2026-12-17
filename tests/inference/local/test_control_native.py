"""Actual stock CUDA controls; explicit native lane never skips missing prerequisites."""

import functools
import json
import os
from types import FunctionType, SimpleNamespace

import pytest
import torch
from bench_gates import bf16_gate
from bench_layer import LayerArm
from bench_local_control import _literal_routes, bf16_control, fp8_control

from nuxs.contract import (
    BackendUnavailableError,
    LogicalRoutes,
    NullExpertConfig,
    UnsupportedProfileError,
)
from nuxs.reference import gated_experts, route_reference


def profile(fp8=False, **changes):
    return dict(D=256, F=256, E=8, M=8, K=4, T=17, training=False, fp8=fp8, shared=True, route="mixed") | changes


@pytest.fixture(scope="module")
def native_lane():
    if os.environ.get("NULL_EXPERT_RUN_LOCAL_CONTROL_CUDA") != "1":
        pytest.skip("native control lane not selected; set NULL_EXPERT_RUN_LOCAL_CONTROL_CUDA=1")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.fail("BLOCKED: stock local control requires an existing SM90 CUDA allocation")
    return "cuda"


def make_native(p, device):
    try:
        return (fp8_control if p["fp8"] else bf16_control)(p, device)
    except (BackendUnavailableError, UnsupportedProfileError, ImportError, OSError) as exc:
        pytest.fail(f"BLOCKED: stock vLLM control prerequisite unavailable: {exc}")


def assert_oracle(actual, expected):
    decision = bf16_gate(actual, expected)
    assert decision.passed, decision.record()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.002)
    if not torch.count_nonzero(expected):
        assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
def test_literal_selector_matches_independent_physical_oracle(score_function):
    cfg = NullExpertConfig(3, 5, 4, score_function=score_function, route_scale=1.75)
    # Expansion makes tied null IDs explicit, including when the last real expert ties the first null.
    physical = torch.tensor([[3.0, 2.0, -1.0, 0.0], [-3.0, -2.0, -1.0, 5.0], [0.0, 0.0, 0.0, 0.0]])
    logical = torch.cat((physical[:, :3], physical[:, -1:].expand(-1, 5)), dim=-1)
    actual, expected = _literal_routes(logical, cfg), route_reference(physical, cfg)
    torch.testing.assert_close(actual.expert_ids.long(), expected.expert_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual.weights, expected.weights, rtol=0, atol=0)
    assert actual.expert_ids[1].tolist() == [3, 4, 5, 6]
    assert actual.expert_ids[2].tolist() == [0, 1, 2, 3]
    assert not actual.weights[1].any()


def test_control_fails_closed_before_native_import_on_cpu():
    # Reject malformed profiles before loading CUDA, independently of whether vLLM is installed.
    with pytest.raises(BackendUnavailableError):
        bf16_control(profile(), "cpu")
    with pytest.raises(UnsupportedProfileError):
        bf16_control(profile(training=True), "cpu")
    with pytest.raises(UnsupportedProfileError):
        fp8_control(profile(), "cpu")


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("route", ["all_real", "singleton", "mixed", "all_null", "half_empty_half_full"])
@pytest.mark.parametrize("shared", [False, True])
def test_stock_control_structure_and_bf16_oracle(native_lane, fp8, route, shared):
    p = profile(fp8, route=route, shared=shared)
    control = make_native(p, native_lane)
    oracle = LayerArm(p, "torch-reference", native_lane)
    actual = control.run()["output"].clone()
    assert bool(torch.isfinite(actual).all())
    if not fp8:
        assert_oracle(actual, oracle.run()["output"])
    elif route == "all_null":
        # No routed FP8 arithmetic: only the identical BF16 shared branch remains.
        torch.testing.assert_close(actual, oracle.run()["output"], rtol=0, atol=0)
    routes = route_reference(torch.nn.functional.linear(oracle.x, oracle.router), oracle.config)
    torch.testing.assert_close(control.last_routes.expert_ids.long(), routes.expert_ids, rtol=0, atol=0)
    torch.testing.assert_close(control.last_routes.weights, routes.weights, rtol=0, atol=0)
    # The stock control must execute actual zero banks for nulls, not the optimized route-drop path.
    assert control.up.shape[0] == control.down.shape[0] == p["E"] + p["M"]
    assert bool((control.last_routes.expert_ids >= 0).all())
    assert bool((control.last_routes.expert_ids < p["E"] + p["M"]).all())
    assert not torch.count_nonzero(control.up[p["E"] :].float())
    assert not torch.count_nonzero(control.down[p["E"] :].float())
    if fp8:
        for scale in (control.up_scales, control.down_scales):
            assert scale.dtype == torch.float32
            assert bool(torch.isfinite(scale).all() and (scale > 0).all())
            torch.testing.assert_close(scale[p["E"] :], torch.ones_like(scale[p["E"] :]), rtol=0, atol=0)
        # Decode the stock vLLM block layout independently of the package's quantizer.
        block = 128
        up = (
            control.up[: p["E"]].float()
            * control.up_scales[: p["E"]].repeat_interleave(block, -2).repeat_interleave(block, -1)
        ).to(torch.bfloat16)
        down = (
            control.down[: p["E"]].float()
            * control.down_scales[: p["E"]].repeat_interleave(block, -2).repeat_interleave(block, -1)
        ).to(torch.bfloat16)
        torch.testing.assert_close(up, oracle.model.up, rtol=0, atol=0)
        torch.testing.assert_close(down, oracle.model.down, rtol=0, atol=0)
    else:
        torch.testing.assert_close(control.up[: p["E"]], oracle.model.up, rtol=0, atol=0)
        torch.testing.assert_close(control.down[: p["E"]], oracle.model.down, rtol=0, atol=0)
    receipt = control.execution_receipt()
    json.dumps(receipt, allow_nan=False)
    assert receipt["native"] is True
    assert receipt["physical_experts"] == p["E"] + p["M"]
    assert receipt["expert_map"] is None
    assert receipt["dependencies"]["loaded_cuda_binaries"]
    callables = receipt["dependencies"]["loaded_callables"]
    native_name = "vllm.model_executor.layers.fused_moe.fused_moe"
    assert callables[f"{native_name}.fused_experts"] == "python"
    assert callables[f"{native_name}.fused_moe_kernel"] == "triton.jit"
    assert callables[f"{native_name}.get_moe_configs"] == "functools.lru_cache"
    assert "vllm._custom_ops.register_fake" not in callables
    operator = receipt["dependencies"]["native_operator"]
    assert operator["name"] == "vllm::fused_experts"
    assert operator["dispatch_key"] == "CUDA"
    assert operator["schema"].startswith("vllm::fused_experts(")
    assert receipt["tuning"]["expert_count"] == p["E"] + p["M"]
    assert receipt["quant_profile"]["power_of_two_activation_scales"] is (True if fp8 else None)


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.parametrize("fp8", [False, True])
def test_zero_score_real_id_retained_in_stock_expert_call(native_lane, fp8):
    p = profile(fp8, route="all_real", shared=False)
    control = make_native(p, native_lane)
    control.run()
    ids = control.last_routes.expert_ids.clone()
    weights = control.last_routes.weights.clone()
    # A zero contribution is still a real route; the native call must not rewrite its ID.
    weights[:, 0] = 0
    routes = LogicalRoutes(weights, ids)
    with torch.no_grad():
        actual = control._apply_experts(routes)
    assert bool(torch.isfinite(actual).all())
    if not fp8:
        oracle = LayerArm(p, "torch-reference", native_lane)
        expected = gated_experts(oracle.x, oracle.model.up, oracle.model.down, routes, p["E"])
        assert_oracle(actual, expected)
    torch.testing.assert_close(routes.expert_ids, ids, rtol=0, atol=0)
    assert bool(((ids < p["E"]) & (weights == 0)).any())


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("initial", ["all_null", "mixed"])
def test_graph_replay_empty_real_work_and_changing_routes(native_lane, fp8, initial):
    p = profile(fp8, route=initial, shared=False)
    control = make_native(p, native_lane)
    # End empty again so a stale output from any of the intervening nonempty replays is visible.
    patterns = ["all_null", "mixed", "all_real", "half_empty_half_full", "all_null"]
    oracles = [LayerArm({**p, "route": route}, "torch-reference", native_lane) for route in patterns]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            control.run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = control.run()["output"]
    for oracle in oracles:
        with torch.no_grad():
            control.x.copy_(oracle.x)
        graph.replay()
        torch.cuda.synchronize()
        actual = captured.clone()
        if fp8:
            # Clone before eager execution can overwrite the captured workspace.
            expected_output = control.run()["output"].clone()
            torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
            assert bool(torch.isfinite(actual).all())
            if oracle.profile.route == "all_null":
                assert torch.count_nonzero(actual) == 0
        else:
            assert_oracle(actual, oracle.run()["output"])
        expected = route_reference(torch.nn.functional.linear(oracle.x, oracle.router), oracle.config)
        torch.testing.assert_close(control.last_routes.expert_ids.long(), expected.expert_ids, rtol=0, atol=0)
        torch.testing.assert_close(control.last_routes.weights, expected.weights, rtol=0, atol=0)
        # This fixture leaves real banks K..E-1 empty without invalidating their maps.
        assert not bool((control.last_routes.expert_ids == p["E"] - 1).any())
    del graph


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.parametrize(
    "patch",
    [
        "forward",
        "wrapped_forward",
        "missing_forward",
        "forward_globals",
        "jit_globals",
        "jit_wrapper",
        "native_import",
        "operator",
    ],
)
def test_stock_control_rejects_patched_actual_native_binding(native_lane, monkeypatch, patch):
    # Initialize and execute the real pinned SDK before deliberately replacing a binding.
    p = profile(shared=False)
    control = make_native(p, native_lane)
    assert torch.isfinite(control.run()["output"]).all()
    native = control.native
    original = native.fused_experts

    def replacement(*_args, **_kwargs):
        raise AssertionError("a rejected replacement must never execute")

    if patch == "forward":
        monkeypatch.setattr(native, "fused_experts", replacement)
    elif patch == "wrapped_forward":
        monkeypatch.setattr(native, "fused_experts", functools.wraps(original)(replacement))
    elif patch == "missing_forward":
        monkeypatch.setattr(native, "fused_experts", None)
    elif patch in ("forward_globals", "jit_globals"):
        original = original if patch == "forward_globals" else native.fused_moe_kernel.fn
        cloned = FunctionType(
            original.__code__,
            dict(original.__globals__),
            original.__name__,
            original.__defaults__,
            original.__closure__,
        )
        cloned.__kwdefaults__ = original.__kwdefaults__
        if patch == "forward_globals":
            monkeypatch.setattr(native, "fused_experts", cloned)
        else:
            monkeypatch.setattr(native.fused_moe_kernel, "fn", cloned)
    elif patch == "jit_wrapper":
        monkeypatch.setattr(native, "fused_moe_kernel", SimpleNamespace(fn=native.fused_moe_kernel.fn))
    elif patch == "native_import":
        monkeypatch.setattr(native, "apply_moe_activation", replacement)
    else:
        monkeypatch.setattr(torch.ops.vllm, "fused_experts", replacement)

    with pytest.raises(UnsupportedProfileError):
        bf16_control(p, native_lane)
