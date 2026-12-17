import os

import pytest
import torch
from bench_gates import compare_observations
from bench_layer import LayerArm, LayerProfile, block_quantize, fused_all_real, survivor_counts
from hypothesis import given
from hypothesis import strategies as st

from nuxs.contract import BackendUnavailableError
from nuxs.weights import FP8_BLOCK_SIZE


def test_historical_paired_geometry_rejected_by_benchmark_memory_budget():
    # Reject the two-arm allocation before constructing any GPU tensors.
    profile = LayerProfile(D=7168, F=2048, E=384, M=384, K=8, max_resident_bytes=80 * 2**30)
    with pytest.raises(ValueError, match="paired fixture exceeds explicit allocation budget"):
        profile.validate()


@given(
    T=st.integers(1, 32),
    K=st.integers(1, 8),
    route=st.sampled_from(["all_real", "all_null", "half_real", "singleton", "mixed", "half_empty_half_full"]),
)
def test_synthetic_survivor_capacity(T, K, route):
    p = LayerProfile(T=T, E=8, M=8, K=K, route=route)
    counts = survivor_counts(p, "cpu")
    assert counts.shape == (T,)
    assert bool(((counts >= 0) & (counts <= K)).all())
    assert int(counts.sum()) <= T * K


def test_reference_entrypoint_runs_real_forward_backward_and_empty_experts():
    arm = LayerArm({"training": True, "route": "all_null", "shared": False, "T": 4}, "torch-reference", "cpu")
    observation = arm.run()
    assert torch.equal(observation["output"], torch.zeros_like(observation["output"]))
    # Empty expert banks must receive explicit zeros, not missing gradients.
    for name in ("gradient:up", "gradient:down"):
        assert torch.equal(observation[name], torch.zeros_like(observation[name]))
    assert "gradient:router_weight" in observation
    assert bool(torch.isfinite(observation["gradient:router_weight"]).all())


@pytest.mark.parametrize("task_only", [True, False])
def test_timing_without_observations_still_runs_the_full_backward(task_only):
    arm = LayerArm({"training": True, "task_only": task_only, "T": 4}, "torch-reference", "cpu")
    snapshot = arm.run()
    # Skipping snapshots must save only the copies, not any part of the training step.
    output, auxiliary = arm.execute()
    assert (auxiliary is None) == task_only
    assert torch.equal(output, snapshot["output"])
    assert torch.equal(arm.x.grad, snapshot["gradient:input"])
    for name, parameter in arm.model.named_parameters():
        expected = snapshot["gradient:" + name]
        assert torch.equal(parameter.grad, expected)
        assert parameter.grad.data_ptr() != expected.data_ptr()


def test_fp8_reference_uses_native_bytes_and_block_scales():
    # Distinct maxima in a non-square grid catch swapped scale axes.
    size = FP8_BLOCK_SIZE
    maxima = torch.arange(6).float().exp2().reshape(1, 2, 3)
    weight = maxima.repeat_interleave(size, -2).repeat_interleave(size, -1).to(torch.bfloat16)
    native, scales = block_quantize(weight, reconstruct=False)
    reference, ref_scales = block_quantize(weight, reconstruct=True)
    assert native.dtype == torch.float8_e4m3fn
    assert torch.equal(scales, ref_scales)
    expanded = scales.repeat_interleave(size, -2).repeat_interleave(size, -1)
    assert torch.equal((native.float() * expanded).to(weight.dtype), reference)
    assert torch.equal(reference, weight)


def test_native_on_cpu_never_becomes_reference():
    with pytest.raises(BackendUnavailableError):
        LayerArm({}, "fused", "cpu")


@pytest.mark.cuda
@pytest.mark.skipif(
    os.environ.get("NULL_EXPERT_RUN_NATIVE") != "1",
    reason="Explicit existing-CUDA native lane opt-in required; not a pass",
)
def test_all_real_baseline_uses_full_work_even_for_a_half_real_plan():
    profile = dict(D=2048, F=512, E=32, M=32, K=8, T=16, training=True, shared=False, route="half_real", task_only=True)
    actual = fused_all_real(profile, "cuda").run()
    oracle = LayerArm(profile | {"route": "all_real"}, "torch-reference", "cuda").run()
    assert torch.count_nonzero(actual["gradient:router_weight"][-1]) == 0
    decision = compare_observations(actual, oracle)
    assert decision["passed"], decision


@pytest.mark.cuda
@pytest.mark.skipif(os.getenv("NULL_EXPERT_RUN_NATIVE") != "1", reason="requires an existing CUDA allocation")
@pytest.mark.parametrize("route", ["all_real", "half_real", "singleton", "mixed", "all_null"])
@pytest.mark.parametrize("shared", [False, True])
def test_fused_workload_forward_and_gradients(route, shared):
    profile = dict(D=2048, F=512, E=32, M=32, K=8, T=16, training=True, shared=shared, route=route)
    actual = LayerArm(profile, "fused", "cuda").run()
    expected = LayerArm(profile, "torch-reference", "cuda").run()
    decision = compare_observations(actual, expected)
    assert decision["passed"], decision
    if route == "all_null":
        # The task has no real routes, but the auxiliary losses still train the router.
        assert torch.count_nonzero(actual["gradient:up"]) == 0
        assert torch.count_nonzero(actual["gradient:down"]) == 0
        assert torch.count_nonzero(actual["gradient:router_weight"]) > 0


@pytest.mark.cuda
@pytest.mark.skipif(os.getenv("NULL_EXPERT_RUN_NATIVE") != "1", reason="requires an existing CUDA allocation")
@pytest.mark.parametrize("backend", ["fused", "local-bf16", "local-fp8"])
def test_real_native_neighbor_forward_backward_and_active_null_active(backend):
    if not torch.cuda.is_available():
        pytest.fail("Requested native lane has no CUDA; qualification is blocked, not passed")
    profile = dict(
        D=2048, F=512, E=32, M=32, K=8, T=16, training=backend == "fused", fp8=backend == "local-fp8", shared=False
    )
    candidate = LayerArm(profile, backend, "cuda")
    baseline = None if profile["fp8"] else LayerArm(profile, "torch-reference", "cuda")
    active_output = None
    # Reuse one workspace: stale results can survive a null batch or leak into the next active one.
    for route in ("all_real", "all_null", "all_real"):
        controls = torch.full_like(candidate.x[:, :32], -2 if route == "all_null" else 2)
        with torch.no_grad():
            candidate.x[:, :32].copy_(controls)
            if baseline is not None:
                baseline.x[:, :32].copy_(controls)
        actual = {k: v.clone() for k, v in candidate.run().items()}
        if profile["fp8"]:
            assert bool(torch.isfinite(actual["output"]).all())
            if route == "all_null":
                assert torch.count_nonzero(actual["output"]) == 0
            elif active_output is None:
                active_output = actual["output"]
            else:
                torch.testing.assert_close(actual["output"], active_output, rtol=0, atol=0)
        else:
            reference = {k: v.clone() for k, v in baseline.run().items()}
            assert compare_observations(actual, reference)["passed"]


@pytest.mark.cuda
@pytest.mark.historical
@pytest.mark.skipif(os.getenv("NULL_EXPERT_TEST_HISTORICAL_OOM") != "1", reason="requires an exclusive GPU")
def test_historical_fused_backward_oom_diagnostic():
    # This is a new single-arm fixture, not the original paired replay.
    profile = dict(
        D=2048,
        F=8192,
        E=256,
        M=256,
        K=8,
        T=4096,
        training=True,
        route="all_real",
        max_resident_bytes=120 * 2**30,
    )
    arm = LayerArm(profile, "fused", "cuda")
    try:
        observations = arm.run()
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        pytest.xfail("native single-arm synthetic backward ran out of CUDA memory")
    assert torch.isfinite(observations["gradient:up"]).all()
    assert torch.isfinite(observations["gradient:down"]).all()
